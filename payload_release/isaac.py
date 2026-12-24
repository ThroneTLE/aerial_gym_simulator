"""Isaac Gym / PhysX 后端。

IsaacSim      ：同一套场景、传感器、控制器、指标，只把刚体动力学换成 PhysX，
                用来独立检验 payload_release 的结论不是自家动力学的产物，也用于 viewer 演示。
IsaacChain    ：载荷是用链子挂着的子无人机。链子在 PhysX 里是真的一节一节铰接起来的，用来检验 sim.py 里“一根只拉不推的绳”够不够像。
AerialGymLaw  ：把控制器接进旧的 AerialGym 任务环境，和旧策略同场比较。

注意：使用本模块的脚本必须最先 import isaacgym，再 import torch。
"""
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from . import sim
from .core import GI, Cfg, EnvParam, EnvState, Est, Metric, Plant, ReleaseSim
from .sim import (G_AD_L, G_DET_FIX, G_FF_THR, NG, Step, controller, detect_release, estimate, ledger_inertia, nominal_model,
                  phase_control, phase_payload, phase_sense, sqrt4, wrench_of, write_log)

wp.set_module_options(sim.options(__file__))


@wp.kernel
def ctrl_step(P: wp.array(dtype=EnvParam), warn: wp.array(dtype=wp.vec4), X: wp.array(dtype=Est),
              G: wp.array2d(dtype=float), ctype: wp.array(dtype=int), ffsrc: wp.array(dtype=int), cfg: Cfg,
              k: wp.array(dtype=float), p: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
              q: wp.array(dtype=wp.quat), w: wp.array(dtype=wp.vec3), a: wp.array(dtype=wp.vec3),
              ga: wp.array(dtype=wp.vec3), gw: wp.array(dtype=wp.vec3), app: wp.array(dtype=wp.vec4),
              out: wp.array(dtype=wp.vec4)):
    """一次控制更新：用上一拍指令和当前测量更新估计器，再给出本拍指令（写回 app / out）。"""
    i = wp.tid()
    pr = P[i]
    pr.warn = warn[i]
    kk = k[i]
    zero = wp.vec3(0.0, 0.0, 0.0)
    mdl = nominal_model(G, i, X[i], cfg)
    src = ffsrc[i]
    wprev = X[i].wm
    e = estimate(X[i], G, i, app[i], X[i].xh, mdl, p[i], v[i], q[i], w[i], a[i], ga[i], gw[i], cfg)
    fs = wp.min(1.0, cfg.dt / 0.3)
    e.Tl = e.Tl + (e.Tm - e.Tl) * fs
    e.tl = e.tl + (e.tm - e.tl) * fs
    if src != 0:
        e = detect_release(e, pr, kk, G[i, G_FF_THR], G[i, G_DET_FIX], wprev, mdl, gw[i], cfg)
    o = controller(e, pr, G, i, ctype[i], src, kk, zero, zero, zero, zero, mdl, cfg)
    X[i] = o.e
    ga[i] = o.ga
    gw[i] = o.gw
    app[i] = o.cmd
    out[i] = wrench_of(o.cmd, cfg)


class AerialGymLaw:
    """在 torch 张量上运行的控制器批。update() 返回 (n, 6) wrench，可直接交给 AerialGym 的分配器。"""

    def __init__(self, n, plant: Plant, device="cuda:0"):
        self.n, self.device, self.plant, self.cfg = n, device, plant, plant.cfg()
        z = lambda t, sh=n: wp.zeros(sh, dtype=t, device=device)
        self.P, self.X, self.G = z(EnvParam), z(Est), z(float, (n, NG))
        self.ctype, self.ffsrc, self._k = z(int), z(int), z(float)
        self._warn, self._app, self._out = z(wp.vec4), z(wp.vec4), z(wp.vec4)
        self._p, self._v, self._w, self._a, self._q = z(wp.vec3), z(wp.vec3), z(wp.vec3), z(wp.vec3), z(wp.quat)
        self._ga, self._gw = z(wp.vec3), z(wp.vec3)
        self.k, self.warn, self.app = wp.to_torch(self._k), wp.to_torch(self._warn), wp.to_torch(self._app)
        self.vprev = torch.zeros(n, 3, device=device)
        self.init()

    def init(self):
        c = self.plant
        x = np.zeros(self.n, dtype=Est.numpy_dtype())
        x["qm"][:, 3] = 1.0
        x["am"][:, 2] = 9.81
        x["xh"] = x["xi"] = np.sqrt(c.m0 * 9.81 / 4)
        x["eff"] = x["gh"][:, 0] = 0.6                         # 与 sim.id_prior() 一致
        x["gP"][:] = (0.09, 0.0, 0.0625)
        for f in ("Tm", "Tl", "Tc"):
            x[f] = c.m0 * 9.81
        x["cT"] = 1.0 / c.m0
        x["fy"][:, 2] = c.m0 * 9.81
        x["th"] = c.mu_mean
        x["Sg"] = np.eye(4) * c.mu_std ** 2
        self.X = wp.array(x, dtype=Est, device=self.device)
        self._ga.zero_()
        self._gw.zero_()
        self.app[:] = c.m0 * 9.81 / 4
        self.warn[:] = 1e9
        self.k[:] = 0
        self.first = True

    def update(self, p, v, q, w_body, rot_inv):
        """p, v 世界系；q (xyzw)；w_body 机体系；rot_inv(vec) 把世界系向量转到机体系。"""
        if self.first:
            assert not wp.to_torch(self.G)[:, [GI["led"], GI["ad_l"]]].any(), "这个适配器没有接载荷账本"
            self.vprev[:] = v
            self.first = False
        acc = (v - self.vprev) / self.plant.dt
        acc[:, 2] += 9.81
        self.vprev[:] = v
        for a, s in ((self._p, p), (self._v, v), (self._q, q), (self._w, w_body), (self._a, rot_inv(acc))):
            wp.to_torch(a)[:] = s
        wp.launch(ctrl_step, dim=self.n, device=self.device,
                  inputs=[self.P, self._warn, self.X, self.G, self.ctype, self.ffsrc, self.cfg, self._k, self._p,
                          self._v, self._q, self._w, self._a, self._ga, self._gw, self._app, self._out])
        o = wp.to_torch(self._out)
        self.k += 1
        r = torch.zeros(self.n, 6, device=o.device)
        r[:, 2:6] = o
        return r


# =================================================================================
# PhysX 后端
# =================================================================================
@wp.kernel
def k_control(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), X: wp.array(dtype=Est),
              M: wp.array(dtype=Metric), G: wp.array2d(dtype=float), ctype: wp.array(dtype=int),
              ffsrc: wp.array(dtype=int), ffa: wp.array(dtype=wp.vec3), ffw: wp.array(dtype=wp.vec3),
              esa: wp.array(dtype=wp.vec3), esw: wp.array(dtype=wp.vec3), cfg: Cfg, app: wp.array(dtype=wp.vec4),
              act: wp.array(dtype=wp.vec4), kT: wp.array(dtype=wp.vec4), ga: wp.array(dtype=wp.vec3), gw: wp.array(dtype=wp.vec3),
              dcm: wp.array(dtype=float), mass: wp.array(dtype=float), rc: wp.array(dtype=wp.vec3),
              inertia: wp.array(dtype=wp.mat33)):
    """控制阶段 + 载荷状态更新，结果交给 PhysX。"""
    i = wp.tid()
    pr = P[i]
    x = Step()
    x.s = S[i]
    x.e = X[i]
    x.m = M[i]
    if x.s.alive == 1:
        if G[i, G_AD_L] > 0.0:                             # 和 sim.advance 同一个顺序：先按账本换惯量，再算控制
            x.e = ledger_inertia(x.e, pr, G, i, ffsrc[i], float(x.s.k), cfg)
        x = phase_control(x, pr, G, i, ctype[i], ffsrc[i], ffa[i], ffw[i], esa[i], esw[i],
                          nominal_model(G, i, x.e, cfg), cfg)
        x = phase_payload(x, pr, cfg)
        S[i] = x.s
        X[i] = x.e
        M[i] = x.m
        app[i] = x.app
        act[i] = x.act
        kT[i] = x.kT
        ga[i] = x.ga
        gw[i] = x.gw
        dcm[i] = x.dcm
        mass[i] = x.rb.m
        rc[i] = x.rb.rc
        inertia[i] = x.rb.I


@wp.kernel
def k_push(S: wp.array(dtype=EnvState), rc: wp.array(dtype=wp.vec3), qp: wp.array(dtype=wp.quat), p: wp.array(dtype=wp.vec3),
           q: wp.array(dtype=wp.quat), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3)):
    """我们的状态（O 点、机体轴）→ PhysX 根状态（真实质心、惯量主轴；角速度世界系）。"""
    i = wp.tid()
    s = S[i]
    p[i] = s.p + wp.quat_rotate(s.q, rc[i])
    q[i] = wp.normalize(s.q * qp[i])
    v[i] = s.v + wp.quat_rotate(s.q, wp.cross(s.w, rc[i]))
    w[i] = wp.quat_rotate(s.q, s.w)


@wp.kernel
def k_wrench(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), cfg: Cfg, h: float,
             act: wp.array(dtype=wp.vec4), kT: wp.array(dtype=wp.vec4), rc: wp.array(dtype=wp.vec3), qp: wp.array(dtype=wp.quat),
             q: wp.array(dtype=wp.quat), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
             F: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.vec3)):
    """电机滞后 → 合力（作用在质心）与对质心的力矩，在惯量主轴系里表示。"""
    i = wp.tid()
    s = S[i]
    pr = P[i]
    F[i] = wp.vec3(0.0, 0.0, 0.0)
    T[i] = wp.vec3(0.0, 0.0, 0.0)
    if s.alive == 1:
        xo = s.x
        s.x = s.x + (sqrt4(act[i]) - s.x) * (1.0 - wp.exp(0.0 - h / pr.tau))
        xa = (xo + s.x) * 0.5
        W = wrench_of(wp.cw_mul(kT[i], wp.cw_mul(xa, xa)), cfg)
        qb = q[i] * wp.quat_inverse(qp[i])
        wb = wp.quat_rotate_inv(qb, w[i])
        vo = v[i] - wp.quat_rotate(qb, wp.cross(wb, rc[i]))
        Fb = wp.vec3(0.0, 0.0, W[0]) + wp.quat_rotate_inv(qb, pr.wind - vo * pr.cd)
        tv = wp.cross(wp.quat_rotate_inv(qb, vo), wp.vec3(0.0, 0.0, 1.0)) * pr.km        # 平飞速度引起的力矩
        F[i] = wp.quat_rotate_inv(qp[i], Fb)
        T[i] = wp.quat_rotate_inv(qp[i], wp.vec3(W[1], W[2], W[3]) + tv - wp.cross(rc[i], Fb))
        S[i] = s


@wp.kernel
def k_sense(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), X: wp.array(dtype=Est),
            M: wp.array(dtype=Metric), G: wp.array2d(dtype=float), ffsrc: wp.array(dtype=int), cfg: Cfg, seed: int,
            app: wp.array(dtype=wp.vec4), ga: wp.array(dtype=wp.vec3), gw: wp.array(dtype=wp.vec3),
            dcm: wp.array(dtype=float), mass: wp.array(dtype=float), rc: wp.array(dtype=wp.vec3), qp: wp.array(dtype=wp.quat),
            p: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat), v: wp.array(dtype=wp.vec3),
            w: wp.array(dtype=wp.vec3), da: wp.array(dtype=wp.vec3), dw: wp.array(dtype=wp.vec3),
            log: wp.array3d(dtype=float), nlog: int, klog: int):
    i = wp.tid()
    s = S[i]
    if s.alive == 1:
        x = Step()
        v0 = s.v
        w0 = s.w
        q0 = s.q
        s.q = wp.normalize(q[i] * wp.quat_inverse(qp[i]))
        s.p = p[i] - wp.quat_rotate(s.q, rc[i])
        s.w = wp.quat_rotate_inv(s.q, w[i])
        s.v = v[i] - wp.quat_rotate(s.q, wp.cross(s.w, rc[i]))
        x.s = s
        x.e = X[i]
        x.m = M[i]
        x.acc = (s.v - v0) / cfg.dt
        x.alp = (s.w - w0) / cfg.dt
        x.fimu = wp.quat_rotate_inv(wp.normalize(q0 + s.q), x.acc + wp.vec3(0.0, 0.0, 9.81))
        x.app = app[i]
        x.act = app[i]
        x.ga = ga[i]
        x.gw = gw[i]
        x.dcm = dcm[i]
        x.rb.m = mass[i]
        x.rb.rc = rc[i]
        x = phase_sense(x, P[i], G, i, ffsrc[i], nominal_model(G, i, X[i], cfg), seed, cfg)
        S[i] = x.s
        X[i] = x.e
        M[i] = x.m
        da[i] = x.da
        dw[i] = x.dw
        if i < nlog:
            write_log(log, i, klog, x)


class IsaacSim(ReleaseSim):
    """接口与 ReleaseSim 相同，物理由 PhysX 计算。sub：每个控制周期的 PhysX 步数。

    Isaac Gym 的两个限制（用单步探针实测，GPU pipeline）：
      1. 仿真开始后再改刚体属性，质量和主惯量大小生效，质心位置和惯量主轴方向不生效（读回为 0 / 单位阵）；
      2. 先改属性、再在同一拍里写位姿和速度，写入会被忽略。
    所以这里让 PhysX 的刚体坐标系直接落在真实质心、对齐惯量主轴；改完属性先空走一步，再写入状态。"""

    def __init__(self, n, plant=Plant(), device="cuda:0", sub=2, headless=True, urdf=None):
        from isaacgym import gymapi, gymtorch
        import os
        assert plant.rope == 0, "软链场景请用 IsaacChain"
        super().__init__(n, plant, device)
        self.gymapi, self.gt, self.sub, self.h = gymapi, gymtorch, sub, plant.dt / sub
        g = self.gym = gymapi.acquire_gym()
        sp = gymapi.SimParams()
        sp.dt, sp.substeps, sp.use_gpu_pipeline = self.h, 1, True
        sp.up_axis, sp.gravity = gymapi.UP_AXIS_Z, gymapi.Vec3(0, 0, -9.81)
        sp.physx.use_gpu, sp.physx.solver_type = True, 1
        did = int(device.split(":")[-1])
        self.psim = g.create_sim(did, -1 if headless else did, gymapi.SIM_PHYSX, sp)
        o = gymapi.AssetOptions()
        o.collapse_fixed_joints, o.angular_damping, o.linear_damping = True, 0.0, 0.0
        o.max_angular_velocity, o.max_linear_velocity, o.enable_gyroscopic_forces = 1000.0, 1000.0, True
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        urdf = urdf or os.path.join(root, "resources/robots/quad/quad.urdf")
        asset = g.load_asset(self.psim, os.path.dirname(urdf), os.path.basename(urdf), o)
        self.envs, self.actors = [], []
        for i in range(n):
            e = g.create_env(self.psim, gymapi.Vec3(-1, -1, -1), gymapi.Vec3(1, 1, 1), int(n ** 0.5))
            self.envs.append(e)
            self.actors.append(g.create_actor(e, asset, gymapi.Transform(), "quad", i, 1))
        self.nb = g.get_actor_rigid_body_count(self.envs[0], self.actors[0])
        g.prepare_sim(self.psim)
        self.root = gymtorch.wrap_tensor(g.acquire_actor_root_state_tensor(self.psim))
        z = lambda t: wp.zeros(n, dtype=t, device=device)
        self._app, self._act, self._kT = z(wp.vec4), z(wp.vec4), z(wp.vec4)
        self._ga, self._gw = z(wp.vec3), z(wp.vec3)
        self._dcm, self._mass, self._rc, self._I = z(float), z(float), z(wp.vec3), z(wp.mat33)
        self._qp = z(wp.quat)                                                  # 机体轴 → 惯量主轴
        self._p, self._q, self._v, self._w = z(wp.vec3), z(wp.quat), z(wp.vec3), z(wp.vec3)
        self._F, self._T = z(wp.vec3), z(wp.vec3)
        self.F6 = torch.zeros(n, self.nb, 3, device=device)
        self.T6 = torch.zeros(n, self.nb, 3, device=device)
        self._mlast = np.full(n, -1.0)
        self.props_calls = 0

    def _set_props(self):
        """质量变化的飞机才更新 PhysX 刚体属性。返回这一拍有没有更新。"""
        m = self._mass.numpy()
        ch = np.where(np.abs(m - self._mlast) > 1e-6)[0]
        if ch.size == 0:
            return False
        I, qp = self._I.numpy(), self._qp.numpy().copy()
        V = self.gymapi.Vec3
        for i in ch:
            lam, U = np.linalg.eigh(I[i])
            o = [int(np.argmax(np.abs(U[0])))]                                 # 主轴按最接近的机体轴排序，取正方向
            o += [max((c for c in range(3) if c not in o), key=lambda c: abs(U[1, c]))]
            o += [3 - o[0] - o[1]]
            lam, U = lam[o], U[:, o] * np.sign(np.diag(U[:, o]))
            qp[i] = Rotation.from_matrix(U).as_quat()
            pr = self.gym.get_actor_rigid_body_properties(self.envs[i], self.actors[i])
            pr[0].mass = float(m[i])
            pr[0].com = V(0.0, 0.0, 0.0)
            J = self.gymapi.Mat33()
            J.x, J.y, J.z = (V(*[float(lam[k]) * (c == k) for c in range(3)]) for k in range(3))
            pr[0].inertia = J
            self.gym.set_actor_rigid_body_properties(self.envs[i], self.actors[i], pr, recomputeInertia=False)
        self._qp.assign(qp)
        self._mlast[ch] = m[ch]
        self.props_calls += ch.size
        return True

    def step(self, decim=1, log=None, klog=0):
        g, t, n, dev = self.gym, wp.to_torch, self.n, self.device
        nlog = 0 if log is None else log.shape[0]
        lg = log if log is not None else self._nolog
        for j in range(decim):
            wp.launch(k_control, dim=n, device=dev,
                      inputs=[self.P, self.S, self.X, self.M, self.G, self.ctype, self.ffsrc, self.ffa, self.ffw,
                              self.esa, self.esw, self.cfg, self._app, self._act, self._kT, self._ga, self._gw, self._dcm,
                              self._mass, self._rc, self._I])
            if self._set_props():                      # 先空走一步让新属性生效，下面再把真实状态写进去
                g.simulate(self.psim)
                g.fetch_results(self.psim, True)
            wp.launch(k_push, dim=n, device=dev, inputs=[self.S, self._rc, self._qp, self._p, self._q, self._v, self._w])
            self.root[:, 0:3], self.root[:, 3:7] = t(self._p), t(self._q)
            self.root[:, 7:10], self.root[:, 10:13] = t(self._v), t(self._w)
            g.set_actor_root_state_tensor(self.psim, self.gt.unwrap_tensor(self.root))
            for _ in range(self.sub):
                wp.launch(k_wrench, dim=n, device=dev,
                          inputs=[self.P, self.S, self.cfg, self.h, self._act, self._kT, self._rc, self._qp, self._q, self._v,
                                  self._w, self._F, self._T])
                self.F6[:, 0], self.T6[:, 0] = t(self._F), t(self._T)
                g.apply_rigid_body_force_tensors(self.psim, self.gt.unwrap_tensor(self.F6), self.gt.unwrap_tensor(self.T6),
                                                 self.gymapi.LOCAL_SPACE)
                g.simulate(self.psim)
                g.fetch_results(self.psim, True)
                g.refresh_actor_root_state_tensor(self.psim)
                t(self._p)[:], t(self._q)[:] = self.root[:, 0:3], self.root[:, 3:7]
                t(self._v)[:], t(self._w)[:] = self.root[:, 7:10], self.root[:, 10:13]
            wp.launch(k_sense, dim=n, device=dev,
                      inputs=[self.P, self.S, self.X, self.M, self.G, self.ffsrc, self.cfg, self.noise_seed(), self._app,
                              self._ga, self._gw, self._dcm, self._mass, self._rc, self._qp, self._p, self._q, self._v, self._w,
                              self.da, self.dw, lg, nlog, klog + j])


LINK = """  <link name="{n}">
    <inertial><mass value="{m:.8f}"/><origin xyz="0 0 {z:.8f}"/><inertia ixx="{i:.3e}" ixy="0" ixz="0" iyy="{i:.3e}" iyz="0" izz="{iz:.3e}"/></inertial>
{v}  </link>
"""
HINGE = """  <joint name="{n}" type="continuous">
    <parent link="{a}"/><child link="{b}"/><origin xyz="{x:.8f} {y:.8f} {z:.8f}"/><axis xyz="{ax}"/><dynamics damping="{d:.3e}" friction="0"/>
  </joint>
"""


def chain_urdf(mb, Ib, r, lc, mp, seg, chain_m, damp):
    """母机（坐标系放在质心、轴对齐机体）+ 四条链。每条链 seg 节，节与节之间是万向节；最后一节的末端就是子无人机的质心。"""
    ball = lambda z, R, c: (f'    <visual><origin xyz="0 0 {z:.5f}"/><geometry><sphere radius="{R}"/></geometry>'
                            f'<material name="{c}"><color rgba="{c}"/></material></visual>\n')
    o = ['<?xml version="1.0"?>\n<robot name="quad_chain">\n  <link name="base">\n'
         f'    <inertial><mass value="{mb:.8f}"/><inertia ixx="{Ib[0]:.6e}" ixy="0" ixz="0" iyy="{Ib[1]:.6e}" iyz="0" izz="{Ib[2]:.6e}"/></inertial>\n'
         + ball(0, 0.08, "1 1 1 1") + '    <collision><geometry><sphere radius="0.05"/></geometry></collision>\n  </link>\n']      # 一个碰撞体都没有时，GPU 版 PhysX 建环境会崩
    for j in range(4):
        L, pa, at = lc[j] / seg, "base", r[j]
        ml = max(chain_m * L, 1.0e-4)                                              # 每节链子的质量（按每米多重算）
        for s in range(seg):
            a, b, last = f"x{j}_{s}", f"y{j}_{s}", s == seg - 1
            m, z, i = (mp[j] + ml, 0.0 - L, 2.0e-6) if last else (ml, -0.5 * L, ml * L * L / 12 + 1.0e-8)
            o.append(LINK.format(n=a, m=1.0e-4, z=0, i=1.0e-8 + 2.0e-4 * ml * L, iz=1.0e-8, v=""))
            o.append(LINK.format(n=b, m=m, z=z, i=i, iz=i, v=ball(0.0 - L, 0.045, "0.9 0.3 0.1 1") if last else ball(-0.5 * L, 0.006, "0.6 0.6 0.6 1")))
            o.append(HINGE.format(n="h" + a, a=pa, b=a, x=at[0], y=at[1], z=at[2], ax="1 0 0", d=damp))
            o.append(HINGE.format(n="h" + b, a=a, b=b, x=0, y=0, z=0, ax="0 1 0", d=damp))
            pa, at = b, (0.0, 0.0, 0.0 - L)
    return "".join(o) + "</robot>\n"


class IsaacChain(IsaacSim):
    """软链版 PhysX 后端。每架飞机的重量、重心、链长都不同，所以每架单独生成一个模型文件，场景必须在建环境时就定下来。
    seg=1：一节，等于理想的球铰单摆，用来核对精度；seg>1 且 chain_m>0：真的分节链子，带链子自己的重量。
    只支持从悬停开始（起飞前链子堆在地上的那段没做）。投放 = 把那条链的质量清零（Isaac Gym 运行中不能拆关节）。"""

    def __init__(self, n, plant, dist, seed=0, sid=None, seg=1, chain_m=0.0, damp=0.0, sub=4, limp=3.0e-5, device="cuda:0", headless=True, edit=None):
        import os
        import tempfile
        from isaacgym import gymapi, gymtorch
        assert dist.lc_hi > 0.0 and dist.tkh <= 0.0 and dist.buf_hi <= 0.0, "只支持从悬停开始、没有桨下乱流的软链场景"
        ReleaseSim.__init__(self, n, plant, device)
        self.edit, self.args, self.limp, self.damp0 = edit, (seed, dist, np.arange(n) if sid is None else sid), limp, damp
        ReleaseSim.reset(self, seed, dist, sid=self.args[2])
        P = self.P.numpy()
        self.gymapi, self.gt, self.sub, self.h, self.seg = gymapi, gymtorch, sub, plant.dt / sub, seg
        g = self.gym = gymapi.acquire_gym()
        sp = gymapi.SimParams()
        sp.dt, sp.substeps, sp.use_gpu_pipeline = self.h, 1, True
        sp.up_axis, sp.gravity = gymapi.UP_AXIS_Z, gymapi.Vec3(0, 0, -9.81)
        sp.physx.use_gpu, sp.physx.solver_type = True, 1
        sp.physx.num_position_iterations, sp.physx.num_velocity_iterations = 8, 1
        did = int(device.split(":")[-1])
        self.psim = g.create_sim(did, -1 if headless else did, gymapi.SIM_PHYSX, sp)
        o = gymapi.AssetOptions()
        o.angular_damping, o.linear_damping, o.armature, o.default_dof_drive_mode = 0.0, 0.0, 0.0, int(gymapi.DOF_MODE_NONE)
        o.max_angular_velocity, o.max_linear_velocity, o.enable_gyroscopic_forces = 1000.0, 1000.0, True
        self.envs, self.actors, self.assets = [], [], []
        c = P["cb"]
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(n):
                r = np.array(plant.mounts) + np.stack([P[f"dr{j}"][i] for j in range(4)]) - c[i]
                with open(os.path.join(tmp, f"{i}.urdf"), "w") as f:
                    f.write(chain_urdf(P["mb"][i], P["Ib"][i], r, P["lc"][i], P["mp"][i], seg, chain_m, damp))
                self.assets.append(g.load_asset(self.psim, tmp, f"{i}.urdf", o))
        for i in range(n):                                                         # 模型要先全部加载完再建环境，交替着来会崩
            self.envs.append(g.create_env(self.psim, gymapi.Vec3(-1, -1, -1), gymapi.Vec3(1, 1, 1), int(n ** 0.5)))
            self.actors.append(g.create_actor(self.envs[i], self.assets[i], gymapi.Transform(), "quad", i, 1))
            d = g.get_actor_dof_properties(self.envs[i], self.actors[i])
            d["driveMode"], d["stiffness"], d["damping"], d["friction"], d["armature"] = gymapi.DOF_MODE_NONE, 0.0, damp, 0.0, 0.0      # 刚度默认是无穷大，不清零链子就是焊死的
            d["velocity"], d["effort"] = 1000.0, 1000.0
            g.set_actor_dof_properties(self.envs[i], self.actors[i], d)
        e, a = self.envs[0], self.actors[0]
        self.nb, self.nd = g.get_actor_rigid_body_count(e, a), g.get_actor_dof_count(e, a)
        idx = lambda s: g.find_actor_rigid_body_index(e, a, s, gymapi.DOMAIN_ACTOR)
        dof = lambda s: g.find_actor_dof_index(e, a, s, gymapi.DOMAIN_ACTOR)
        self.kid = [idx(f"y{j}_{seg-1}") for j in range(4)]                         # 子无人机所在的刚体
        self.chain = [[idx(f"{t}{j}_{s}") for s in range(seg) for t in "xy"] for j in range(4)]
        g.prepare_sim(self.psim)
        self.root = gymtorch.wrap_tensor(g.acquire_actor_root_state_tensor(self.psim))
        self.body = gymtorch.wrap_tensor(g.acquire_rigid_body_state_tensor(self.psim)).view(n, self.nb, 13)
        self.dofs = gymtorch.wrap_tensor(g.acquire_dof_state_tensor(self.psim)).view(n, self.nd, 2)
        z = lambda t: wp.zeros(n, dtype=t, device=device)
        self._app, self._act, self._kT = z(wp.vec4), z(wp.vec4), z(wp.vec4)
        self._ga, self._gw = z(wp.vec3), z(wp.vec3)
        self._dcm, self._mass, self._rc, self._I = z(float), z(float), z(wp.vec3), z(wp.mat33)
        self._qp = wp.array(np.tile([0, 0, 0, 1.0], (n, 1)), dtype=wp.quat, device=device)      # 模型文件的坐标系就在质心、对齐机体轴
        self._p, self._q, self._v, self._w = z(wp.vec3), z(wp.quat), z(wp.vec3), z(wp.vec3)
        self._F, self._T = z(wp.vec3), z(wp.vec3)
        self.F6, self.T6 = torch.zeros(n, self.nb, 3, device=device), torch.zeros(n, self.nb, 3, device=device)
        self.dof, self.drop = dof, np.zeros((n, 4), bool)
        self.mp = torch.as_tensor(P["mp"], dtype=torch.float32, device=device)
        self.cpl = torch.as_tensor(P["cpl"], dtype=torch.float32, device=device)[:, None, None]
        self.mass0 = [[p.mass for p in g.get_actor_rigid_body_properties(e, a)] for e, a in zip(self.envs, self.actors)]
        self.P0 = P

    def reset(self, seed, dist, sid=None, mask=None):
        """只能重飞建环境时给定的那一批（重量、链长已经写死在模型文件里）；换控制器可以，换场景要新建。"""
        assert seed == self.args[0] and dist == self.args[1], "IsaacChain 只能飞建环境时给定的场景"
        assert mask is None, "IsaacChain 只能整批复位"
        assert sid is None or np.array_equal(torch.as_tensor(sid).cpu().numpy(), self.args[2]), "场景号和建环境时不一致"
        ReleaseSim.reset(self, seed, dist, sid=self.args[2])
        g, n, t = self.gym, self.n, wp.to_torch
        self.P0 = self.P.numpy()
        for i in np.unique(np.argwhere(self.drop)[:, 0]):                          # 上一遍投掉的，重量加回去
            self._masses(i, self.mass0[i])
        for i in range(n):
            self._limp(i, [])
        if self.drop.any():
            g.simulate(self.psim)
            g.fetch_results(self.psim, True)
        self.drop[:], self.k = False, 0
        P, S = self.P.numpy(), self.S.numpy()
        # 初始状态：整条链是直的，方向取 sim.py 给的初始摆角。先绕 x 转、再绕 y 转，把 −z 转到链子方向
        wp.launch(k_push, dim=n, device=self.device, inputs=[self.S, wp.array(P["cb"], dtype=wp.vec3, device=self.device), self._qp, self._p, self._q, self._v, self._w])
        self.root[:, 0:3], self.root[:, 3:7], self.root[:, 7:10], self.root[:, 10:13] = t(self._p), t(self._q), t(self._v), t(self._w)
        self.dofs[:] = 0.0
        for j in range(4):
            R = Rotation.from_quat(S["q"])
            u = R.inv().apply(S["lp"][:, j] - S["p"]) - np.array(self.plant.mounts[j]) - P[f"dr{j}"]
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            self.dofs[:, self.dof(f"hx{j}_0"), 0] = torch.as_tensor(np.arctan2(u[:, 1], -u[:, 2]), dtype=torch.float32, device=self.device)
            self.dofs[:, self.dof(f"hy{j}_0"), 0] = torch.as_tensor(-np.arcsin(np.clip(u[:, 0], -1, 1)), dtype=torch.float32, device=self.device)
        g.set_actor_root_state_tensor(self.psim, self.gt.unwrap_tensor(self.root))
        g.set_dof_state_tensor(self.psim, self.gt.unwrap_tensor(self.dofs))
        self.on = torch.ones(n, 4, 1, device=self.device)

    def _masses(self, i, m):
        pr = self.gym.get_actor_rigid_body_properties(self.envs[i], self.actors[i])
        for b, x in enumerate(m):
            pr[b].mass = x
        self.gym.set_actor_rigid_body_properties(self.envs[i], self.actors[i], pr, recomputeInertia=False)

    def _limp(self, i, gone):
        """投掉的空链子拆不下来，只能让它软塌塌地挂着。几乎没有质量的链节在 PhysX 里会数值发散、反过来拽母机，关节加一点阻尼就好；
        场景随机抽到的不到 10 g 的“子机”比链子还轻，同样处理。"""
        if self.limp > 0.0:
            d = self.gym.get_actor_dof_properties(self.envs[i], self.actors[i])
            d["damping"][:] = self.damp0
            for j in set(gone) | set(np.flatnonzero(self.P0["mp"][i] < 0.01)):
                for s in range(self.seg):
                    d["damping"][self.dof(f"hx{j}_{s}")] = d["damping"][self.dof(f"hy{j}_{s}")] = self.limp
            self.gym.set_actor_dof_properties(self.envs[i], self.actors[i], d)

    def _release(self):
        """到了投放时刻：把整条链和子机的质量清零。"""
        new = np.argwhere((self.k >= self.P0["rel"]) & ~self.drop)
        for i, j in new:
            self.drop[i, j] = True
            m = list(self.mass0[i])
            for l in np.flatnonzero(self.drop[i]):
                for b in self.chain[l]:
                    m[b] = 1.0e-3 if b == self.kid[l] else 1.0e-4                # 清得太小求解器会发散；留 1 g 不影响结果
            self._masses(i, m)
            self._limp(i, np.flatnonzero(self.drop[i]))
        if len(new):
            self.on = torch.as_tensor(~self.drop, dtype=torch.float32, device=self.device)[:, :, None]

    def step(self, decim=1, log=None, klog=0):
        g, t, n, dev = self.gym, wp.to_torch, self.n, self.device
        nlog = 0 if log is None else log.shape[0]
        lg = log if log is not None else self._nolog
        if self.k == 0:
            self.P0 = self.P.numpy()                                               # 复位后外面可能改过投放时刻
        for i in range(decim):
            wp.launch(k_control, dim=n, device=dev,
                      inputs=[self.P, self.S, self.X, self.M, self.G, self.ctype, self.ffsrc, self.ffa, self.ffw,
                              self.esa, self.esw, self.cfg, self._app, self._act, self._kT, self._ga, self._gw, self._dcm,
                              self._mass, self._rc, self._I])
            self._release()
            wp.launch(k_push, dim=n, device=dev, inputs=[self.S, self._rc, self._qp, self._p, self._q, self._v, self._w])
            for _ in range(self.sub):
                wp.launch(k_wrench, dim=n, device=dev,
                          inputs=[self.P, self.S, self.cfg, self.h, self._act, self._kT, self._rc, self._qp, self._q, self._v,
                                  self._w, self._F, self._T])
                self.F6[:, 0], self.T6[:, 0] = t(self._F), t(self._T)
                g.refresh_rigid_body_state_tensor(self.psim)
                b = self.body[:, self.kid]                                           # 子机的空气阻力：只作用在子机上，换到它自己的坐标系
                q, F = b[..., 3:7], -self.cpl * self.mp[:, :, None] * self.on * self._kid_vel(b)
                u = 2 * torch.cross(-q[..., :3], F, dim=-1)
                self.F6[:, self.kid] = F + q[..., 3:4] * u + torch.cross(-q[..., :3], u, dim=-1)
                g.apply_rigid_body_force_tensors(self.psim, self.gt.unwrap_tensor(self.F6), self.gt.unwrap_tensor(self.T6),
                                                 self.gymapi.LOCAL_SPACE)
                g.simulate(self.psim)
                g.fetch_results(self.psim, True)
                g.refresh_actor_root_state_tensor(self.psim)
                t(self._p)[:], t(self._q)[:] = self.root[:, 0:3], self.root[:, 3:7]
                t(self._v)[:], t(self._w)[:] = self.root[:, 7:10], self.root[:, 10:13]
            wp.launch(k_sense, dim=n, device=dev,
                      inputs=[self.P, self.S, self.X, self.M, self.G, self.ffsrc, self.cfg, self.noise_seed(), self._app,
                              self._ga, self._gw, self._dcm, self._mass, self._rc, self._qp, self._p, self._q, self._v, self._w,
                              self.da, self.dw, lg, nlog, klog + i])
            self.k += 1

    def _kid_vel(self, b):
        return b[..., 7:10]

    def kids(self):
        """四个子机的位置（世界系），n×4×3。"""
        self.gym.refresh_rigid_body_state_tensor(self.psim)
        b = self.body[:, self.kid]
        L = torch.as_tensor(self.P0["lc"] / self.seg, dtype=torch.float32, device=self.device)[:, :, None]
        q, u = b[..., 3:7], torch.zeros_like(b[..., :3])
        u[..., 2:] = -L
        t = 2 * torch.cross(q[..., :3], u, dim=-1)
        return (b[..., :3] + u + q[..., 3:4] * t + torch.cross(q[..., :3], t, dim=-1)).cpu().numpy()
