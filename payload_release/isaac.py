"""Isaac Gym / PhysX 后端。

IsaacSim      ：同一套场景、传感器、控制器、指标，只把刚体动力学换成 PhysX，
                用来独立检验 payload_release 的结论不是自家动力学的产物，也用于 viewer 演示。
AerialGymLaw  ：把控制器接进旧的 AerialGym 任务环境，和旧策略同场比较。

注意：使用本模块的脚本必须最先 import isaacgym，再 import torch。
"""
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from .core import Cfg, EnvParam, EnvState, Est, Metric, Plant, ReleaseSim
from .sim import (G_DET_FIX, G_FF_THR, NG, Step, controller, detect_release, estimate, nominal_model, phase_control, phase_payload,
                  phase_sense, sqrt4, wrench_of, write_log)

wp.set_module_options({"enable_backward": False})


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
        x = phase_control(x, pr, G, i, ctype[i], ffsrc[i], ffa[i], ffw[i], esa[i], esw[i],
                          nominal_model(G, i, X[i], cfg), cfg)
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
