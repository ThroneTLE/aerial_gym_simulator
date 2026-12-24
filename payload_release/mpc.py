"""预演层：带扰动预告的模型预测控制（MPC），作为对照组，也可以接在线 GP 组成“GP + MPC + 观测器”。

结构参照 GP-MPC-GESO（Zhang 等，Control Engineering Practice 165, 106587, 2025）：预测模型 = 名义模型 + 学到的残差 + 观测器
估计的扰动，每拍往前预演、只执行第一步。原文对象是麦轮小车，这里换成四旋翼，按悬停点线性化后三个方向解耦：
  水平：位置、速度、倾角、角速度、电机当前角加速度、上一拍指令；竖直：高度、速度、电机当前加速度、上一拍指令。
代价 = Σ(状态偏差加权) + Σ(指令变化)²。本问题里电机极少饱和（由控制分配兜底），无约束最优解有解析式，
等价于“终端代价取无穷时域值”的 MPC：Δu = −K·(状态 − 稳态) − Σ F_j·(第 j 步扰动 − 现在扰动)。
电机滞后按在线辨识值在 9 个网格点之间插值；t_scale > 1 表示按更慢的电机设计，换取稳定裕度。
"""
import numpy as np
import torch
import warp as wp

from .sim import FF_FUSE, GI, Cfg, EnvParam, EnvState, Est, heading, nominal_model, timed_ff, turn, wrench_of

wp.set_module_options({"enable_backward": False})
C_FUSE = wp.constant(FF_FUSE)
G_AD_TAU, G_FF_GAIN, G_PRIOR = wp.constant(GI["ad_tau"]), wp.constant(GI["ff_gain"]), wp.constant(GI["ff_prior"])
WEIGHTS = ["q_p", "q_v", "q_t", "q_w", "q_a", "q_z", "q_vz", "q_az", "t_scale"]
NP = 100                                 # 预告步数 0.5 s（= 释放指令的提前量）
LT = np.linspace(-1.3, 1.3, 9)           # ln(τ/标称 τ) 网格


def dare(A, B, Q):
    """离散 Riccati 方程（指令变化的权重为 1），批量加倍算法。"""
    I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device).expand_as(A)
    G, H = B @ B.transpose(-1, -2), Q.clone()
    for _ in range(40):
        W = torch.linalg.inv(I + G @ H)
        AW = A @ W
        G, H2, A = G + AW @ G @ A.transpose(-1, -2), H + A.transpose(-1, -2) @ H @ W @ A, AW @ A
        done = (H2 - H).abs().amax() < 1e-13 * H2.abs().amax()
        H = H2
        if done:
            break
    return H


def design(q, qa, ts, tau0, dt, lateral):
    """q (c, 状态权重数)；返回 K (c, 9, 状态数)、F (c, 9, NP)、F 的无穷和 (c, 9)。"""
    dev, c, t = q.device, q.shape[0], len(LT)
    n = 5 if lateral else 3
    tau = (tau0 * torch.tensor(np.exp(LT), device=dev)[None] * ts[:, None]).reshape(-1)
    z = lambda *s: torch.zeros(c * t, *s, dtype=torch.float64, device=dev)
    Ac = z(n + 2, n + 2)                                          # 末两列：上一拍指令、扰动
    if lateral:
        Ac[:, 0, 1] = Ac[:, 2, 3] = Ac[:, 3, 4] = Ac[:, 3, 6] = 1
        Ac[:, 1, 2] = 9.81
    else:
        Ac[:, 0, 1] = Ac[:, 1, 2] = Ac[:, 1, 4] = 1
    Ac[:, n - 1, n - 1], Ac[:, n - 1, n] = -1 / tau, 1 / tau
    E5 = torch.matrix_exp(Ac * dt)
    A, B, E = z(n + 1, n + 1), z(n + 1, 1), z(n + 1, 1)
    A[:, :n, :n + 1], E[:, :n, 0] = E5[:, :n, :n + 1], E5[:, :n, n + 1]
    A[:, n, n] = B[:, n, 0] = 1
    Qd = torch.zeros(c, n + 1, dtype=torch.float64, device=dev)
    Qd[:, :q.shape[1]], Qd[:, n - 1] = q, qa
    Q = torch.diag_embed(Qd)[:, None].expand(c, t, n + 1, n + 1).reshape(c * t, n + 1, n + 1)
    P = dare(A, B, Q)
    BT = B.transpose(1, 2)
    Si = 1.0 / (1.0 + BT @ P @ B)
    K = Si * (BT @ P @ A)
    AT = (A - B @ K).transpose(1, 2)
    h, F = P @ E, []
    I = torch.eye(n + 1, dtype=torch.float64, device=dev).expand_as(A)
    S = (Si * (BT @ torch.linalg.solve(I - AT, h)))[:, 0, 0]
    for _ in range(NP):
        F.append((Si * (BT @ h))[:, 0, 0])
        h = AT @ h
    f = lambda x: x.reshape(c, t, -1).float().contiguous()
    return f(K[:, 0]), f(torch.stack(F, 1)), f(S)[..., 0].contiguous()


@wp.func
def lerp3(a: wp.array3d(dtype=float), c: int, t: int, f: float, j: int) -> float:
    return a[c, t, j] + (a[c, t + 1, j] - a[c, t, j]) * f


@wp.kernel
def mpc_law(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), X: wp.array(dtype=Est), G: wp.array2d(dtype=float), cfg: Cfg,
            src: wp.array(dtype=int), cand: wp.array(dtype=int), Kl: wp.array3d(dtype=float), Fl: wp.array3d(dtype=float),
            Sl: wp.array2d(dtype=float), Kz: wp.array3d(dtype=float), Fz: wp.array3d(dtype=float), Sz: wp.array2d(dtype=float),
            lt0: float, dlt: float, nt: int, npv: int, gg: wp.array(dtype=float), gnow: wp.array(dtype=wp.vec2),
            gahead: wp.array(dtype=wp.vec2), fa: wp.array(dtype=wp.vec3), fw: wp.array(dtype=wp.vec3),
            ga: wp.array(dtype=wp.vec3), gw: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = P[i]
    e = X[i]
    k = float(S[i].k)
    c = cand[i]
    mdl = nominal_model(G, i, e, cfg)
    x = wp.clamp((G[i, G_AD_TAU] * e.lag - lt0) / dlt, 0.0, float(nt) - 1.001)
    t0 = int(x)
    fr = x - float(t0)
    W = wrench_of(wp.cw_mul(e.xh, e.xh), cfg)                       # 电机现在给出的力 / 力矩（模型值）
    C = wrench_of(S[i].cmd, cfg)                                    # 上一拍指令，本拍才生效
    a0 = mdl.Ii * wp.vec3(W[1], W[2], 0.0)
    c0 = mdl.Ii * wp.vec3(C[1], C[2], 0.0)
    # ---- 预告：n0 = 释放造成的扰动（现在），sl / sz = Σ F_j·(第 j 步 − 现在) ----
    n0 = wp.vec3(0.0, 0.0, 0.0)
    sl = wp.vec2(0.0, 0.0)
    sz = float(0.0)
    if src[i] == C_FUSE:
        w0 = timed_ff(p, e, C_FUSE, k, 0.0, G[i, G_PRIOR], cfg) * (0.0 - gg[i])
        r0 = mdl.Ii * wp.vec3(w0[1], w0[2], 0.0)
        n0 = wp.vec3(w0[0] / mdl.m, r0[0], r0[1])
        act = 0
        for jj in range(4):
            if k >= p.warn[jj] - float(npv) and e.trg[jj] == 0.0:
                act = 1
        if act == 1:
            last = wp.vec3(0.0, 0.0, 0.0)
            ul = float(0.0)
            uz = float(0.0)
            for j in range(npv):
                wj = timed_ff(p, e, C_FUSE, k + float(j), 0.0, G[i, G_PRIOR], cfg) * (0.0 - gg[i])
                rj = mdl.Ii * wp.vec3(wj[1], wj[2], 0.0)
                last = wp.vec3(wj[0] / mdl.m, rj[0], rj[1]) - n0
                fl = lerp3(Fl, c, t0, fr, j)
                fz = lerp3(Fz, c, t0, fr, j)
                ul = ul + fl
                uz = uz + fz
                sl = sl + wp.vec2(last[1], last[2]) * fl
                sz = sz + last[0] * fz
            sl = sl + wp.vec2(last[1], last[2]) * (Sl[c, t0] + (Sl[c, t0 + 1] - Sl[c, t0]) * fr - ul)
            sz = sz + last[0] * (Sz[c, t0] + (Sz[c, t0 + 1] - Sz[c, t0]) * fr - uz)
    # 解析解按航向 0 推导：机体系的量先转到航向 0 的水平系，算完再转回去
    hd = heading(e.qm)
    dw = turn(wp.vec3(n0[1] + e.edw[0], n0[2] + e.edw[1], 0.0), hd[0], hd[1])
    a0 = turn(a0, hd[0], hd[1])
    c0 = turn(c0, hd[0], hd[1])
    wm = turn(e.wm, hd[0], hd[1])
    sr = turn(wp.vec3(sl[0], sl[1], 0.0), hd[0], hd[1])
    da = n0[0] + e.ed[2]
    # ---- 两个水平方向（统一写成 p'' = g·θ）；偏差都相对航线 ----
    zb = wp.quat_rotate(e.qm, wp.vec3(0.0, 0.0, 1.0))
    zr = wp.normalize(e.ar + wp.vec3(0.0, 0.0, 9.81))
    u = wp.vec2(0.0, 0.0)
    for ax in range(2):
        th = zb[0] - zr[0] + (e.ed[0] + gahead[i][0]) / 9.81
        om = wm[1] - e.wr[1]
        aa = a0[1] + dw[1] - e.alr[1]
        up = c0[1]
        uu = up + dw[1] - e.alr[1]
        s = sr[1]
        if ax == 1:
            th = zb[1] - zr[1] + (e.ed[1] + gahead[i][1]) / 9.81
            om = e.wr[0] - wm[0]
            aa = e.alr[0] - a0[0] - dw[0]
            up = 0.0 - c0[0]
            uu = up - dw[0] + e.alr[0]
            s = 0.0 - sr[0]
        k2 = lerp3(Kl, c, t0, fr, 2)
        tr = wp.clamp((lerp3(Kl, c, t0, fr, 0) * e.pm[ax] + lerp3(Kl, c, t0, fr, 1) * e.vm[ax]) / k2, -0.45, 0.45)
        u[ax] = up - (k2 * (th + tr) + lerp3(Kl, c, t0, fr, 3) * om + lerp3(Kl, c, t0, fr, 4) * aa + lerp3(Kl, c, t0, fr, 5) * uu + s)
    # ---- 竖直方向 ----
    aT = W[0] / mdl.m * zb[2] - 9.81 - e.ar[2]
    cT = C[0] / mdl.m * zb[2] - 9.81 - e.ar[2]
    uT = cT - (lerp3(Kz, c, t0, fr, 0) * wp.clamp(e.pm[2], -1.0, 1.0) + lerp3(Kz, c, t0, fr, 1) * e.vm[2]
               + lerp3(Kz, c, t0, fr, 2) * (aT + da) + lerp3(Kz, c, t0, fr, 3) * (cT + da) + sz)
    uT = wp.clamp(uT + e.ar[2], -8.0, 12.0)
    f = zb * ((uT + 9.81) / wp.max(zb[2], 0.3))                     # 比力沿当前推力方向，竖直分量 = 9.81 + uT
    fa[i] = f - wp.vec3(0.0, 0.0, 9.81) - e.ar
    fw[i] = turn(wp.vec3(0.0 - u[1], u[0], 0.0) - e.alr, hd[0], 0.0 - hd[1])
    ga[i] = wp.vec3(0.0 - gnow[i][0], 0.0 - gnow[i][1], 0.0 - n0[0])
    gw[i] = wp.vec3(0.0 - n0[1], 0.0 - n0[2], 0.0)


class MpcLaw:
    """用法：控制器类型设为 PD、反馈增益由本类置零；每个控制步在 sim.step 之前调用 apply(gp)。"""

    def __init__(self, sim):
        self.sim, g = sim, wp.to_torch(sim.G)
        w, inv = torch.unique(g[:, [GI[k] for k in WEIGHTS]], dim=0, return_inverse=True)      # 同一组权重只解一次
        w = w.double()
        col = lambda *ks: torch.stack([w[:, WEIGHTS.index(k)] for k in ks], 1)
        ts, pl = w[:, WEIGHTS.index("t_scale")], sim.plant
        A = design(col("q_p", "q_v", "q_t", "q_w"), col("q_a")[:, 0], ts, pl.tau0, pl.dt, True)
        B = design(col("q_z", "q_vz"), col("q_az")[:, 0], ts, pl.tau0, pl.dt, False)
        self.keep = (A, B, inv.int().contiguous())
        self.w = [wp.from_torch(z) for z in (*A, *B)]
        self.cand = wp.from_torch(self.keep[2])
        self.gg = wp.from_torch(g[:, GI["ff_gain"]].clone())
        self.zero = wp.zeros(sim.n, dtype=wp.vec2, device=sim.device)
        for k in ("kr", "kw", "kp_xy", "kp_z", "kv_xy", "kv_z", "lead", "ff_over", "ff_gain"):  # 内核自带的反馈和前馈关掉
            g[:, GI[k]] = 0.0

    def apply(self, gp=None):
        s = self.sim
        wp.launch(mpc_law, dim=s.n, device=s.device,
                  inputs=[s.P, s.S, s.X, s.G, s.cfg, s.ffsrc, self.cand, *self.w, float(LT[0]), float(LT[1] - LT[0]), len(LT), NP,
                          self.gg, gp._now if gp else self.zero, gp._ahead if gp else self.zero, s.ffa, s.ffw, s.esa, s.esw])
