"""在线残差学习：每架飞机一个小高斯过程（30 个数据点），边飞边学“航线上会重复出现的误差”。

适用的误差：阻力、机体力矩、质量失配等随速度 / 加速度变化的项，每圈都差不多，飞过一段就能提前补偿。
不适用的误差：释放载荷只发生一次，来不及学，交给 nneso.py 里离线训练、带预告的网络。
思路取自 GP-MPC-GESO（Zhang 等，Control Engineering Practice 165, 106587, 2025）：学习拿走会重复的部分，
观测器只估计剩下的。针对“边飞边放载荷”做了这些改动：
  1. 学力，不学加速度：放下载荷后飞机变轻，同样的阻力对应更大的加速度，但力不变，学到的东西不作废。
     等效质量由推力和加速度计实时算出，质量不匹配的那部分直接算，不用学；
  2. 预测方差当“把握程度”用：没把握时 ESO 开快，有把握后水平 ESO 放慢，少放大传感器噪声，飞机更稳；
  3. 核函数加“分段常值偏置”项：每次释放后质心都变，常值部分交给 ESO，GP 只学随航线变化的部分；
  4. 释放前后的数据不进训练集；每次更新系数时同步修正 ESO 状态，补偿量不跳变。
"""
import warp as wp

from .sim import GI, Cfg, EnvParam, EnvState, Est, nominal_model, reference

wp.set_module_options({"enable_backward": False})
M = 30                                  # 数据点数
CM = wp.constant(M)
G_LEADGP = wp.constant(GI["gp_lead"])
YF, YA = wp.constant(0.8), wp.constant(0.3)          # 输出归一化：N（学力）、m/s²（学加速度，仅消融用）


@wp.func
def feat(pr: EnvParam, k: float, cfg: Cfg) -> wp.vec4:
    r = reference(pr, k, cfg)
    return wp.vec4(r.v[0] / 1.5, r.v[1] / 1.5, r.a[0] / 2.0, r.a[1] / 2.0)


@wp.func
def kern(a: wp.vec4, b: wp.vec4) -> float:
    """线性核（阻力、质量失配都近似线性）+ 平方指数核（其余平滑非线性）。"""
    d = a - b
    return 2.0 * wp.dot(a, b) + 0.5 * wp.exp(-0.5 * wp.dot(d, d) / 0.64)


@wp.func
def mean2(x: wp.vec4, i: int, n: int, X: wp.array2d(dtype=wp.vec4), al: wp.array2d(dtype=wp.vec2)) -> wp.vec2:
    o = wp.vec2(0.0, 0.0)
    for j in range(n):
        o = o + al[i, j] * kern(x, X[i, j])
    return o


@wp.kernel
def gp_step(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), E: wp.array(dtype=Est), G: wp.array2d(dtype=float), cfg: Cfg,
            win: int, nmin: int, bias: int, skip: int, sync: int, force: int, sd0: float, sd1: float,
            cm: wp.array(dtype=float), sd: wp.array(dtype=float), sx: wp.array(dtype=wp.vec4), sy: wp.array(dtype=wp.vec2),
            sn: wp.array(dtype=int), ep: wp.array(dtype=int), cnt: wp.array(dtype=int), X: wp.array2d(dtype=wp.vec4),
            Y: wp.array2d(dtype=wp.vec2), Z: wp.array2d(dtype=int), L: wp.array3d(dtype=float), al: wp.array2d(dtype=wp.vec2),
            zz: wp.array2d(dtype=float), now: wp.array(dtype=wp.vec2), ahead: wp.array(dtype=wp.vec2)):
    i = wp.tid()
    pr = P[i]
    k = float(S[i].k)
    if S[i].k == 0:
        cnt[i] = 0
        sn[i] = 0
        ep[i] = 0
        sx[i] = wp.vec4(0.0, 0.0, 0.0, 0.0)
        sy[i] = wp.vec2(0.0, 0.0)
    if pr.trw > 0.0:
        e = E[i]
        m = nominal_model(G, i, e, cfg).m
        # 等效质量 = 模型推力 / 实测比力（0.15 s 低通）。
        # ys：学到的量 → 控制器模型里的加速度；qa：质量不匹配带来的、与期望加速度成正比的部分
        if S[i].k == 0:
            cm[i] = 1.0 / m
        cm[i] = cm[i] + (e.am[2] / wp.max(e.Tm, 1.0) - cm[i]) * wp.min(1.0, cfg.dt / 0.15)
        me = 1.0 / wp.clamp(cm[i], 0.1, 2.0)
        ys = YF / m
        qa = 1.0 - me / m
        if force == 0:
            ys = YA
            qa = 0.0
        # 指令发出到检测出释放后 0.25 s 之间的数据不用；已释放个数 = 当前所在的“段”
        busy = 0
        seg = 0
        for j in range(4):
            if k >= pr.warn[j]:
                te = e.trg[j]
                if te == 0.0:
                    te = pr.warn[j] + cfg.td_nom + pr.jit
                if k < te + 50.0:
                    busy = 1
                else:
                    seg = seg + 1
        if skip == 0:
            busy = 0
        if busy == 1 or (skip == 1 and seg != ep[i]):
            sn[i] = 0
            sx[i] = wp.vec4(0.0, 0.0, 0.0, 0.0)
            sy[i] = wp.vec2(0.0, 0.0)
        ep[i] = seg
        x0 = feat(pr, k, cfg)
        if busy == 0 and S[i].k > 100:
            r = wp.quat_rotate(e.qm, e.am * me - wp.vec3(0.0, 0.0, e.Tm)) / YF               # 水平残余力 = 等效质量 × 实测比力 − 推力
            if force == 0:
                r = wp.quat_rotate(e.qm, e.am - wp.vec3(0.0, 0.0, e.Tm / m)) / YA
            sx[i] = sx[i] + x0
            sy[i] = sy[i] + wp.vec2(r[0], r[1])
            sn[i] = sn[i] + 1
        n = wp.min(cnt[i], CM)
        if sn[i] >= win:
            old = mean2(x0, i, n, X, al)
            if n < nmin:
                old = wp.vec2(0.0, 0.0)
            c = cnt[i] % CM
            q = 1.0 / float(win)
            X[i, c] = sx[i] * q
            Y[i, c] = sy[i] * q
            Z[i, c] = seg
            cnt[i] = cnt[i] + 1
            sn[i] = 0
            sx[i] = wp.vec4(0.0, 0.0, 0.0, 0.0)
            sy[i] = wp.vec2(0.0, 0.0)
            n = wp.min(cnt[i], CM)
            # Cholesky：K = 核 + 分段偏置 + 噪声
            for a in range(n):
                for b in range(a + 1):
                    v = kern(X[i, a], X[i, b])
                    if bias == 1 or (bias == 2 and Z[i, a] == Z[i, b]):
                        v = v + 25.0
                    if a == b:
                        v = v + 0.0225
                    for t in range(b):
                        v = v - L[i, a, t] * L[i, b, t]
                    if a == b:
                        L[i, a, a] = wp.sqrt(wp.max(v, 1.0e-6))
                    else:
                        L[i, a, b] = v / L[i, b, b]
            for a in range(n):
                v2 = Y[i, a]
                for t in range(a):
                    v2 = v2 - al[i, t] * L[i, a, t]
                al[i, a] = v2 / L[i, a, a]
            for aa in range(n):
                a = n - 1 - aa
                v2 = al[i, a]
                for t in range(a + 1, n):
                    v2 = v2 - al[i, t] * L[i, t, a]
                al[i, a] = v2 / L[i, a, a]
            if n >= nmin and sync == 1:                              # 系数更新引起的跳变由 ESO 状态吸收
                d = (mean2(x0, i, n, X, al) - old) * ys
                e.ed = e.ed - wp.vec3(d[0], d[1], 0.0)
                E[i] = e
        x1 = feat(pr, k + G[i, G_LEADGP], cfg)
        o0 = wp.vec2(x0[2], x0[3]) * (2.0 * qa)
        o1 = wp.vec2(x1[2], x1[3]) * (2.0 * qa)
        if n >= nmin:
            o0 = o0 + mean2(x0, i, n, X, al) * ys
            o1 = o1 + mean2(x1, i, n, X, al) * ys
        lm = cfg.lim_axy                                           # 学到的补偿也要限幅（与位置环同一个上限），正常飞行远碰不到
        now[i] = wp.vec2(wp.clamp(o0[0], 0.0 - lm, lm), wp.clamp(o0[1], 0.0 - lm, lm))
        ahead[i] = wp.vec2(wp.clamp(o1[0], 0.0 - lm, lm), wp.clamp(o1[1], 0.0 - lm, lm))
        # 预测标准差（归一化单位）→ 把握程度，控制水平 ESO 的快慢。常值部分归 ESO 管，所以连同最近一段的偏置一起算
        sd[i] = 9.0
        if n >= nmin:
            sl = Z[i, (cnt[i] - 1) % CM]
            v = kern(x0, x0) + 25.0
            for a in range(n):
                z = kern(x0, X[i, a])
                if bias == 1 or (bias == 2 and Z[i, a] == sl):
                    z = z + 25.0
                for t in range(a):
                    z = z - L[i, a, t] * zz[i, t]
                z = z / L[i, a, a]
                zz[i, a] = z
                v = v - z * z
            sd[i] = wp.sqrt(wp.max(v, 0.0))
        e.gpt = wp.clamp((sd1 - sd[i]) / (sd1 - sd0), 0.0, 1.0)
        E[i] = e
    else:
        now[i] = wp.vec2(0.0, 0.0)
        ahead[i] = wp.vec2(0.0, 0.0)


class OnlineGP:
    """用法：每个控制步，在 sim.step 之前调用 apply()，把学到的水平扰动加到前馈里，并告诉 ESO。

    后几个参数只为消融保留：bias 常值偏置（2 分段、1 全程共用、0 不加），skip 跳过释放前后的数据，sync 更新时同步修正 ESO，
    force 学力（1）还是学加速度（0）。
    sd0 / sd1：预测标准差（单位 0.8 N）低于 sd0 算有把握，高于 sd1 算没把握。"""

    def __init__(self, sim, win=60, nmin=8, bias=2, skip=1, sync=1, force=1, sd0=0.1, sd1=0.4):
        n, dev = sim.n, sim.device
        z = lambda t, sh=n: wp.zeros(sh, dtype=t, device=dev)
        self.sim, self.opt, self.cm, self.sd = sim, (win, nmin, bias, skip, sync, force, sd0, sd1), z(float), z(float)
        self.b = [z(wp.vec4), z(wp.vec2), z(int), z(int), z(int), z(wp.vec4, (n, M)), z(wp.vec2, (n, M)), z(int, (n, M)),
                  z(float, (n, M, M)), z(wp.vec2, (n, M)), z(float, (n, M))]
        self._now, self._ahead = z(wp.vec2), z(wp.vec2)
        self.now, self.ahead = wp.to_torch(self._now), wp.to_torch(self._ahead)
        self.ffa, self.esa = wp.to_torch(sim.ffa), wp.to_torch(sim.esa)

    def apply(self):
        s = self.sim
        wp.launch(gp_step, dim=s.n, device=s.device,
                  inputs=[s.P, s.S, s.X, s.G, s.cfg, *self.opt, self.cm, self.sd, *self.b, self._now, self._ahead])
        self.ffa[:, :2] = -self.ahead
        self.esa[:, :2] = -self.now
