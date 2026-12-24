"""带预警的学习型扩张状态观测器（PL-ESO）。

问题：线性 ESO 只能等扰动出现后再收敛，带宽又受噪声限制；释放指令（预警）它也用不上。
做法：网络读传感器短历史 + ESO / 电机模型状态 + 释放指令与机构延迟规格，预测三个时刻的总扰动
      （加速度 3 + 角加速度 3）：刚过去的一拍、指令最早生效时、再往后约 30 ms。
      控制律直接抵消预测值，并把“现在”的预测告诉 ESO；ESO 只估计网络没解释掉的部分，
      所以网络有偏差也不会变成静差。
结构：物理先验 + 学习残差。释放效应 = 质量 × 释放概率 × 力臂，是乘法结构，由辨识出的质量和
      “时间先验 / 检测”直接算出；网络只在“上一拍总估计 + 物理预测的增量”之上学残差
      （卸载过程、分离冲量、下洗遮挡、质心偏差、更准的时刻判断）。
训练：监督学习。标签 = 平均加速度 − 标称模型预测。仿真里由真值给出；真机上由 IMU 日志就能算，
      不需要质量、质心等特权信息。数据由网络自己闭环飞出来（DAgger）。
均方误差给出条件期望：释放时刻不确定时，网络自动把“按时间该放了”和“传感器看到放了”两种证据加权。
"""
import math
import time

import torch
import torch.nn as nn
import warp as wp

from . import sim
from .core import ADRC, FF_FUSE, Cfg, Dist, EnvParam, EnvState, Est, Plant, ReleaseSim, episode_seconds

from .ogp import OnlineGP
from .sim import GI, id_prior, nominal_model, reference, release_cdf, set4, timed_ff

wp.set_module_options(sim.options(__file__))
C_FUSE = FF_FUSE

FAST, SLOW = 10, 58             # 每帧快变信号维数（堆叠短历史）、其余观测维数
HIST = 16                       # 80 ms
SA, SW = 0.5, 4.0               # 输出 / 损失尺度：m/s²、rad/s²
LIM_A, LIM_W = 12.0, 150.0      # 网络输出的物理上限（0.6 kg × 0.2 m 折算到模型惯量约 65 rad/s²，要留足余量）
NEAR, FAR = (2, 3), (6, 7, 8)   # 预测拍：第 2 拍是指令最早生效的一拍（1 拍延迟）
CHANNELS = (0., 0., 1., 1., 1., 0.)   # 实际用于控制的通道：竖直加速度、滚转 / 俯仰角加速度
# 安全监督：转速或姿态误差过大（被撞、快要失稳）时，姿态环交回普通 ADRC，稳住 hold 秒后再还给网络。
# kr、kw 按“力矩 / 空机惯量”给，与模型惯量取多大无关
GUARD = dict(w=3.0, e=0.25, hold=0.4, kr=200.0, kw=55.0, wo=20.0)
GCOL = [GI[k] for k in ("kr", "kw", "wo_w")]


@wp.func
def release_effect(p: EnvParam, e: Est, k: float, minv: float, Ii: wp.mat33, cfg: Cfg) -> wp.vec3:
    """按辨识质量和释放概率，到第 k 步释放造成的总扰动 (竖直加速度, 滚转 / 俯仰角加速度)。"""
    c = timed_ff(p, e, C_FUSE, k, 0.0, 1.0, cfg)
    a = Ii * wp.vec3(c[1], c[2], 0.0)
    return wp.vec3(0.0 - c[0] * minv, 0.0 - a[0], 0.0 - a[1])


@wp.kernel
def observe(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), X: wp.array(dtype=Est),
            G: wp.array2d(dtype=float), cfg: Cfg, fast: wp.array2d(dtype=float), slow: wp.array2d(dtype=float),
            phi: wp.array2d(dtype=float)):
    """网络输入。只用真机上拿得到的量：带噪测量、估计器状态、释放指令、机构规格。"""
    i = wp.tid()
    p = P[i]
    e = X[i]
    k = float(S[i].k)
    wg = cfg.m0 * 9.81
    for c in range(3):
        fast[i, c] = e.wm[c] * 4.0
        fast[i, 3 + c] = e.tm[c] * 4.0
    fast[i, 6] = e.am[0]
    fast[i, 7] = e.am[1]
    fast[i, 8] = e.am[2] - 9.81
    fast[i, 9] = (e.Tm / wg - 1.2) * 3.0
    zb = wp.quat_rotate(e.qm, wp.vec3(0.0, 0.0, 1.0))
    for c in range(3):
        slow[i, c] = e.pm[c] * 30.0
        slow[i, 3 + c] = e.vm[c] * 10.0
        slow[i, 6 + c] = e.ed[c]
        slow[i, 9 + c] = e.edw[c] * 0.15
        slow[i, 12 + c] = e.er[c] * 15.0
        slow[i, 15 + c] = e.tl[c] * 4.0
    slow[i, 18] = zb[0] * 20.0
    slow[i, 19] = zb[1] * 20.0
    slow[i, 20] = (e.Tl / wg - 1.2) * 3.0
    for j in range(4):
        w = p.warn[j]
        slow[i, 21 + j] = wp.select(k < w, 0.0, 1.0)
        slow[i, 25 + j] = wp.clamp((k - w) / cfg.td_nom, 0.0, 1.5)
        slow[i, 29 + j] = (e.th[j] - cfg.mu_mean) / cfg.mu_std
        slow[i, 33 + j] = wp.min(e.cus[j], 20.0) * 0.1
        slow[i, 37 + j] = wp.select(e.trg[j] > 0.0, 0.0, 1.0)
        slow[i, 41 + j] = release_cdf(k, w, cfg.td_nom, p.jit)
        slow[i, 45 + j] = release_cdf(k + 3.0, w, cfg.td_nom, p.jit)
        slow[i, 49 + j] = release_cdf(k + 8.0, w, cfg.td_nom, p.jit)
    slow[i, 53] = p.jit * 0.025
    slow[i, 54] = e.lag * 2.0                                   # 在线辨识：电机滞后、控制效能及各自的信息量
    slow[i, 55] = (e.eff - 0.6) * 4.0
    slow[i, 56] = wp.log(id_prior()[2] / e.gP[2]) * 0.3
    slow[i, 57] = wp.log(id_prior()[1] / e.gP[0]) * 0.3
    # 物理预测的释放效应：现在 / 近 / 远 三个预测时刻
    mdl = nominal_model(G, i, e, cfg)
    f0 = release_effect(p, e, k, 1.0 / mdl.m, mdl.Ii, cfg)
    f1 = release_effect(p, e, k + 1.5, 1.0 / mdl.m, mdl.Ii, cfg)
    f2 = release_effect(p, e, k + 6.0, 1.0 / mdl.m, mdl.Ii, cfg)
    for c in range(3):
        phi[i, c] = f0[c]
        phi[i, 3 + c] = f1[c]
        phi[i, 6 + c] = f2[c]


@wp.kernel
def observe_ref(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), cfg: Cfg, ext: wp.array2d(dtype=float)):
    """航线的期望速度、加速度（控制器本来就知道）。"""
    i = wp.tid()
    r = reference(P[i], float(S[i].k), cfg)
    for c in range(3):
        ext[i, c] = r.v[c]
        ext[i, 3 + c] = r.a[c]


@wp.kernel
def hide_preview(P: wp.array(dtype=EnvParam)):
    """消融用：控制器收不到任何释放指令。"""
    i = wp.tid()
    p = P[i]
    p.warn = wp.vec4(1.0e9, 1.0e9, 1.0e9, 1.0e9)
    P[i] = p


@wp.kernel
def vary_release(P: wp.array(dtype=EnvParam), nowarn: float, pair: float):
    """按场景号固定抽一部分飞机：收不到释放指令；或者载荷两个两个同时掉（按先后，第 2 个并到第 1 个，第 4 个并到第 3 个）。"""
    i = wp.tid()
    p = P[i]
    r = wp.rand_init(4242, p.sid)
    if wp.randf(r) < nowarn:
        p.warn = wp.vec4(1.0e9, 1.0e9, 1.0e9, 1.0e9)
    if wp.randf(r) < pair:
        rel = wp.vec4(p.rel[0], p.rel[1], p.rel[2], p.rel[3])
        warn = wp.vec4(p.warn[0], p.warn[1], p.warn[2], p.warn[3])
        for j in range(4):
            n = 0                                            # 排第几个掉
            a = j
            for c in range(4):
                if rel[c] < rel[j]:
                    n += 1
                    if a == j or rel[c] > rel[a]:
                        a = c                                # 排在它前面的那一个
            if n == 1 or n == 3:
                p.rel = set4(p.rel, j, rel[a])
                p.warn = set4(p.warn, j, warn[a])
    P[i] = p


@wp.kernel
def release_age(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), out: wp.array(dtype=float)):
    """训练加权用：收不到指令的飞机，离最近一次真实掉落过了几拍（还没掉过或收得到指令 = -1）。"""
    i = wp.tid()
    p = P[i]
    k = float(S[i].k)
    a = float(-1.0)
    for j in range(4):
        d = k - p.rel[j]
        if p.warn[j] > 1.0e8 and d >= 0.0 and (a < 0.0 or d < a):
            a = d
    out[i] = a


@wp.kernel
def bump(S: wp.array(dtype=EnvState), seed: int, prob: float, dw: float):
    """训练用：每拍以概率 prob 给飞机一个突然的滚转 / 俯仰转速（每轴 ±dw），让网络见过大晃动之后怎么稳回来。"""
    i = wp.tid()
    r = wp.rand_init(seed, i)
    if wp.randf(r) < prob:
        s = S[i]
        s.w = s.w + wp.vec3(wp.randf(r, 0.0 - dw, dw), wp.randf(r, 0.0 - dw, dw), 0.0)
        S[i] = s


@wp.kernel
def shift_eso(X: wp.array(dtype=Est), d: wp.array2d(dtype=float)):
    """把角加速度扰动的估计在网络和 ESO 之间转移，总量不变。"""
    i = wp.tid()
    e = X[i]
    e.edw = e.edw + wp.vec3(d[i, 0], d[i, 1], d[i, 2])
    X[i] = e


@wp.kernel
def get_alive(S: wp.array(dtype=EnvState), out: wp.array(dtype=int)):
    out[wp.tid()] = S[wp.tid()].alive


class EsoNet(nn.Module):
    def __init__(self, hist=HIST, hidden=(256, 128), prior=True, track=False):
        super().__init__()
        d = SLOW + FAST * hist + 9 + 12 + 6 * track         # track：输入里加上航线的期望速度、加速度
        L, i = [], d
        for h in hidden:
            L += [nn.Linear(i, h), nn.ELU()]
            i = h
        last = nn.Linear(i, 18)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*L, last)
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("std", torch.ones(d))
        self.register_buffer("scale", torch.tensor(([SA] * 3 + [SW] * 3) * 3))
        self.register_buffer("lim", torch.tensor(([LIM_A] * 3 + [LIM_W] * 3) * 3))
        self.register_buffer("sphi", torch.tensor([SA, SW, SW] * 3))
        self.prior = prior
        self.meta = dict(hist=hist, hidden=tuple(hidden), prior=prior, track=track)

    def forward(self, x):
        """(n, 18) = 现在 / 近 / 远 三个时刻的总扰动，物理单位。"""
        base = (x[:, -12:-6] * self.scale[:6]).repeat(1, 3)
        if self.prior:                                       # 物理预测的释放增量（相对上一拍）
            dp = (x[:, -21:-12] * self.sphi).view(-1, 3, 3)
            pad = torch.zeros_like(dp)
            base = base + torch.cat([pad[..., :2], dp, pad[..., :1]], dim=2).flatten(1)
        y = base + self.net(((x - self.mean) / self.std).clamp(-6, 6)) * self.scale
        return torch.max(torch.min(y, self.lim), -self.lim)


class Rig:
    """n 架飞机 + 网络闭环。"""

    def __init__(self, n, gains, plant=Plant(), dist=Dist(), hist=HIST, seed=1, preview=True, device="cuda:0",
                 gain_rand=0.0, sim=None, track=False, gp=False, kick=(0.0, 0.0), guard=False, nowarn=0.0, pair=0.0):
        self.sim = sim or ReleaseSim(n, plant, device)        # 也可以传入 IsaacSim
        self.track = track
        self.nowarn, self.pair = nowarn, pair                 # 收不到释放指令、两个同时掉的飞机比例
        self._since = wp.zeros(n, dtype=float, device=device)
        self.since = wp.to_torch(self._since)
        self.kick, self.n_kick = kick, 0                      # (每拍概率, 转速 rad/s)，只在训练时用
        self.gp = OnlineGP(self.sim, **(gp if isinstance(gp, dict) else {})) if gp else None      # 在线 GP：只管水平两轴的航线误差
        self._ext = wp.zeros((n, 6), dtype=float, device=device)
        self.ext = wp.to_torch(self._ext)
        self.n, self.dist, self.hist, self.seed, self.device, self.preview = n, dist, hist, seed, device, preview
        self.kprev = torch.zeros(n, 1, device=device)
        self.guard = dict(GUARD, **(guard if isinstance(guard, dict) else {})) if guard else None
        self.hold = torch.zeros(n, device=device)              # 姿态环还要由普通 ADRC 管多少拍
        self._mv = wp.zeros((n, 3), dtype=float, device=device)
        self.n_guard = 0
        wp.to_torch(self.sim.G).zero_()                       # 传进来的仿真可能刚飞过别的方法，参数不清零会串过来
        self.set_gains(gains, gain_rand)
        self.sim.set_controller(ADRC, FF_FUSE)                # 内核照常做质量辨识 / 释放检测，作为网络输入
        self.horizon = int(episode_seconds(dist, tail=1.5) / plant.dt)
        z = lambda *sh: wp.zeros(sh, dtype=float, device=device)
        t = wp.to_torch
        self._f, self._s, self._phi = z(n, FAST), z(n, SLOW), z(n, 9)
        self.f, self.s, self.phi = t(self._f), t(self._s), t(self._phi)
        self.phi0 = torch.zeros(n, 3, device=device)          # 上一拍的“现在”物理预测
        self.sphi = torch.tensor([SA, SW, SW] * 3, device=device)
        self._alive = wp.zeros(n, dtype=int, device=device)
        self.alive = t(self._alive)
        self.ffa, self.ffw, self.esa, self.esw = t(self.sim.ffa), t(self.sim.ffw), t(self.sim.esa), t(self.sim.esw)
        self.da, self.dw = t(self.sim.da), t(self.sim.dw)
        self.buf = torch.zeros(n, hist, FAST, device=device)
        self.last = torch.zeros(n, 6, device=device)
        self.k = torch.zeros(n, dtype=torch.long, device=device)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.sc = torch.tensor([SA] * 3 + [SW] * 3, device=device)
        self.next_sid = n
        self.use = torch.tensor(CHANNELS, device=device)

    def set_gains(self, g, rand=0.0):
        """rand>0：训练时逐架随机缩放反馈增益，网络对后续调参不敏感。"""
        g = dict(g)
        if rand > 0:
            for k in ("kp_xy", "kp_z", "kv_xy", "kv_z", "kr", "kw", "wo_v", "wo_w"):
                g[k] = g[k] * torch.exp(rand * torch.randn(self.n, device=self.device).clamp(-2, 2))
        self.sim.set_gains(g)
        self.sim.set_gains(dict(ff_gain=0.0))                 # 经典前馈关闭
        self.kprev[:, 0] = torch.as_tensor(g.get("ff_prev", 0.0), device=self.device, dtype=torch.float32)
        if self.guard:
            G, q = wp.to_torch(self.sim.G), self.guard
            i = G[:, GI["i_scale"]]
            self.g_net, self.g_safe = G[:, GCOL].clone(), torch.stack([q["kr"] / i, q["kw"] / i, torch.full_like(i, q["wo"])], 1)

    def sense(self):
        wp.launch(observe, dim=self.n, device=self.device,
                  inputs=[self.sim.P, self.sim.S, self.sim.X, self.sim.G, self.sim.cfg, self._f, self._s, self._phi])
        self.buf = torch.cat([self.buf[:, 1:], self.f[:, None, :]], dim=1)
        if self.nowarn > 0:
            wp.launch(release_age, dim=self.n, device=self.device, inputs=[self.sim.P, self.sim.S, self._since])
        if self.track:
            wp.launch(observe_ref, dim=self.n, device=self.device, inputs=[self.sim.P, self.sim.S, self.sim.cfg, self._ext])

    def x(self):
        rem = torch.cat([self.s[:, 6:9], self.s[:, 9:12] / 0.15], dim=1)      # ESO 剩余估计（物理单位）
        dp = (self.phi - self.phi0.repeat(1, 3)) / self.sphi
        ext = [self.ext] if self.track else []
        x = torch.cat([self.s, self.buf.flatten(1), *ext, dp, (self.last + rem) / self.sc, self.last / self.sc], dim=1)
        return torch.nan_to_num(x, 0.0, 0.0, 0.0).clamp(-200.0, 200.0)

    def _sample(self, mask=None, sid=None):
        self.sim.reset(self.seed, self.dist, sid=sid, mask=mask)
        if not self.preview:
            wp.launch(hide_preview, dim=self.n, device=self.device, inputs=[self.sim.P])
        elif self.nowarn > 0 or self.pair > 0:
            wp.launch(vary_release, dim=self.n, device=self.device, inputs=[self.sim.P, self.nowarn, self.pair])

    def _zero(self, ix):
        for a in (self.ffa, self.ffw, self.esa, self.esw, self.last, self.phi0):
            a[ix] = 0.0

    def reset(self, sid=None, dist=None):
        self.dist = dist or self.dist
        self._sample(sid=torch.arange(self.n, device=self.device, dtype=torch.int32) if sid is None else sid)
        self.k[:] = 0
        self.age[:] = 0
        self._zero(slice(None))
        if self.guard:
            self.hold[:] = 0.0
            wp.to_torch(self.sim.G)[:, GCOL] = self.g_net
        self.sense()
        self.buf[:] = self.f[:, None, :]

    def command(self, y):
        now, near, far = y[:, :6] * self.use, y[:, 6:12] * self.use, y[:, 12:] * self.use
        c = near + self.kprev * (far - near)
        if self.guard:
            self._supervise(now, c)
        self.esa[:], self.esw[:] = -now[:, :3], -now[:, 3:]
        self.ffa[:], self.ffw[:] = -c[:, :3], -c[:, 3:]
        self.last = now
        self.phi0 = self.phi[:, :3].clone()
        if self.gp is not None:
            self.gp.apply()

    def _supervise(self, now, c):
        """晃得太厉害就让普通 ADRC 接管姿态环；交接时 ESO 接过（或交还）网络的估计，总扰动不跳变。"""
        q, was = self.guard, self.hold > 0
        trip = (self.f[:, :2].norm(dim=1) > 4.0 * q["w"]) | (self.s[:, 12:14].norm(dim=1) > 15.0 * q["e"])      # 输入里存的是 4ω、15·误差
        self.hold = torch.where(trip, torch.full_like(self.hold, q["hold"] / self.sim.plant.dt), (self.hold - 1.0).clamp(min=0.0))
        safe = self.hold > 0
        if not bool((safe | was).any()):
            return
        now[safe, 3:], c[safe, 3:] = 0.0, 0.0
        sw = safe ^ was
        self.n_guard += int((sw & safe).sum())
        if bool(sw.any()):
            wp.to_torch(self._mv)[:] = (self.last[:, 3:] - now[:, 3:]) * sw[:, None]
            wp.launch(shift_eso, dim=self.n, device=self.device, inputs=[self.sim.X, self._mv])
            wp.to_torch(self.sim.G)[:, GCOL] = torch.where(safe[:, None], self.g_safe, self.g_net)

    def advance(self):
        """推进一拍；到时或坠毁的飞机自动换新场景。返回刚过去这一拍的真实总扰动。"""
        self.sim.step(1)
        self.k += 1
        self.age += 1
        d = torch.cat([self.da, self.dw], dim=1).clone()
        wp.launch(get_alive, dim=self.n, device=self.device, inputs=[self.sim.S, self._alive])
        done = (self.alive == 0) | (self.k >= self.horizon)
        m = int(done.sum())
        if m:
            wp.to_torch(self.sim.sid)[done] = torch.arange(self.next_sid, self.next_sid + m, device=self.device,
                                                           dtype=torch.int32)
            self.next_sid += m
            self._sample(mask=done)
            self.k[done] = 0
            self.age[done] = 0
            self._zero(done)
        if self.kick[0] > 0:
            self.n_kick += 1
            wp.launch(bump, dim=self.n, device=self.device, inputs=[self.sim.S, 977 * self.seed + self.n_kick, *self.kick])
        self.sense()
        if m:
            self.buf[done] = self.f[done][:, None, :]
        return d


def fit(rig: Rig, updates=6000, net=None, lr=2e-3, batch=16384, cap=600_000, per=8, upd=6, evaluate=None,
        eval_every=1500, seed=0, hidden=(256, 128), verbose=True, keep=0.25, w_event=4.0, mix=1500, w_quiet=0.3,
        prior=True):
    """在线监督训练（按更新次数计，与机器快慢无关）。新网络的前 mix 次更新里，输出逐渐接管控制。
    w_quiet：预警窗口外，抑制相邻两拍输出的抖动（不影响释放时的响应速度）。"""
    torch.manual_seed(seed)
    dev = rig.device
    fresh = net is None
    net = net or EsoNet(rig.hist, hidden, prior, rig.track).to(dev)
    # 发散 / 坠毁前的样本不要。训练里带转速冲击时放宽到 45°、10 rad/s：网络得见过大晃动怎么救回来
    zmax, wmax = (14.0, 40.0) if rig.kick[0] > 0 else (9.0 if rig.track else 5.2, 16.0)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    d, H = net.mean.numel(), FAR[-1]
    z = lambda *sh: torch.zeros(*sh, device=dev)
    X, Xp, Y, E = z(cap, d), z(cap, d), z(cap, 18), z(cap)
    sc = rig.sc.repeat(3)
    FASTW = [SLOW + FAST * (rig.hist - 1) + c for c in range(3)]          # 最新一帧的角速度（×4）
    lim = torch.tensor([LIM_A] * 3 + [LIM_W] * 3, device=dev)
    j0 = int(rig.sim.cfg.imu_label)                                       # IMU 标签：“现在”取下一拍的差分，避开输入里同一份陀螺噪声
    wd = torch.tensor([0.5, 0.5, 1.0, 1.5, 1.5, 0.3] * 3, device=dev)
    rig.reset()
    rig.k[:] = torch.randint(0, rig.horizon, (rig.n,), device=dev)       # 错开相位
    qx, qd, qs = [], [], []
    ptr = full = n_upd = 0
    t0, last_ev, best, hist, ema = time.time(), 0, None, [], None
    while True:
        frac = min(1.0, n_upd / updates)
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * frac)) + 1e-5
        with torch.no_grad():
            for _ in range(per):
                x = rig.x()
                y = net(x) if (n_upd > 0 or not fresh) else z(rig.n, 18)
                if fresh and n_upd < mix:
                    y = y * (n_upd / mix)
                rig.command(y)
                qx.append(x)
                qs = (qs + [rig.since.clone()])[-H:]
                qd.append(rig.advance())
                if len(qx) > H:
                    qx.pop(0)
                    qd = qd[-H:]                                          # qd[j] = qx[0] 之后第 j+1 拍的真实扰动
                    big = torch.stack([(q.abs() / lim).amax(1) for q in qd]).amax(0)
                    bad = ~(big < 1.2) | (qx[0][:, 18:20].abs().amax(1) > zmax) | (qx[-1][:, FASTW].abs().amax(1) > wmax)
                    ok = (rig.age >= H + 1 + 110 * (rig.dist.tkh > 0)) & (torch.rand(rig.n, device=dev) < keep) & ~bad
                    m = int(ok.sum())
                    if m:
                        ix = (ptr + torch.arange(m, device=dev)) % cap
                        x0 = qx[0][ok]
                        X[ix], Xp[ix] = x0, qx[1][ok]
                        Y[ix] = torch.cat([qd[j0][ok]] + [sum(qd[j - 1][ok] for j in hz) / len(hz) for hz in (NEAR, FAR)], 1)
                        c = x0[:, 25:29]                                  # 指令后经过时间 / 标称延迟
                        s0 = qs[0][ok]                                    # 收不到指令的，从真正掉落那一刻起重点学 0.2 s
                        E[ix] = 1.0 + (w_event - 1.0) * (((c > 0) & (c < 1.5)).any(1) | ((s0 >= 0) & (s0 < 0.2 / rig.sim.plant.dt))).float()
                        ptr, full = (ptr + m) % cap, min(full + m, cap)
        if full > 60_000:
            if n_upd == 0 and fresh:
                net.mean.copy_(X[:full].mean(0))
                net.std.copy_(X[:full].std(0) + 1e-2)
            for _ in range(upd):
                b = torch.randint(0, full, (batch,), device=dev)
                yb = net(X[b])
                e = ((yb - Y[b]) / sc).abs()
                l = (torch.where(e < 2.0, 0.25 * e * e, e - 1.0) * wd).mean(1) * E[b]
                if w_quiet > 0:
                    dy = (net(Xp[b])[:, 6:12] - yb[:, 6:12]) / sc[:6]
                    l = l + w_quiet * (dy ** 2 * wd[:6]).mean(1) * (E[b] < 1.5).float()
                l = l.mean()
                opt.zero_grad(set_to_none=True)
                l.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                n_upd += 1
            ema = float(l) if ema is None else 0.98 * ema + 0.02 * float(l)
        if evaluate is not None and (n_upd - last_ev >= eval_every or n_upd >= updates) and n_upd >= mix * fresh:
            last_ev, el = n_upd, time.time() - t0
            r = evaluate(net)
            hist.append(dict(t=el, upd=n_upd, loss=ema, **r))
            if verbose:
                print(f"t={el:5.1f}s upd={n_upd} loss={ema:.4f} " + " ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)
            if best is None or r["J"] < best[0]:
                best = (r["J"], {k: v.detach().clone() for k, v in net.state_dict().items()})
        if n_upd >= updates:
            break
    if best is not None:
        net.load_state_dict(best[1])
    return net, hist


def rollout(net, rig: Rig, dist: Dist, sid=None, seed=555, log=None):
    """完整回合闭环，返回按释放事件的指标表。"""
    rig.seed = seed
    rig.reset(sid=sid, dist=dist)
    with torch.no_grad():
        for k in range(int(episode_seconds(dist) / rig.sim.plant.dt)):
            rig.command(net(rig.x()))
            rig.sim.step(1, log, k)
            rig.sense()
    return rig.sim.events()


def rig_for(net, extra, n, plant, dist, **kw):
    """按训练时的历史长度、是否有预警来搭评估用的闭环。安全监督默认打开（去掉 ESO 的消融版除外：它没有可交接的观测器）。"""
    args = extra.get("args", {})
    return Rig(n, extra["gains"], plant, dist, hist=net.meta["hist"], preview=not args.get("no_preview", False),
               track=net.meta.get("track", False), gp=kw.pop("gp", extra.get("gp", False)), guard=kw.pop("guard", not args.get("no_eso", False)), **kw)


def save(net, path, **extra):
    torch.save(dict(meta=net.meta, state=net.state_dict(), extra=extra), path)


def load(path, device="cuda:0"):
    d = torch.load(path, map_location=device)
    net = EsoNet(**d["meta"]).to(device)
    net.load_state_dict(d["state"])
    return net.eval(), d["extra"]
