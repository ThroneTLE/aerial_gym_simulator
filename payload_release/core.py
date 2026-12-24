"""场景采样、批量仿真类、按释放事件的指标。"""

from dataclasses import dataclass, fields
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import warp as wp

from . import sim
from .sim import (ADRC, FF_DET, FF_EXT, FF_FUSE, FF_ID, FF_ORACLE, GAINS, GI, INDI, L1, NG, PD, PID, Cfg, EnvParam, EnvState,
                  Est, Metric, RewW)

wp.set_module_options(sim.options(__file__))
G9 = 9.81


# =================================================================================
# 标称参数（控制器知道的）与名义平台：和本项目论文表 1 对齐
# =================================================================================
@dataclass
class Plant:
    dt: float = 0.005                  # 控制周期 200 Hz
    nsub: int = 4                      # 每个控制周期的物理子步（1.25 ms）
    delay: int = 1                     # 计算 + 通信延迟（控制步）
    m0: float = 1.5
    I0: Tuple[float, float, float] = (0.02563, 0.02563, 0.05127)
    arm: float = 0.159                 # 电机 x / y 偏移（450 mm 轴距，X 型）
    cyaw: float = 0.01                 # 反扭矩系数 N·m/N
    tmax: float = 10.0                 # 单电机最大推力 N
    tau0: float = 0.04                 # 电机时间常数标称值 s
    mounts: Tuple[Tuple[float, float, float], ...] = (
        (0.2, 0.0, -0.1), (0.0, -0.2, -0.1), (-0.2, 0.0, -0.1), (0.0, 0.2, -0.1))
    s_gyro: float = 0.01               # rad/s      传感器噪声：动捕 + 机载 IMU 的量级
    s_acc: float = 0.2                 # m/s²（含机体振动）
    s_p: float = 0.002                 # m
    s_v: float = 0.01                  # m/s
    s_q: float = 0.0005                # rad
    tc_pv: float = 0.08                # 位置 / 速度估计误差的相关时间 s
    lim_axy: float = 6.0
    lim_az: float = 6.0
    lim_tilt: float = 0.52
    crash_tilt: float = 60.0           # deg
    crash_p: float = 3.0               # m
    window: int = 400                  # 统计窗口：从释放指令发出到真正释放后 400 步 = 2 s
    band_tilt: float = 3.0             # deg
    band_p: float = 0.05               # m
    skip: int = 300                    # 前 1.5 s 不计入全程统计
    td_nom: float = 100.0              # 标称释放机械延迟 0.5 s（步）
    mu_mean: float = 0.15              # 载荷质量先验
    mu_std: float = 0.087
    rope: int = 0                      # 1 = 控制器知道载荷是软链挂的
    imu_label: int = 0                 # 1 = 学习标签由带噪 IMU 算出（模拟只有真机日志）

    def cfg(self) -> Cfg:
        c = Cfg()
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "mounts":
                c.r0, c.r1, c.r2, c.r3 = (wp.vec3(*r) for r in v)
            elif f.name == "I0":
                c.I0 = wp.vec3(*v)
            else:
                setattr(c, f.name, v)
        return c


@wp.struct
class DistW:
    mass_lo: float
    mass_hi: float
    same_mass: float
    kT_common: float
    kT_motor: float
    tau_lo: float
    tau_hi: float
    xd_max: float
    I_rel: float
    m_rel: float
    com_xy: float
    com_z: float
    cd_hi: float
    wind_hi: float
    vsep_hi: float
    sepT_hi: float
    blk_hi: float
    mnt_xy: float
    mnt_z: float
    s_ab: float
    s_gb: float
    s_qb: float
    t1_lo: float
    t1_hi: float
    ti_lo: float
    ti_hi: float
    jit_lo: float
    jit_hi: float
    shuffle: float
    trAx_lo: float
    trAx_hi: float
    trAy_lo: float
    trAy_hi: float
    trT_lo: float
    trT_hi: float
    trk: float
    trB: float
    cd_lo: float
    km_hi: float
    tkh: float
    tkT_lo: float
    tkT_hi: float
    lc_lo: float
    lc_hi: float
    slk_hi: float
    sw0: float
    cpl_lo: float
    cpl_hi: float
    buf_hi: float


@dataclass
class Dist:
    """真实飞机相对标称的不确定性。控制器不知道这些数。"""
    mass_lo: float = 0.0               # 单个载荷质量 kg，四个挂点独立
    mass_hi: float = 0.3
    same_mass: float = 0.0             # 1 = 四个相同（旧代码的做法）
    kT_common: float = 0.08            # 推力系数整体误差 ±（电池电压等）
    kT_motor: float = 0.03             # 单电机差异 ±
    tau_lo: float = 0.02               # 电机时间常数 s，对数均匀（本项目论文表 1 的范围，中位数 = 标称 0.04）
    tau_hi: float = 0.08
    xd_max: float = 1.0                # 控制器不知道的额外延迟：0 ~ xd_max 步，等概率取整
    I_rel: float = 0.10
    m_rel: float = 0.02
    com_xy: float = 0.005              # 空机质心偏置 m
    com_z: float = 0.01
    cd_hi: float = 0.3
    wind_hi: float = 0.3               # N
    vsep_hi: float = 0.0               # 分离速度上限 m/s（冲量 = 载荷质量 × 分离速度）
    sepT_hi: float = 0.0               # 卸载过程时长上限 s（0 = 理想阶跃）
    blk_hi: float = 0.0                # 每个挂载对相邻旋翼的推力遮挡上限
    mnt_xy: float = 0.0                # 载荷质心相对挂点的偏差 m
    mnt_z: float = 0.0
    s_ab: float = 0.1                  # 加速度计残余零偏 m/s²
    s_gb: float = 0.01                 # 陀螺残余零偏 rad/s
    s_qb: float = 0.005                # 姿态残余误差 rad
    t1_lo: float = 2.5                 # 首次释放时刻 s
    t1_hi: float = 3.5
    ti_lo: float = 3.0                 # 释放间隔 s
    ti_hi: float = 3.5
    jit_lo: float = 0.03               # 释放机构延迟抖动 ± s（逐架在此范围内对数均匀取一个规格值）；
    jit_hi: float = 0.03               # 真实延迟 = 标称 0.5 s + U(−抖动, +抖动)
    shuffle: float = 1.0
    trAx_lo: float = 0.0               # 8 字航线：幅值 m、周期 s；trk = 飞航线的比例（其余定点悬停）
    trAx_hi: float = 0.0
    trAy_lo: float = 0.0
    trAy_hi: float = 0.0
    trT_lo: float = 8.0
    trT_hi: float = 8.0
    trk: float = 0.0
    trB: float = 0.0                   # >0：叠加第二个频率分量（幅值 m），航线不再重复
    cd_lo: float = 0.0                 # 线性阻力下限（上限 cd_hi）
    tkh: float = 0.0                   # 起飞高度 m（0 = 从悬停开始）、爬升时长 s
    tkT_lo: float = 2.0
    tkT_hi: float = 2.0
    lc_lo: float = 0.0                 # 软链长度 m（挂点到子机重心）；上限 0 = 刚性固定
    lc_hi: float = 0.0
    slk_hi: float = 0.0                # 起飞前链子松弛量上限 m
    sw0: float = 0.0                   # 初始摆角上限 rad
    cpl_lo: float = 0.0                # 摆动的空气阻尼 1/s
    cpl_hi: float = 0.0
    buf_hi: float = 0.0                # 桨下气流乱推子机的强度上限（重力加速度的倍数）
    km_hi: float = 0.0                 # 平飞速度引起的力矩系数上限 N·m/(m/s)

    def w(self) -> DistW:
        d = DistW()
        for f in fields(self):
            setattr(d, f.name, float(getattr(self, f.name)))
        return d


@wp.kernel
def sample_env(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), X: wp.array(dtype=Est),
               M: wp.array(dtype=Metric), mask: wp.array(dtype=int), sid: wp.array(dtype=int), d: DistW, cfg: Cfg,
               seed: int):
    i = wp.tid()
    if mask[i] != 0:
        r = wp.rand_init(seed, sid[i])
        p = EnvParam()
        m0 = wp.randf(r, d.mass_lo, d.mass_hi)
        m1 = wp.randf(r, d.mass_lo, d.mass_hi)
        m2 = wp.randf(r, d.mass_lo, d.mass_hi)
        m3 = wp.randf(r, d.mass_lo, d.mass_hi)
        if d.same_mass > 0.5:
            m1 = m0
            m2 = m0
            m3 = m0
        p.mp = wp.vec4(m0, m1, m2, m3)
        kc = 1.0 + (wp.randf(r) * 2.0 - 1.0) * d.kT_common
        p.kT = wp.vec4(kc + (wp.randf(r) * 2.0 - 1.0) * d.kT_motor, kc + (wp.randf(r) * 2.0 - 1.0) * d.kT_motor,
                       kc + (wp.randf(r) * 2.0 - 1.0) * d.kT_motor, kc + (wp.randf(r) * 2.0 - 1.0) * d.kT_motor)
        p.tau = d.tau_lo * wp.pow(d.tau_hi / d.tau_lo, wp.randf(r))
        ki = 1.0 + (wp.randf(r) * 2.0 - 1.0) * d.I_rel
        p.Ib = cfg.I0 * ki
        p.mb = cfg.m0 * (1.0 + (wp.randf(r) * 2.0 - 1.0) * d.m_rel)
        p.cb = wp.vec3((wp.randf(r) * 2.0 - 1.0) * d.com_xy, (wp.randf(r) * 2.0 - 1.0) * d.com_xy,
                       (wp.randf(r) * 2.0 - 1.0) * d.com_z)
        p.cd = d.cd_lo + wp.randf(r) * (d.cd_hi - d.cd_lo)
        wa = wp.randf(r) * 6.2831853
        wm = wp.randf(r) * d.wind_hi
        p.wind = wp.vec3(wp.cos(wa) * wm, wp.sin(wa) * wm, (wp.randf(r) * 2.0 - 1.0) * d.wind_hi * 0.3)
        p.vsep = wp.randf(r) * d.vsep_hi
        p.abias = wp.vec3((wp.randf(r) * 2.0 - 1.0) * d.s_ab, (wp.randf(r) * 2.0 - 1.0) * d.s_ab,
                          (wp.randf(r) * 2.0 - 1.0) * d.s_ab)
        p.gbias = wp.vec3((wp.randf(r) * 2.0 - 1.0) * d.s_gb, (wp.randf(r) * 2.0 - 1.0) * d.s_gb,
                          (wp.randf(r) * 2.0 - 1.0) * d.s_gb)
        p.qbias = wp.vec3((wp.randf(r) * 2.0 - 1.0) * d.s_qb, (wp.randf(r) * 2.0 - 1.0) * d.s_qb,
                          (wp.randf(r) * 2.0 - 1.0) * d.s_qb)
        # 非理想分离（放在最后抽样，不改变前面参数的随机序列）
        r2 = wp.rand_init(seed + 7777, sid[i])
        p.tsep = wp.randf(r2) * d.sepT_hi / cfg.dt
        p.blk = wp.randf(r2) * d.blk_hi
        p.dr0 = wp.vec3((wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_z)
        p.dr1 = wp.vec3((wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_z)
        p.dr2 = wp.vec3((wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_z)
        p.dr3 = wp.vec3((wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_xy, (wp.randf(r2) * 2.0 - 1.0) * d.mnt_z)
        # 释放顺序与时刻
        k0 = wp.randf(r)
        k1 = wp.randf(r)
        k2 = wp.randf(r)
        k3 = wp.randf(r)
        if d.shuffle < 0.5:
            k0 = 0.0
            k1 = 1.0
            k2 = 2.0
            k3 = 3.0
        t0 = wp.randf(r, d.t1_lo, d.t1_hi)
        t1 = t0 + wp.randf(r, d.ti_lo, d.ti_hi)
        t2 = t1 + wp.randf(r, d.ti_lo, d.ti_hi)
        t3 = t2 + wp.randf(r, d.ti_lo, d.ti_hi)
        ts = wp.vec4(t0, t1, t2, t3)
        o0 = wp.select(k1 < k0, 0, 1) + wp.select(k2 < k0, 0, 1) + wp.select(k3 < k0, 0, 1)
        o1 = wp.select(k0 < k1, 0, 1) + wp.select(k2 < k1, 0, 1) + wp.select(k3 < k1, 0, 1)
        o2 = wp.select(k0 < k2, 0, 1) + wp.select(k1 < k2, 0, 1) + wp.select(k3 < k2, 0, 1)
        o3 = wp.select(k0 < k3, 0, 1) + wp.select(k1 < k3, 0, 1) + wp.select(k2 < k3, 0, 1)
        q = 1.0 / cfg.dt
        p.rel = wp.vec4(wp.floor(ts[o0] * q), wp.floor(ts[o1] * q), wp.floor(ts[o2] * q), wp.floor(ts[o3] * q))
        jj = d.jit_lo * wp.pow(d.jit_hi / wp.max(d.jit_lo, 1.0e-4), wp.randf(r2)) * q      # 对数均匀
        p.jit = jj
        p.warn = wp.vec4(p.rel[0] - wp.floor(cfg.td_nom + (wp.randf(r2) * 2.0 - 1.0) * jj + 0.5),
                         p.rel[1] - wp.floor(cfg.td_nom + (wp.randf(r2) * 2.0 - 1.0) * jj + 0.5),
                         p.rel[2] - wp.floor(cfg.td_nom + (wp.randf(r2) * 2.0 - 1.0) * jj + 0.5),
                         p.rel[3] - wp.floor(cfg.td_nom + (wp.randf(r2) * 2.0 - 1.0) * jj + 0.5))
        p.xd = wp.floor(wp.min(wp.randf(r2) * (d.xd_max + 1.0), d.xd_max + 0.5))
        p.sid = sid[i]
        r3 = wp.rand_init(seed + 9999, sid[i])                    # 航线（单独的随机流，不影响前面的抽样）
        if wp.randf(r3) < d.trk:
            p.trw = 6.2831853 / wp.randf(r3, d.trT_lo, d.trT_hi)
            p.trp = wp.randf(r3) * 6.2831853
            p.trA = wp.vec3(wp.randf(r3, d.trAx_lo, d.trAx_hi), wp.randf(r3, d.trAy_lo, d.trAy_hi), 0.0)
        p.km = wp.randf(r3) * d.km_hi
        if p.trw > 0.0 and d.trB > 0.0:
            p.trB = wp.vec3(wp.randf(r3, 0.7, 1.0) * d.trB, wp.randf(r3, 0.7, 1.0) * d.trB, 0.0)
            p.trq = wp.randf(r3) * 6.2831853
        p.tatt = 60.0
        p.tkh = d.tkh
        p.tkT = d.tkT_lo + wp.randf(r3) * (d.tkT_hi - d.tkT_lo)
        r4 = wp.rand_init(seed + 5555, sid[i])                    # 软链（单独的随机流）
        p.cpl = d.cpl_lo + wp.randf(r4) * (d.cpl_hi - d.cpl_lo)
        p.buf = wp.randf(r4) * d.buf_hi
        if d.lc_hi > 0.0:
            lc0 = d.lc_lo * wp.pow(d.lc_hi / d.lc_lo, wp.randf(r4))      # 四条是同一种链子，只差 ±10%；短链晃得快、更难飞，所以按比例均匀抽
            for rj in range(4):
                p.lc = sim.set4(p.lc, rj, lc0 * (0.9 + 0.2 * wp.randf(r4)))
                p.flz = sim.set4(p.flz, rj, -1.0e9)
        P[i] = p
        # 初值：悬停在目标点，电机处于空机悬停推力
        s = EnvState()
        s.q = wp.quat(0.0, 0.0, 0.0, 1.0)
        x0 = wp.sqrt(0.25 * cfg.m0 * 9.81)
        s.x = wp.vec4(x0, x0, x0, x0)
        s.cmd = wp.cw_mul(s.x, s.x)
        s.cmd1 = s.cmd
        s.cmd2 = s.cmd
        s.k = 0
        s.alive = 1
        rf = sim.reference(p, 0.0, cfg)
        s.p = rf.p
        if p.trw > 0.0:                                            # 从航线上起步，姿态按期望加速度配平
            s.p = rf.p
            s.v = rf.v
            s.w = rf.w
            s.q = sim.desired_quat(rf.a + wp.vec3(0.0, 0.0, 9.81), 1.0)
        if d.lc_hi > 0.0:                                          # 子机的初始位置：起飞前躺在地上、链子松着；悬停起步则带一点初始摆角
            for rj in range(4):
                ln = p.lc[rj]
                if p.tkh > 0.0:                                 # 还没起飞：子机躺在地上，链子松着
                    ln = ln - wp.randf(r4) * d.slk_hi
                an = wp.randf(r4) * 6.2831853
                sw = wp.randf(r4) * d.sw0
                c = s.p + wp.quat_rotate(s.q, sim.mount(cfg, rj) + sim.mount_err(p, rj)) + wp.vec3(wp.cos(an) * wp.sin(sw), wp.sin(an) * wp.sin(sw), 0.0 - wp.cos(sw)) * ln
                s.lp = sim.set_row(s.lp, rj, c)
                s.lv = sim.set_row(s.lv, rj, s.v)
                if p.tkh > 0.0:
                    p.flz = sim.set4(p.flz, rj, c[2])
            P[i] = p
        S[i] = s
        e = Est()
        e.qm = s.q
        e.am = wp.vec3(0.0, 0.0, 9.81)
        e.xh = s.x
        e.xi = s.x
        e.Tm = cfg.m0 * 9.81
        e.Tc = e.Tm
        e.fy = wp.vec3(0.0, 0.0, cfg.m0 * 9.81)
        e.Tl = e.Tm
        e.cT = 1.0 / cfg.m0
        e.th = wp.vec4(cfg.mu_mean, cfg.mu_mean, cfg.mu_mean, cfg.mu_mean)
        e.Sg = wp.diag(wp.vec4(1.0, 1.0, 1.0, 1.0)) * (cfg.mu_std * cfg.mu_std)
        e.zs = 2.0
        e.kl = -1000.0
        e.kup = -1.0
        e.f1 = wp.vec4(cfg.m0 * 9.81, 0.0, 0.0, 9.81)
        L = sim.vec15()
        Q = sim.mat15()
        Q[0, 0] = 0.017
        Q[1, 1] = 1.5e-4
        Q[2, 2] = 1.5e-4
        for rj in range(4):
            r_ = sim.mount(cfg, rj)
            z_ = wp.vec3(1.0, r_[1], 0.0 - r_[0])
            for a_ in range(3):
                L[3 + 3 * rj + a_] = cfg.mu_mean * z_[a_]
                for b_ in range(3):
                    Q[3 + 3 * rj + a_, 3 + 3 * rj + b_] = cfg.mu_std * cfg.mu_std * z_[a_] * z_[b_]
            Q[4 + 3 * rj, 4 + 3 * rj] = Q[4 + 3 * rj, 4 + 3 * rj] + (cfg.mu_mean * cfg.mu_mean + cfg.mu_std * cfg.mu_std) * 3.0e-4
            Q[5 + 3 * rj, 5 + 3 * rj] = Q[5 + 3 * rj, 5 + 3 * rj] + (cfg.mu_mean * cfg.mu_mean + cfg.mu_std * cfg.mu_std) * 3.0e-4
        e.Lx = L
        e.LP = Q
        e.lx = wp.vec4(cfg.r0[0], cfg.r1[0], cfg.r2[0], cfg.r3[0])
        e.ly = wp.vec4(cfg.r0[1], cfg.r1[1], cfg.r2[1], cfg.r3[1])
        e.on = wp.vec4(1.0, 1.0, 1.0, 1.0)
        ip = sim.id_prior()
        e.gz = wp.vec3(ip[0], ip[0], 0.0)
        e.gC = wp.diag(wp.vec3(ip[1], ip[1], ip[2]))
        e.eff = ip[0]
        e.gh = wp.vec2(ip[0], 0.0)
        e.gP = wp.vec3(ip[1], 0.0, ip[2])
        e.ipx = wp.vec3(s.w[0], 0.0, 0.0)
        e.ipy = wp.vec3(s.w[1], 0.0, 0.0)
        e.ar = rf.a
        e.wr = rf.w
        X[i] = e
        M[i] = Metric()


# =================================================================================
@wp.kernel
def route_kernel(P: wp.array(dtype=EnvParam), cfg: Cfg, o: wp.array2d(dtype=wp.vec3)):
    i, k = wp.tid()
    o[i, k] = sim.reference(P[i], float(k + 1), cfg).p


class ReleaseSim:
    """n 架飞机并行。每架可以有自己的控制器类型、增益、场景。"""

    def __init__(self, n: int, plant: Plant = Plant(), device: str = "cuda:0"):
        self.n, self.plant, self.device = n, plant, device
        self.cfg = plant.cfg()
        z = lambda t, shape=n: wp.zeros(shape, dtype=t, device=device)
        self.P, self.S, self.X, self.M = z(EnvParam), z(EnvState), z(Est), z(Metric)
        self.G = z(float, (n, NG))
        self.ctype, self.ffsrc, self.sid, self.mask = z(int), z(int), z(int), z(int)
        self.ffa, self.ffw = z(wp.vec3), z(wp.vec3)          # 外部前馈（控制用）
        self.esa, self.esw = z(wp.vec3), z(wp.vec3)          # 外部前馈（告诉 ESO）
        self.da, self.dw = z(wp.vec3), z(wp.vec3)            # 真实总扰动（学习标签）
        self.rew, self.rw = z(float), RewW()
        self._nolog = z(float, (1, 1, 1))
        self.seed = 0
        self.edit = None                                     # 可选：采样后修改场景参数的函数 f(sim)，用于鲁棒性测试

    # ---- 设置 ----
    def set_gains(self, table: Dict[str, "float | Sequence | torch.Tensor"], rows=None):
        g = wp.to_torch(self.G)
        for k, v in table.items():
            v = torch.as_tensor(v, dtype=torch.float32, device=g.device)
            if rows is None:
                g[:, GI[k]] = v
            else:
                g[rows, GI[k]] = v

    def set_controller(self, ctype, ffsrc=FF_EXT):
        for a, v in ((self.ctype, ctype), (self.ffsrc, ffsrc)):
            wp.to_torch(a)[:] = torch.as_tensor(v, dtype=torch.int32, device=self.device)

    def reset(self, seed: int, dist: Dist = Dist(), sid=None, mask=None):
        """按场景号采样。同 (seed, sid) → 完全相同的飞机、释放时序与噪声。"""
        self.seed = int(seed)
        if sid is not None:
            wp.to_torch(self.sid)[:] = torch.as_tensor(sid, dtype=torch.int32, device=self.device)
        m = wp.to_torch(self.mask)
        m[:] = 1 if mask is None else mask.int()
        wp.launch(sample_env, dim=self.n, device=self.device,
                  inputs=[self.P, self.S, self.X, self.M, self.mask, self.sid, dist.w(), self.cfg, self.seed])
        if self.edit is not None:
            self.edit(self)

    # ---- 推进 ----
    def step(self, decim: int = 1, log=None, klog: int = 0):
        wp.launch(sim.advance, dim=self.n, device=self.device,
                  inputs=[self.P, self.S, self.X, self.M, self.G, self.ctype, self.ffsrc, self.ffa, self.ffw, self.esa,
                          self.esw, self.da, self.dw, self.rw, self.rew, self.cfg, self.noise_seed(), decim,
                          log if log is not None else self._nolog, 0 if log is None else log.shape[0], klog])

    def noise_seed(self):
        return self.seed * 100003 + 17

    def run(self, seconds: float, nlog: int = 0, chunk: int = 100) -> Optional[torch.Tensor]:
        T = int(round(seconds / self.plant.dt))
        log = wp.zeros((nlog, T, len(sim.LOG_COLS)), dtype=float, device=self.device) if nlog else None
        k = 0
        while k < T:
            c = min(chunk, T - k)
            self.step(c, log, k)
            k += c
        wp.synchronize()
        return wp.to_torch(log) if nlog else None

    def route(self, K: int) -> np.ndarray:
        """参考航线位置 (n, K, 3)，与日志第 k 行对齐。"""
        o = wp.zeros((self.n, K), dtype=wp.vec3, device=self.device)
        wp.launch(route_kernel, dim=(self.n, K), device=self.device, inputs=[self.P, self.cfg, o])
        return o.numpy()

    # ---- 结果 ----
    def events(self) -> Dict[str, np.ndarray]:
        return event_table(self.M.numpy(), self.S.numpy(), self.plant)


def event_table(M: np.ndarray, S: np.ndarray, plant: Plant) -> Dict[str, np.ndarray]:
    """(飞机, 释放序号) 表。坠毁后的事件按最坏值封顶计入，不剔除，避免幸存者偏差。"""
    crashed = S["alive"] == 0
    nrel = M["nrel"]
    j = np.arange(4)[None, :]
    # 坠毁发生在第 nrel-1 次释放之后：该次及之后的事件全部算失败
    fail = crashed[:, None] & (j >= np.maximum(nrel - 1, 0)[:, None])
    dt = plant.dt
    cap = lambda a, worst: np.where(fail, worst, np.asarray(a, dtype=np.float64))
    W = plant.window * dt
    return dict(
        crashed=crashed, fail=fail,
        peak_tilt=cap(M["peak_tilt"], plant.crash_tilt),
        peak_dp=cap(M["peak_dp"], plant.crash_p),
        peak_p=cap(M["peak_p"], plant.crash_p),
        settle_abs=cap(M["settle_abs"] * dt, W),
        settle_rel=cap(M["settle_rel"] * dt, W),
        ise_tilt=cap(M["ise_tilt"], plant.crash_tilt ** 2 * W),
        ise_p=cap(M["ise_p"], plant.crash_p ** 2 * W),
        pre_p=cap(M["pre_p"], plant.crash_p),
        pre_tilt=cap(M["pre_tilt"], plant.crash_tilt),
        rms_p=np.where(crashed, plant.crash_p, np.sqrt(M["sse_p"] / np.maximum(M["n"], 1))),
        rms_tilt=np.where(crashed, plant.crash_tilt, np.sqrt(M["sse_t"] / np.maximum(M["n"], 1))),
        du=M["du"] / np.maximum(M["n"], 1),
        nrel=nrel, crash_k=M["crash_k"])


def episode_seconds(d: Dist, tail: float = 2.2) -> float:
    return d.t1_hi + 3 * d.ti_hi + tail


def summarize(ev: Dict[str, np.ndarray], rows=None, seed: int = 0, boot: int = 1000) -> Dict[str, tuple]:
    """按飞机（而不是按释放事件）做自助法置信区间：同一架飞机的四次释放不独立。"""
    rng = np.random.default_rng(seed)
    n = ev["crashed"].shape[0]
    rows = np.arange(n) if rows is None else np.asarray(rows)
    idx = rng.integers(0, rows.size, size=(boot, rows.size))
    out = {}
    for k in ("peak_tilt", "peak_dp", "peak_p", "settle_abs", "settle_rel", "pre_p", "rms_p", "rms_tilt", "du"):
        a = ev[k][rows]
        a = a.mean(axis=1) if a.ndim == 2 else a
        b = a[idx].mean(axis=1)
        out[k] = (float(a.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    c = ev["crashed"][rows].astype(float)
    b = c[idx].mean(axis=1)
    out["crash"] = (float(c.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    return out
