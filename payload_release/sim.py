"""载荷释放问题的精确仿真核心（NVIDIA Warp，一架飞机 = 一段标量代码）。

参考点 O 是机体几何中心（飞控 / IMU 所在处），C 是整机真实质心，r_c = OC（机体系）：

    I_C·dω = τ_O − r_c×F_b − ω×(I_C·ω)                   重力对 C 无力矩
    a_O    = g + R·(F_b/m − dω×r_c − ω×(ω×r_c))

质量、质心、惯量在释放那一拍同时切换；电机是转速一阶滞后；控制器只看得到带噪声的测量、
标称参数和预警信号，看不到真实质量，也看不到真实释放时刻。
"""

import hashlib

import warp as wp


wp.init()

# Warp 1.0 的编译缓存有两个毛病：指纹里混进了结构体的内存地址（每次启动都变，于是每次都从头编译两分多钟），
# 却没有算普通常数的值（改了门限还会用旧程序）。这里改成：结构体按名字算，另外把源码文件的内容算进指纹。
wp.codegen.Struct.__repr__ = lambda s: f"Struct({s.key})"


def options(*files):
    """各模块统一的编译选项：不需要可微（编译快一倍）+ 源码指纹。用法：wp.set_module_options(options(__file__))"""
    h = hashlib.md5()
    for f in (__file__,) + files:
        with open(f, "rb") as r:
            h.update(r.read())
    return {"enable_backward": False, "src": h.hexdigest()}


wp.set_module_options(options())

# ---- 控制器类型 -------------------------------------------------------------------
PD, PID, ADRC, INDI, L1 = 0, 1, 2, 3, 4
CTRL_NAMES = {PD: "PD", PID: "PID", ADRC: "ADRC", INDI: "INDI", L1: "L1"}
C_PID, C_ADRC, C_INDI, C_L1 = wp.constant(PID), wp.constant(ADRC), wp.constant(INDI), wp.constant(L1)
# ---- 前馈来源 -------------------------------------------------------------------
# 外部给定（默认 0，学习模块写这里）/ 辨识+按标称延迟定时 / 全知定时（上界）/ 辨识+检测到真实释放才触发 /
# 辨识+融合：检测到之前按“延迟规格算出的释放概率”撤力，检测到立即撤到位
FF_EXT, FF_ID, FF_ORACLE, FF_DET, FF_FUSE = 0, 1, 2, 3, 4
C_FF_ID, C_FF_ORACLE, C_FF_DET, C_FF_FUSE = (wp.constant(k) for k in (FF_ID, FF_ORACLE, FF_DET, FF_FUSE))

# ---- 增益表列号 -------------------------------------------------------------------
GAINS = [
    "kp_xy", "kp_z", "kv_xy", "kv_z",      # 位置环 1/s², 1/s
    "kr", "kw", "kr_yaw", "kw_yaw",        # 姿态环 1/s², 1/s
    "ki_p", "ki_r",                        # 积分（PID）1/s³
    "wo_v", "wo_w",                        # 扩张状态观测器带宽 rad/s（ADRC）：平动、转动
    "wo_z",                                # 竖直方向的平动带宽；0 = 与 wo_v 相同。竖直噪声不会让飞机歪，可以开得更快
    "fc_lin", "fc_rot",                    # INDI 同步滤波截止频率 Hz
    "fc_z",                                # 竖直方向的 INDI 滤波；0 = 与 fc_lin 相同
    "m_scale", "i_scale",                  # 控制器所用质量 / 惯量相对标称的比例
    "l1_av", "l1_aw", "l1_fv", "l1_fw",    # L1：预测器极点 rad/s、低通 Hz
    "lead",                                # 电机滞后超前补偿系数 0~1
    "ff_gain", "ff_lead", "ff_ramp",       # 定时前馈：幅值系数、提前步数、过渡步数
    "ff_thr",                              # 释放检测门限（对数似然比）
    "ff_over",                             # 前馈的电机滞后超前驱动 κ：等效滞后 τ/(1+κ)
    "ff_prev",                             # 学习模块：用“远期预测 − 近期预测”做提前量的系数
    "ff_prior",                            # 融合前馈：检测到之前，按时间先验撤力的信任度 0~1（0 = 纯检测）
    "ad_tau", "ad_i", "ad_m",              # 在线辨识结果的采用程度（0 = 不用）：电机滞后、控制效能、总质量
    "ad_b",                                # 姿态环带宽随辨识出的电机滞后调整的程度：带宽 × (τ/τ标称)^(−ad_b)
    "rpm",                                 # 1 = 电机转速有回传，用实测转速代替电机模型
    "gp_lead",                             # 在线 GP 补偿的提前步数（抵消姿态环滞后，见 ogp.py）
    "wo_gp",                               # GP 有把握时的水平 ESO 带宽；没把握时用 wo_v；0 = 不随把握程度变
    "led",                                 # 1 = 用载荷账本：起飞后自己称重、不靠指令认出哪几个掉了（代替原来的质量辨识和释放检测）
    "ad_l",                                # 账本算出的惯量（平行轴公式）的采用程度 0~1
    "det_fix",                             # 1 = 原来的释放检测里，残差扣掉已经施加的补偿（0 只为复现旧成绩）
    "q_p", "q_v", "q_t", "q_w", "q_a",     # MPC 权重：位置、速度、倾角、角速度、电机状态（见 mpc.py）
    "q_z", "q_vz", "q_az", "t_scale",      # MPC 竖直方向权重；设计用电机滞后的倍率
]
GI = {n: i for i, n in enumerate(GAINS)}
NG = len(GAINS)
G_KP_XY, G_KP_Z, G_KV_XY, G_KV_Z = (wp.constant(GI[n]) for n in ("kp_xy", "kp_z", "kv_xy", "kv_z"))
G_KR, G_KW, G_KR_YAW, G_KW_YAW = (wp.constant(GI[n]) for n in ("kr", "kw", "kr_yaw", "kw_yaw"))
G_KI_P, G_KI_R, G_WO_V, G_WO_W = (wp.constant(GI[n]) for n in ("ki_p", "ki_r", "wo_v", "wo_w"))
G_FC_LIN, G_FC_ROT, G_M_SCALE, G_I_SCALE = (wp.constant(GI[n]) for n in ("fc_lin", "fc_rot", "m_scale", "i_scale"))
G_AD_TAU, G_AD_I, G_AD_M, G_AD_B = (wp.constant(GI[n]) for n in ("ad_tau", "ad_i", "ad_m", "ad_b"))
G_AD_L, G_DET_FIX, G_LED = (wp.constant(GI[q]) for q in ("ad_l", "det_fix", "led"))
DROP_THR = wp.constant(12.0)           # 账本的脱落检测门限（对数似然比）
G_FF_PRIOR, G_RPM = wp.constant(GI["ff_prior"]), wp.constant(GI["rpm"])
G_WO_Z, G_FC_Z, G_WO_GP = wp.constant(GI["wo_z"]), wp.constant(GI["fc_z"]), wp.constant(GI["wo_gp"])
G_L1_AV, G_L1_AW, G_L1_FV, G_L1_FW, G_LEAD, G_FF_GAIN, G_FF_LEAD, G_FF_RAMP, G_FF_THR, G_FF_OVER = (
    wp.constant(GI[n]) for n in ("l1_av", "l1_aw", "l1_fv", "l1_fw", "lead", "ff_gain", "ff_lead", "ff_ramp",
                                 "ff_thr", "ff_over"))

LOG_COLS = ["px", "py", "pz", "zbx", "zby", "tilt", "wx", "wy", "wz", "T", "tx", "ty", "tz",
            "d_az", "d_wx", "d_wy", "m", "rcx", "rcy", "_",
            "u0", "u1", "u2", "u3",                                # 真正生效的电机指令（含未知延迟）
            "qx", "qy", "qz", "qw", "vx", "vy", "vz",
            "dax", "day", "daz", "dwx", "dwy", "dwz",              # 真实总扰动
            "hax", "hay", "haz", "hwx", "hwy", "hwz"]              # 控制器的估计


vec15 = wp.types.vector(length=15, dtype=float)
mat15 = wp.types.matrix(shape=(15, 15), dtype=float)
mat43 = wp.types.matrix(shape=(4, 3), dtype=float)


@wp.struct
class Cfg:
    dt: float
    nsub: int
    delay: int
    m0: float
    I0: wp.vec3
    arm: float
    cyaw: float
    tmax: float
    tau0: float
    r0: wp.vec3
    r1: wp.vec3
    r2: wp.vec3
    r3: wp.vec3
    s_gyro: float
    s_acc: float
    s_p: float
    s_v: float
    s_q: float
    tc_pv: float
    lim_axy: float
    lim_az: float
    lim_tilt: float
    crash_tilt: float
    crash_p: float
    window: int
    band_tilt: float
    band_p: float
    skip: int          # 起始若干步不计入全程统计（带载起飞后的沉降）
    td_nom: float      # 标称释放机械延迟（步），控制器已知
    mu_mean: float     # 载荷质量先验（辨识用，控制器已知的分布）
    mu_std: float
    rope: int          # 1 = 控制器知道载荷是软链挂的（算惯量时不计入竖直力臂那一项）
    imu_label: int     # 1 = 学习标签用带噪 IMU 计算（真机日志能拿到的量），0 = 用真值


@wp.struct
class RewW:
    tilt: float
    p: float
    w: float
    v: float
    du: float
    crash: float


@wp.struct
class EnvParam:
    mb: float          # 空机真实质量
    Ib: wp.vec3        # 空机真实惯量（对自身质心）
    cb: wp.vec3        # 空机质心偏置
    mp: wp.vec4        # 四个挂点的载荷质量
    kT: wp.vec4        # 每个电机的推力系数误差
    tau: float         # 电机时间常数
    xd: float          # 控制器不知道的额外延迟（步，0 / 1 / 2）
    cd: float          # 线性阻力 N·s/m
    wind: wp.vec3      # 恒定风力（世界系，N）
    rel: wp.vec4       # 每个挂点的真实释放步
    warn: wp.vec4      # 每个挂点的预警（释放指令）步
    jit: float         # 释放机构延迟抖动的规格 ±（步），控制器已知
    vsep: float        # 分离速度 m/s：释放瞬间母机受到冲量 m_i·vsep（沿机体 +z，作用在挂点）
    tsep: float        # 卸载过程时长（步）：载荷不是瞬间离开，而是平滑减到 0
    blk: float         # 挂着的载荷对相邻两个旋翼的下洗遮挡（推力损失比例）
    dr0: wp.vec3       # 各载荷质心相对标称挂点的偏差（控制器不知道）
    dr1: wp.vec3
    dr2: wp.vec3
    dr3: wp.vec3
    abias: wp.vec3
    gbias: wp.vec3
    qbias: wp.vec3
    trA: wp.vec3       # 8 字航线幅值 m（0 = 定点悬停）
    trw: float         # 航线角频率 rad/s、初相
    trp: float
    trB: wp.vec3       # 叠加的第二个频率分量幅值 m（频率比取黄金分割，叠加后航线不再重复）、初相
    trq: float
    km: float          # 平飞速度引起的俯仰 / 滚转力矩 N·m/(m/s)（桨叶挥舞等，控制器不知道）
    att: wp.vec4       # 每个载荷挂上的步（0 = 一开始就挂着）
    tatt: float        # 挂上过程的时长（步）
    tkh: float         # 起飞高度 m（0 = 直接从悬停开始）
    tkT: float         # 爬升时长 s
    lc: wp.vec4          # 软链长度 m（挂点到子机重心）；0 = 刚性固定
    flz: wp.vec4         # 起飞前子机躺着的地面高度 m
    cpl: float         # 子机摆动的空气阻尼 1/s
    buf: float         # 桨下气流乱推子机的强度（重力加速度的倍数）
    mrel: float        # 1 = 指标统一从真正释放那一刻算起（比较有 / 没有指令时用）
    sid: int           # 场景号：同场景号 = 同噪声序列，便于成对比较


@wp.struct
class EnvState:
    p: wp.vec3
    v: wp.vec3
    q: wp.quat
    w: wp.vec3
    x: wp.vec4         # 电机状态 sqrt(推力)
    cmd: wp.vec4       # 等待一拍延迟的电机指令
    cmd1: wp.vec4      # 再早一拍、两拍的指令（控制器不知道的额外延迟）
    cmd2: wp.vec4
    ep: wp.vec3        # 位置 / 速度估计误差（有色噪声）
    ev: wp.vec3
    lp: mat43          # 软链挂着的四个子机的位置、速度（世界系；刚性固定时不用）
    lv: mat43
    k: int
    alive: int


@wp.struct
class Est:
    pm: wp.vec3
    vm: wp.vec3
    qm: wp.quat
    wm: wp.vec3
    am: wp.vec3        # 加速度计（比力，机体系）
    xh: wp.vec4        # 控制器内的电机模型
    Tm: float          # 上一拍平均总推力（模型值）
    tm: wp.vec3        # 上一拍平均力矩（模型值）
    ev: wp.vec3        # 平动 ESO：速度、扰动加速度
    ed: wp.vec3
    ew: wp.vec3        # 转动 ESO：角速度、扰动角加速度
    edw: wp.vec3
    gy: wp.vec3        # INDI 二阶低通（y, dy）
    gyd: wp.vec3
    ty: wp.vec3
    tyd: wp.vec3
    ay: wp.vec3
    ayd: wp.vec3
    fy: wp.vec3
    fyd: wp.vec3
    ip: wp.vec3        # PID 积分
    ir: wp.vec3
    lv: wp.vec3        # L1 预测器与低通
    lw: wp.vec3
    lsv: wp.vec3
    lsw: wp.vec3
    Tl: float          # 推力 / 力矩指令的慢变平均（辨识用）
    tl: wp.vec3
    th: wp.vec4        # 辨识出的四个载荷质量
    Sg: wp.mat44       # 其协方差
    cT: float          # 比力 / 模型推力 的慢变比值（≈ 1/有效质量，检测用）
    cus: wp.vec4       # 每个挂点的释放检测累计量（CUSUM）
    trg: wp.vec4       # 检测到释放的步（0 = 未检测到）
    xff: wp.vec3       # 前馈 (推力, τx, τy) 经电机后的预计响应
    Tc: float          # 本拍指令（期望值，供日志 / 观测）
    tc: wp.vec3
    er: wp.vec3        # 姿态误差
    xi: wp.vec4        # 执行机构在线辨识：标称滞后的电机状态、它对 lnτ 的灵敏度
    sx: wp.vec4
    ipx: wp.vec3       # 辨识用预测器（x 轴 / y 轴）：陀螺、模型角加速度、灵敏度三路的预测值与扰动状态
    idx: wp.vec3
    ipy: wp.vec3
    idy: wp.vec3
    gh: wp.vec2        # 两个待辨识参数：控制效能 g、g·ln(τ/τ标称)
    gP: wp.vec3        # 其协方差（gg, gh, hh）
    lag: float         # ln(τ/τ标称) 的估计（把额外延迟也折算进来）
    eff: float         # 控制效能估计 = 空机惯量 / 真实惯量
    ar: wp.vec3        # 航线的期望加速度、期望角速度（悬停时为 0）；pm / vm 都是相对航线的误差
    wr: wp.vec3
    alr: wp.vec3       # 期望角加速度
    arp: wp.vec3       # 上一拍内航线的平均加速度（观测器用）
    lx: wp.vec4        # 账本：四个挂点的等效力臂 x、y（默认 = 标称挂点）
    ly: wp.vec4
    on: wp.vec4        # 账本：1 = 控制器知道它挂着
    lJ: wp.vec3        # 账本 + 平行轴公式算出的整机惯量（对质心）；0 = 还没算
    gz: wp.vec3        # 分轴控制效能 (滚转, 俯仰, 共用滞后项)
    gC: wp.mat33       # 其协方差
    zr: wp.vec3        # 脱落检测：突变（竖直加速度、滚转 / 俯仰角加速度）的短时平均
    bm: int            # 上一拍最像的组合（位掩码）
    kl: float          # 上一次掉落处理完的步
    cur: int           # 正在处理的掉落：认定的组合、开始的步
    kev: float
    bb: wp.vec3        # 实测加速度与账本刚体模型的平稳偏差（风、推力误差等）
    zs: float          # 平稳飞行时这个突变信号自身的方差（逐架在线量）
    Lx: vec15          # 账本卡尔曼：母机偏差 (推力, 滚转, 俯仰) + 每个挂点 (质量, 质量×y, −质量×x)
    LP: mat15
    f1: wp.vec4        # 同一低通：(推力, 滚转力矩, 俯仰力矩, 竖直比力)
    f2: wp.vec2        # 滚转 / 俯仰角加速度（陀螺差分）
    kup: float         # 离地的步（−1 = 还没离地）
    kn: float          # 账本已用的量测次数
    db: wp.vec3        # 释放检测用的基准：总角加速度扰动，等待释放期间冻结
    gpt: float         # 在线 GP 的把握程度 0~1（由 ogp.py 写入）


@wp.struct
class Metric:
    pend: int          # 1 = 释放指令已发出、尚未真正释放
    p0: wp.vec3        # 本次释放指令发出瞬间的位置（没有指令时为释放瞬间）
    nrel: int          # 已释放个数
    age: int           # 距最近一次释放的步数
    peak_tilt: wp.vec4
    peak_dp: wp.vec4   # 相对 p0 的最大位移
    peak_p: wp.vec4    # 相对目标点的最大误差
    settle_abs: wp.vec4  # 最后一次出带时刻（步），带 = 倾角 & 相对目标点误差
    settle_rel: wp.vec4  # 同上，位移相对 p0
    ise_tilt: wp.vec4
    ise_p: wp.vec4
    pre_p: wp.vec4     # 释放前位置误差（静差，0.25 s 滑动平均）
    pre_tilt: wp.vec4
    acc_p: float
    acc_t: float
    du: float          # 电机指令逐拍变化累计
    n: int
    sse_p: float
    sse_t: float
    crash_k: int


@wp.struct
class Rigid:
    m: float
    rc: wp.vec3
    I: wp.mat33        # 对真实质心，机体轴
    tau: float         # 电机时间常数（只在控制器模型里用）
    Ii: wp.mat33


@wp.struct
class Ref:
    p: wp.vec3
    v: wp.vec3
    a: wp.vec3
    w: wp.vec3         # 期望角速度（机体系，航向 0）


@wp.struct
class Cmd:
    T: float
    tau: wp.vec3
    er: wp.vec3


# =================================================================================
# 基础函数
# =================================================================================
@wp.func
def one_if_zero(x: float) -> float:
    return wp.select(x > 0.0, 1.0, x)


@wp.func
def reference(pr: EnvParam, k: float, cfg: Cfg) -> Ref:
    """8 字航线：x = Ax·sin φ，y = Ay·sin 2φ，z = Az·sin φ，φ = ω·t + φ0；可再叠加一个频率比 1.618 的圆，使航线不重复。
    由微分平坦得到期望角速度。"""
    o = Ref()
    if pr.trw > 0.0:
        w = pr.trw
        f = w * k * cfg.dt + pr.trp
        c1 = wp.cos(f)
        s1 = wp.sin(f)
        c2 = wp.cos(2.0 * f)
        s2 = wp.sin(2.0 * f)
        A = pr.trA
        B = pr.trB
        w3 = 1.618034 * w
        f3 = w3 * k * cfg.dt + pr.trq
        c3 = wp.cos(f3)
        s3 = wp.sin(f3)
        o.p = wp.vec3(A[0] * s1 + B[0] * s3, A[1] * s2 + B[1] * c3, A[2] * s1)
        o.v = wp.vec3(A[0] * c1, 2.0 * A[1] * c2, A[2] * c1) * w + wp.vec3(B[0] * c3, 0.0 - B[1] * s3, 0.0) * w3
        o.a = wp.vec3(A[0] * s1, 4.0 * A[1] * s2, A[2] * s1) * (0.0 - w * w) - wp.vec3(B[0] * s3, B[1] * c3, 0.0) * (w3 * w3)
        j = wp.vec3(A[0] * c1, 8.0 * A[1] * c2, A[2] * c1) * (0.0 - w * w * w) - wp.vec3(B[0] * c3, 0.0 - B[1] * s3, 0.0) * (w3 * w3 * w3)
        F = o.a + wp.vec3(0.0, 0.0, 9.81)
        n = wp.length(F)
        z = F / n
        zd = (j - z * wp.dot(z, j)) / n
        y = wp.normalize(wp.cross(z, wp.vec3(1.0, 0.0, 0.0)))
        o.w = wp.vec3(0.0 - wp.dot(zd, y), wp.dot(zd, wp.cross(y, z)), 0.0)
    if pr.tkh > 0.0:
        u = wp.clamp(k * cfg.dt / pr.tkT, 0.0, 1.0)
        o.p = o.p + wp.vec3(0.0, 0.0, 0.0 - pr.tkh * (1.0 - u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)))
        o.v = o.v + wp.vec3(0.0, 0.0, pr.tkh / pr.tkT * 30.0 * u * u * (1.0 - u) * (1.0 - u))
        o.a = o.a + wp.vec3(0.0, 0.0, pr.tkh / (pr.tkT * pr.tkT) * 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u))
    return o


@wp.func
def clip5(a: wp.vec3) -> wp.vec3:
    """正态噪声截断到 ±5σ。Warp 的 randn 偶尔会取到 log(0) 给出无穷大。"""
    return wp.vec3(wp.clamp(a[0], -5.0, 5.0), wp.clamp(a[1], -5.0, 5.0), wp.clamp(a[2], -5.0, 5.0))


@wp.func
def set4(a: wp.vec4, i: int, x: float) -> wp.vec4:
    b = a
    if i == 0:
        b = wp.vec4(x, a[1], a[2], a[3])
    if i == 1:
        b = wp.vec4(a[0], x, a[2], a[3])
    if i == 2:
        b = wp.vec4(a[0], a[1], x, a[3])
    if i == 3:
        b = wp.vec4(a[0], a[1], a[2], x)
    return b


@wp.func
def mount(cfg: Cfg, i: int) -> wp.vec3:
    r = cfg.r0
    if i == 1:
        r = cfg.r1
    if i == 2:
        r = cfg.r2
    if i == 3:
        r = cfg.r3
    return r


@wp.func
def pt_inertia(m: float, r: wp.vec3) -> wp.mat33:
    return (wp.diag(wp.vec3(1.0, 1.0, 1.0)) * wp.dot(r, r) - wp.outer(r, r)) * m


@wp.func
def frac1(k: float, rel: float, ts: float) -> float:
    """载荷剩余比例：rel 开始卸载，ts 步内平滑降到 0；ts=0 即阶跃。"""
    x = wp.clamp((k - rel + 1.0) / (ts + 1.0), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


@wp.func
def hang1(k: float, att: float, ta: float) -> float:
    """载荷挂上的比例：att 起在 ta 步内平滑升到 1；att=0 表示一开始就挂着。"""
    if att <= 0.0:
        return 1.0
    return 1.0 - frac1(k, att, ta)


@wp.func
def load_frac(pr: EnvParam, k: float) -> wp.vec4:
    return wp.vec4(frac1(k, pr.rel[0], pr.tsep) * hang1(k, pr.att[0], pr.tatt), frac1(k, pr.rel[1], pr.tsep) * hang1(k, pr.att[1], pr.tatt),
                   frac1(k, pr.rel[2], pr.tsep) * hang1(k, pr.att[2], pr.tatt), frac1(k, pr.rel[3], pr.tsep) * hang1(k, pr.att[3], pr.tatt))


@wp.func
def mount_err(pr: EnvParam, j: int) -> wp.vec3:
    r = pr.dr0
    if j == 1:
        r = pr.dr1
    if j == 2:
        r = pr.dr2
    if j == 3:
        r = pr.dr3
    return r


@wp.func
def true_rigid(pr: EnvParam, mu: wp.vec4, cfg: Cfg) -> Rigid:
    """真实整机（含载荷质心偏差）。"""
    o = Rigid()
    r0 = cfg.r0 + pr.dr0
    r1 = cfg.r1 + pr.dr1
    r2 = cfg.r2 + pr.dr2
    r3 = cfg.r3 + pr.dr3
    m = pr.mb + mu[0] + mu[1] + mu[2] + mu[3]
    rc = (pr.cb * pr.mb + r0 * mu[0] + r1 * mu[1] + r2 * mu[2] + r3 * mu[3]) / m
    IO = (wp.diag(pr.Ib) + pt_inertia(pr.mb, pr.cb) + pt_inertia(mu[0], r0) + pt_inertia(mu[1], r1)
          + pt_inertia(mu[2], r2) + pt_inertia(mu[3], r3))
    o.m = m
    o.rc = rc
    o.I = IO - pt_inertia(m, rc)
    o.Ii = wp.inverse(o.I)
    return o


@wp.func
def nominal_model(G: wp.array2d(dtype=float), i: int, e: Est, cfg: Cfg) -> Rigid:
    """控制器使用的模型 = 空机标称值 × 固定比例 × 在线辨识修正。ad_* = 0 时不修正（普通 PD / ADRC / INDI）。"""
    o = Rigid()
    o.m = cfg.m0 * one_if_zero(G[i, G_M_SCALE])
    I0 = cfg.I0 * one_if_zero(G[i, G_I_SCALE])
    o.tau = cfg.tau0
    if G[i, G_AD_TAU] > 0.0:
        o.tau = cfg.tau0 * wp.exp(G[i, G_AD_TAU] * e.lag)
    if G[i, G_AD_I] > 0.0:
        I0 = I0 * wp.pow(0.6 / e.eff, G[i, G_AD_I])
    if G[i, G_AD_M] > 0.0:                                 # 悬停平均推力 ≈ 总重量；以半载为基准
        r = wp.clamp(e.Tl / (9.81 * cfg.m0), 0.8, 3.5) / (1.0 + 2.0 * cfg.mu_mean / cfg.m0)
        o.m = o.m * wp.pow(r, G[i, G_AD_M])
    if G[i, G_AD_L] > 0.0 and e.lJ[0] > 0.0:
        a = G[i, G_AD_L]
        L = e.lJ * one_if_zero(G[i, G_I_SCALE])
        I0 = wp.vec3(wp.pow(I0[0], 1.0 - a) * wp.pow(L[0], a), wp.pow(I0[1], 1.0 - a) * wp.pow(L[1], a), I0[2])
    o.rc = wp.vec3(0.0, 0.0, 0.0)
    o.I = wp.diag(I0)
    o.Ii = wp.diag(wp.vec3(1.0 / I0[0], 1.0 / I0[1], 1.0 / I0[2]))
    return o


@wp.func
def quat_step(q: wp.quat, w: wp.vec3, dt: float) -> wp.quat:
    n = wp.length(w)
    h = 0.5 * n * dt
    s = 0.5 * dt
    if n > 1.0e-6:
        s = wp.sin(h) / n
    return wp.normalize(q * wp.quat(w[0] * s, w[1] * s, w[2] * s, wp.cos(h)))


@wp.func
def wrench_of(T: wp.vec4, cfg: Cfg) -> wp.vec4:
    """四电机推力 → (总推力, τx, τy, τz)。电机：0(+x,−y) 1(−x,−y) 2(−x,+y) 3(+x,+y)。"""
    return wp.vec4(T[0] + T[1] + T[2] + T[3],
                   cfg.arm * (0.0 - T[0] - T[1] + T[2] + T[3]),
                   cfg.arm * (0.0 - T[0] + T[1] + T[2] - T[3]),
                   cfg.cyaw * (0.0 - T[0] + T[1] - T[2] + T[3]))


@wp.func
def allocate(T: float, tau: wp.vec3, cfg: Cfg) -> wp.vec4:
    """带饱和处理的控制分配：滚转 / 俯仰优先，总推力其次，偏航最后。"""
    a = tau[0] / (4.0 * cfg.arm)
    b = tau[1] / (4.0 * cfg.arm)
    c = tau[2] / (4.0 * cfg.cyaw)
    h = wp.abs(a) + wp.abs(b)
    s = wp.min(1.0, 0.5 * cfg.tmax / wp.max(h, 1.0e-6))
    a = a * s
    b = b * s
    h = h * s
    t = wp.clamp(0.25 * T, h, cfg.tmax - h)
    m = wp.min(t - h, cfg.tmax - t - h)
    c = wp.clamp(c, 0.0 - m, m)
    return wp.vec4(t - a - b - c, t - a + b + c, t + a + b - c, t + a - b + c)


@wp.func
def sqrt4(a: wp.vec4) -> wp.vec4:
    return wp.vec4(wp.sqrt(wp.max(a[0], 0.0)), wp.sqrt(wp.max(a[1], 0.0)),
                   wp.sqrt(wp.max(a[2], 0.0)), wp.sqrt(wp.max(a[3], 0.0)))


@wp.func
def clamp3(a: wp.vec3, xy: float, z: float) -> wp.vec3:
    return wp.vec3(wp.clamp(a[0], 0.0 - xy, xy), wp.clamp(a[1], 0.0 - xy, xy), wp.clamp(a[2], 0.0 - z, z))


@wp.func
def desired_quat(F: wp.vec3, lim_tilt: float) -> wp.quat:
    """推力方向 → 期望姿态（航向 0），倾角限幅。"""
    fz = wp.max(F[2], 1.0e-3)
    fh = wp.sqrt(F[0] * F[0] + F[1] * F[1])
    s = wp.min(1.0, wp.tan(lim_tilt) * fz / wp.max(fh, 1.0e-6))
    z = wp.normalize(wp.vec3(F[0] * s, F[1] * s, fz))
    y = wp.normalize(wp.cross(z, wp.vec3(1.0, 0.0, 0.0)))
    x = wp.cross(y, z)
    return wp.quat_from_matrix(wp.mat33(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]))


# =================================================================================
# 控制律：测量 + 估计器状态 → 期望 (总推力, 力矩)
# =================================================================================
@wp.func
def attitude_error(qe: wp.quat) -> wp.vec3:
    """倾角优先的姿态误差：先算把机体 z 轴转到期望推力方向的最短转动，剩下的才算航向误差。

    四旋翼的偏航力矩很小，剩余载荷偏在一侧又受阻力时会压不住航向。直接用整个四元数误差，航向偏过 100° 以后
    滚转 / 俯仰的纠正方向也跟着错，飞机会翻；拆开以后航向偏多少都不影响保持平衡。航向误差很小时两种算法相同。"""
    zd = wp.quat_rotate(qe, wp.vec3(0.0, 0.0, 1.0))          # 期望推力方向，机体系
    n = wp.sqrt(wp.max(2.0 * (1.0 + zd[2]), 1.0e-6))
    qr = wp.quat(0.0 - zd[1] / n, zd[0] / n, 0.0, 0.5 * n)
    qy = wp.quat_inverse(qr) * qe
    return wp.vec3(2.0 * qr[0], 2.0 * qr[1], wp.select(qy[3] < 0.0, 2.0, -2.0) * qy[2])


@wp.func
def heading(q: wp.quat) -> wp.vec2:
    """机体航向的 (cos, sin)。"""
    x = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    n = wp.sqrt(wp.max(x[0] * x[0] + x[1] * x[1], 1.0e-9))
    return wp.vec2(x[0] / n, x[1] / n)


@wp.func
def turn(v: wp.vec3, c: float, s: float) -> wp.vec3:
    """绕 z 轴转动；(c, s) 是转角的余弦、正弦。"""
    return wp.vec3(c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


@wp.func
def control_law(ct: int, G: wp.array2d(dtype=float), i: int, e: Est, mdl: Rigid, ff_a: wp.vec3,
                ff_w: wp.vec3, cfg: Cfg) -> Cmd:
    """ff_a / ff_w：外部前馈（加速度 / 角加速度），同时会告诉 ESO，ESO 只估计剩余部分。"""
    o = Cmd()
    grav = wp.vec3(0.0, 0.0, 9.81)
    zb = wp.quat_rotate(e.qm, wp.vec3(0.0, 0.0, 1.0))
    kp = wp.vec3(G[i, G_KP_XY], G[i, G_KP_XY], G[i, G_KP_Z])
    kv = wp.vec3(G[i, G_KV_XY], G[i, G_KV_XY], G[i, G_KV_Z])
    a_ref = clamp3((wp.cw_mul(kp, e.pm) + wp.cw_mul(kv, e.vm)) * -1.0, cfg.lim_axy, cfg.lim_az)
    m = mdl.m
    I = mdl.I
    # ---- 平动 ----
    a_cmd = a_ref + ff_a + e.ar
    if ct == C_PID:
        a_cmd = a_cmd + e.ip * G[i, G_KI_P]
    if ct == C_ADRC:
        a_cmd = a_cmd - e.ed
    if ct == C_L1:
        a_cmd = a_cmd - e.lsv
    F = (a_cmd + grav) * m
    if ct == C_INDI:
        F = e.fy + (a_cmd - e.ay) * m
    T = wp.max(wp.dot(F, zb), 0.0)
    # ---- 姿态 ----
    qd = desired_quat(F, cfg.lim_tilt)
    qe = wp.quat_inverse(e.qm) * qd
    er = attitude_error(qe)
    wr = wp.quat_rotate(qe, e.wr)                            # 期望角速度是按航向 0 算的，转到实际机体系
    kr = wp.vec3(G[i, G_KR], G[i, G_KR], G[i, G_KR_YAW])
    kw = wp.vec3(G[i, G_KW], G[i, G_KW], G[i, G_KW_YAW])
    if G[i, G_AD_B] > 0.0:                                 # 电机慢就放低姿态带宽，快就提高
        bs = wp.exp(0.0 - G[i, G_AD_B] * e.lag)
        kr = wp.vec3(kr[0] * bs * bs, kr[1] * bs * bs, kr[2])
        kw = wp.vec3(kw[0] * bs, kw[1] * bs, kw[2])
    al = wp.cw_mul(kr, er) - wp.cw_mul(kw, e.wm - wr) + ff_w + wp.quat_rotate(qe, e.alr)
    if ct == C_PID:
        al = al + e.ir * G[i, G_KI_R]
    if ct == C_ADRC:
        al = al - e.edw
    if ct == C_L1:
        al = al - e.lsw
    tau = I * al + wp.cross(e.wm, I * e.wm)
    if ct == C_INDI:
        tau = e.ty + I * (al - e.gyd)
    o.T = T
    o.tau = tau
    o.er = er
    return o


# =================================================================================
# 估计器：每拍测量后更新（所有类型都跑，便于记录，也作为学习模块的输入）
# =================================================================================
@wp.func
def lpf_d(y: wp.vec3, yd: wp.vec3, u: wp.vec3, wc: float, dt: float) -> wp.vec3:
    """二阶低通（ζ=0.707）的导数状态，隐式离散，任意截止频率都稳定。"""
    c = wc * dt
    return (yd + (u - y) * (wc * c)) / (1.0 + 1.41421356 * c + c * c)


@wp.func
def id_prior() -> wp.vec3:
    """在线辨识的先验：控制效能均值 0.6、方差 0.3²；g·ln(τ/τ标称) 均值 0、方差 0.25²。"""
    return wp.vec3(0.6, 0.09, 0.0625)


@wp.func
def identify_actuator(e0: Est, app: wp.vec4, wm: wp.vec3, cfg: Cfg) -> Est:
    """在线估计控制效能（惯量）和电机滞后。只用陀螺和自己发出的指令，激励就是飞行中电机本来的小抖动。

    闭环里直接拿“角加速度 ÷ 力矩”会严重偏低：控制器总在反着扰动出力，扰动被抵消，看起来像是控制没效果。
    所以把扰动也写进模型：先过一个带扰动状态的预测器，再用它预测不了的部分（新息）做两参数卡尔曼滤波。"""
    e = e0
    dt = cfg.dt
    b = 1.0 - wp.exp(0.0 - dt / cfg.tau0)
    xc = sqrt4(app)
    xn = e.xi + (xc - e.xi) * b
    sn = e.sx + (e.xi - xc - e.sx) * b                          # s' = [−(指令 − x) − s] / τ
    xm = (e.xi + xn) * 0.5
    W = wrench_of(wp.cw_mul(xm, xm), cfg)
    Ws = wrench_of(wp.cw_mul(xm, e.sx + sn), cfg)
    e.xi = xn
    e.sx = sn
    I = cfg.I0
    ux = wp.vec3(0.0, (W[1] - e.wm[1] * e.wm[2] * (I[2] - I[1])) / I[0], Ws[1] / I[0])
    uy = wp.vec3(0.0, (W[2] - e.wm[2] * e.wm[0] * (I[0] - I[2])) / I[1], Ws[2] / I[1])
    # 三路信号过同一个预测器，极点都在 50 rad/s
    b = wp.exp(0.0 - 50.0 * dt)
    l1 = 1.0 - b * b
    l2 = (1.0 - b) * (1.0 - b) / dt
    px = e.ipx + (ux + e.idx) * dt
    py = e.ipy + (uy + e.idy) * dt
    rx = wp.vec3(wm[0], 0.0, 0.0) - px
    ry = wp.vec3(wm[1], 0.0, 0.0) - py
    e.ipx = px + rx * l1
    e.ipy = py + ry * l1
    e.idx = e.idx + rx * l2
    e.idy = e.idy + ry * l2
    # 参数会随载荷释放而变：按“4 s 相关时间的缓慢游走”处理，没有激励时回到先验
    pr = id_prior()
    a = wp.exp(0.0 - dt / 4.0)
    g = float(pr[0] + (e.gh[0] - pr[0]) * a)
    h = float(e.gh[1] * a)
    pg = float(e.gP[0] * a * a + pr[1] * (1.0 - a * a))
    pc = float(e.gP[1] * a * a)
    ph = float(e.gP[2] * a * a + pr[2] * (1.0 - a * a))
    s2 = 1.3 * cfg.s_gyro / b
    s2 = s2 * s2
    for c in range(2):
        q = wp.select(c == 0, ry, rx)
        yy = 0.0 - q[1]
        zz = 0.0 - q[2]
        r = q[0] - g * yy - h * zz
        kg = pg * yy + pc * zz
        kh = pc * yy + ph * zz
        qq = yy * kg + zz * kh
        S = qq + s2 * (1.0 + r * r / (qq + s2))                 # 新息越反常（释放瞬间的冲击）越少信
        g = g + kg * r / S
        h = h + kh * r / S
        pgn = pg - kg * kg / S
        pcn = pc - kg * kh / S
        phn = ph - kh * kh / S
        pg = pgn
        pc = pcn
        ph = phn
    C = e.gC * (a * a) + wp.diag(wp.vec3(pr[1], pr[1], pr[2])) * (1.0 - a * a)
    t = wp.vec3(pr[0], pr[0], 0.0) + (e.gz - wp.vec3(pr[0], pr[0], 0.0)) * a
    for c in range(2):
        q = wp.select(c == 0, ry, rx)
        hv = wp.select(c == 0, wp.vec3(0.0, 0.0 - q[1], 0.0 - q[2]), wp.vec3(0.0 - q[1], 0.0, 0.0 - q[2]))
        r = q[0] - wp.dot(hv, t)
        Ch = C * hv
        qq = wp.dot(hv, Ch)
        S = qq + s2 * (1.0 + r * r / (qq + s2))
        t = t + Ch * (r / S)
        C = C - wp.outer(Ch, Ch) * (1.0 / S)
    e.gz = t
    e.gC = C
    e.gh = wp.vec2(g, h)
    e.gP = wp.vec3(pg, pc, ph)
    e.eff = wp.clamp(g, 0.15, 1.5)
    e.lag = wp.clamp(h / e.eff, -1.2, 1.2)
    return e


@wp.func
def estimate(e0: Est, G: wp.array2d(dtype=float), i: int, app: wp.vec4, xs: wp.vec4, mdl: Rigid, pm: wp.vec3,
             vm: wp.vec3, qm: wp.quat, wm: wp.vec3, am: wp.vec3, ff_a: wp.vec3, ff_w: wp.vec3, cfg: Cfg) -> Est:
    e = e0
    dt = cfg.dt
    # 电机模型（标称推力系数）→ 上一拍的平均推力 / 力矩
    e = identify_actuator(e, app, wm, cfg)
    b = 1.0 - wp.exp(0.0 - dt / mdl.tau)
    xn = e.xh + (sqrt4(app) - e.xh) * b
    if G[i, G_RPM] > 0.5:
        xn = xs
    xm = (e.xh + xn) * 0.5
    W = wrench_of(wp.cw_mul(xm, xm), cfg)
    e.xh = xn
    e.Tm = W[0]
    e.tm = wp.vec3(W[1], W[2], W[3])
    m = mdl.m
    I = mdl.I
    Fw = wp.quat_rotate(qm, wp.vec3(0.0, 0.0, W[0]))
    ua = Fw / m - wp.vec3(0.0, 0.0, 9.81) - e.arp
    tb = wp.vec3(W[1], W[2], W[3])
    uw = mdl.Ii * (tb - wp.cross(e.wm, I * e.wm))
    # ---- 扩张状态观测器（离散极点配置，两个极点都在 exp(−ω_o·dt)）----
    bz = wp.exp(0.0 - G[i, G_WO_V] * dt)
    bh = bz
    if G[i, G_WO_GP] > 0.0:
        bh = wp.exp(0.0 - (G[i, G_WO_V] + (G[i, G_WO_GP] - G[i, G_WO_V]) * e.gpt) * dt)
    if G[i, G_WO_Z] > 0.0:
        bz = wp.exp(0.0 - G[i, G_WO_Z] * dt)
    bv = wp.vec3(1.0 - bh, 1.0 - bh, 1.0 - bz)
    zv = e.ev + (ua + e.ed - ff_a) * dt
    rv = vm - zv
    e.ev = zv + wp.vec3(rv[0] * (1.0 - bh * bh), rv[1] * (1.0 - bh * bh), rv[2] * (1.0 - bz * bz))
    e.ed = e.ed + wp.cw_mul(rv, wp.cw_mul(bv, bv)) / dt
    bw = wp.exp(0.0 - G[i, G_WO_W] * dt)
    zw = e.ew + (uw + e.edw - ff_w) * dt
    rw = wm - zw
    e.ew = zw + rw * (1.0 - bw * bw)
    e.edw = e.edw + rw * ((1.0 - bw) * (1.0 - bw) / dt)
    # ---- L1：分段常数自适应律 + 一阶低通 ----
    av = G[i, G_L1_AV]
    pv = wp.exp(0.0 - av * dt)
    ze = e.lv - vm
    sv = ze * (0.0 - pv * av / (1.0 - pv))
    e.lsv = e.lsv + (sv - e.lsv) * (1.0 - wp.exp(-6.2831853 * G[i, G_L1_FV] * dt))
    aw = G[i, G_L1_AW]
    pw = wp.exp(0.0 - aw * dt)
    zr = e.lw - wm
    sw = zr * (0.0 - pw * aw / (1.0 - pw))
    e.lsw = e.lsw + (sw - e.lsw) * (1.0 - wp.exp(-6.2831853 * G[i, G_L1_FW] * dt))
    e.lv = e.lv + (ua + sv - ze * av) * dt
    e.lw = e.lw + (uw + sw - zr * aw) * dt
    # ---- INDI：角加速度与力矩、加速度与推力用同一滤波器，保持同步 ----
    wr = 6.2831853 * G[i, G_FC_ROT]
    e.gyd = lpf_d(e.gy, e.gyd, wm, wr, dt)
    e.gy = e.gy + e.gyd * dt
    e.tyd = lpf_d(e.ty, e.tyd, tb, wr, dt)
    e.ty = e.ty + e.tyd * dt
    wl = 6.2831853 * G[i, G_FC_LIN]
    acc = wp.quat_rotate(qm, am) - wp.vec3(0.0, 0.0, 9.81)
    ad = lpf_d(e.ay, e.ayd, acc, wl, dt)
    fd = lpf_d(e.fy, e.fyd, Fw, wl, dt)
    if G[i, G_FC_Z] > 0.0:
        wz = 6.2831853 * G[i, G_FC_Z]
        ad = wp.vec3(ad[0], ad[1], lpf_d(e.ay, e.ayd, acc, wz, dt)[2])
        fd = wp.vec3(fd[0], fd[1], lpf_d(e.fy, e.fyd, Fw, wz, dt)[2])
    e.ayd = ad
    e.ay = e.ay + e.ayd * dt
    e.fyd = fd
    e.fy = e.fy + e.fyd * dt
    # ---- PID 积分（按输出限幅抗饱和）----
    kip = wp.max(G[i, G_KI_P], 0.05)
    kir = wp.max(G[i, G_KI_R], 0.05)
    e.ip = clamp3(e.ip - pm * dt, 4.0 / kip, 10.0 / kip)
    e.ir = clamp3(e.ir + e.er * dt, 40.0 / kir, 10.0 / kir)
    e.pm = pm
    e.vm = vm
    e.qm = qm
    e.wm = wm
    e.am = am
    return e


# =================================================================================
# 经典对照：由悬停平衡辨识载荷质量（卡尔曼更新），到点把对应的前馈撤掉
# =================================================================================
@wp.func
def id_update(e0: Est, pr: EnvParam, k: float, cfg: Cfg) -> Est:
    """收到释放指令时，用当时的平均推力和力矩更新四个载荷质量的估计。未知 4 个、方程 3 个，缺的由先验补。"""
    e = e0
    a = wp.vec4(wp.select(k <= pr.warn[0], 0.0, 1.0), wp.select(k <= pr.warn[1], 0.0, 1.0),
                wp.select(k <= pr.warn[2], 0.0, 1.0), wp.select(k <= pr.warn[3], 0.0, 1.0))
    H0 = a
    H1 = wp.cw_mul(a, wp.vec4(cfg.r0[1], cfg.r1[1], cfg.r2[1], cfg.r3[1]))
    H2 = wp.cw_mul(a, wp.vec4(cfg.r0[0], cfg.r1[0], cfg.r2[0], cfg.r3[0])) * -1.0
    y = wp.vec3(e.Tl / 9.81 - cfg.m0, e.tl[0] / 9.81, e.tl[1] / 9.81)
    for r in range(3):
        h = H0
        R = float(0.01)
        if r == 1:
            h = H1
            R = 2.5e-5
        if r == 2:
            h = H2
            R = 2.5e-5
        Sh = e.Sg * h
        q = wp.dot(h, Sh) + R
        K = Sh / q
        e.th = e.th + K * (y[r] - wp.dot(h, e.th))
        e.Sg = e.Sg - wp.outer(K, Sh)
    for j in range(4):                                  # 已经放掉的不再改，免得前馈出现无谓的跳变
        if a[j] < 0.5:
            e.th = set4(e.th, j, e0.th[j])
    return e


@wp.func
def detect_release(e0: Est, pr: EnvParam, k: float, thr: float, fix: float, wprev: wp.vec3, mdl: Rigid, gw: wp.vec3,
                   cfg: Cfg) -> Est:
    """收到指令后，比较“还挂着”和“已释放”两个假设对加速度计 / 陀螺的解释力，累计对数似然比超限即判定释放。
    fix=0 时残差里漏扣了已经施加的补偿 gw，第 2 个以后的释放会认得偏晚；为了能复现旧成绩保留这个开关，新调参请用 fix=1。"""
    e = e0
    m = 1.0 / wp.max(e.cT, 0.1)
    d_az = e.am[2] - e.cT * e.Tm
    al = (e.wm - wprev) / cfg.dt
    I = mdl.I
    Ii = mdl.Ii
    d_al = al - (Ii * (e.tm - wp.cross(wprev, I * wprev)) + wp.select(fix > 0.5, e.edw, e.db))
    pend = 0
    for j in range(4):
        if k >= pr.warn[j] and e.trg[j] == 0.0:
            pend = 1
            mj = wp.max(e.th[j], 0.03)
            r = mount(cfg, j)
            s0 = e.cT * e.Tm * mj / wp.max(m - mj, 0.5)
            sv = Ii * wp.vec3(0.0 - mj * 9.81 * r[1], mj * 9.81 * r[0], 0.0) * -1.0
            sa = 0.25
            sw = 1.5 * cfg.s_gyro * 1.4142 / cfg.dt + 0.5
            l = (d_az * s0 - 0.5 * s0 * s0) / (sa * sa)
            l = l + (d_al[0] * sv[0] + d_al[1] * sv[1] - 0.5 * (sv[0] * sv[0] + sv[1] * sv[1])) / (sw * sw)
            c = wp.max(0.0, e.cus[j] + wp.clamp(l, -20.0, 20.0))
            e.cus = set4(e.cus, j, c)
            if c > thr:
                e.trg = set4(e.trg, j, k)
    if pend == 0:
        e.db = e.db + (e.edw - gw - e.db) * wp.min(1.0, cfg.dt / 0.1)
        e.cT = e.cT + (e.am[2] / wp.max(e.Tm, 1.0) - e.cT) * wp.min(1.0, cfg.dt / 0.1)
    return e


# =================================================================================
# 载荷账本：起飞后自己称重、不靠指令认出哪几个掉了、按平行轴公式直接换惯量
# =================================================================================
@wp.func
def rigid_sum(m: wp.vec4, x: wp.vec4, y: wp.vec4, cfg: Cfg) -> Rigid:
    """母机 + 四个挂点上的质量 m（等效力臂 x、y）合成一个刚体：总质量、重心、对重心的惯量（平行轴公式）。"""
    o = Rigid()
    M = float(cfg.m0)
    c = wp.vec3(0.0, 0.0, 0.0)
    J = cfg.I0
    for j in range(4):
        r = wp.vec3(x[j], y[j], mount(cfg, j)[2])
        if cfg.rope == 1:                                   # 软链只传竖直方向的拉力，母机转动时子机不会跟着水平甩
            r = wp.vec3(x[j], y[j], 0.0)
        M = M + m[j]
        c = c + r * m[j]
        J = J + wp.vec3(r[1] * r[1] + r[2] * r[2], r[0] * r[0] + r[2] * r[2], r[0] * r[0] + r[1] * r[1]) * m[j]
    c = c / M
    o.m = M
    o.rc = c
    o.I = wp.diag(J - wp.vec3(c[1] * c[1] + c[2] * c[2], c[0] * c[0] + c[2] * c[2], c[0] * c[0] + c[1] * c[1]) * M)
    return o


@wp.func
def ledger_body(e: Est, keep: int, cfg: Cfg) -> Rigid:
    """账本里只留下 keep（位掩码）这几个载荷时的整机。"""
    m = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for j in range(4):
        if ((keep >> j) & 1) == 1:
            m = set4(m, j, wp.max(e.th[j], 0.0))
    return rigid_sum(m, e.lx, e.ly, cfg)


@wp.func
def body_acc(b: Rigid, T: float, t: wp.vec3) -> wp.vec3:
    """给定推力、力矩，这个刚体的（竖直比力，滚转、俯仰角加速度）。"""
    ax = (t[0] - b.rc[1] * T) / b.I[0, 0]
    ay = (t[1] + b.rc[0] * T) / b.I[1, 1]
    return wp.vec3(T / b.m - (ax * b.rc[1] - ay * b.rc[0]), ax, ay)


@wp.func
def detect_drop(e0: Est, pr: EnvParam, k: float, wprev: wp.vec3, cfg: Cfg) -> Est:
    """不靠指令认出哪几个挂点掉了。账本给出“还挂着哪些”时该有的加速度，实测和它的差就是突变；
    再和 15 种“哪几个掉了”的预计突变逐一比对。脱钩要几十毫秒，所以先不限定幅度 λ（认方向），越往后要求越接近 1（认大小）；
    称重有误差，实际掉的可能比账上重，所以 λ 可以超过 1，但要按账本自己的不确定度扣分，否则会拉一个轻载荷来凑数。
    认定后 0.15 s 内证据变了可以改判。"""
    e = e0
    thu = DROP_THR
    A = int(0)                                              # 事件开始前还挂着的
    W = int(0)                                              # 已经收到投放指令的
    for j in range(4):
        if e.on[j] > 0.5 and e.th[j] > 0.03 and (e.trg[j] == 0.0 or ((e.cur >> j) & 1) == 1):
            A = A | (1 << j)
        if k >= pr.warn[j]:
            W = W | (1 << j)
    p0 = body_acc(ledger_body(e, A, cfg), e.Tm, e.tm)
    al = (e.wm - wprev) / cfg.dt
    r = wp.vec3(e.am[2], al[0], al[1]) - p0 - e.bb
    e.zr = e.zr + (r - e.zr) * 0.3
    qa = 1.0 / (0.12 * 0.12)
    qw = 1.0 / (e.zs + 0.6)
    lmin = wp.select(e.cur > 0, 0.0, wp.clamp((k - e.kev) / 30.0, 0.0, 1.0) * 0.85)
    best = float(0.0)
    bi = int(0)
    sc0 = float(0.0)                                        # 当前认定的组合的得分
    for c in range(1, 16):
        if (c & A) == c:
            v = body_acc(ledger_body(e, A - c, cfg), e.Tm, e.tm) - p0
            aa = v[0] * v[0] * qa + (v[1] * v[1] + v[2] * v[2]) * qw + 1.0e-6
            bb = e.zr[0] * v[0] * qa + (e.zr[1] * v[1] + e.zr[2] * v[2]) * qw
            lam = wp.clamp(bb / aa, lmin, 1.0)
            cnt = float((c & 1) + ((c >> 1) & 1) + ((c >> 2) & 1) + ((c >> 3) & 1))
            over = float(0.0)
            if bb > aa:                                     # 突变比账上的重量还大
                mc = float(0.0)
                vc = float(1.0e-6)
                for j in range(4):
                    if ((c >> j) & 1) == 1:
                        mc = mc + e.th[j]
                        vc = vc + e.LP[3 + 3 * j, 3 + 3 * j]
                iv = mc * mc / vc                           # 1 / λ 的先验方差
                lam = (bb + iv) / (aa + iv)
                over = 0.5 * iv * (lam - 1.0) * (lam - 1.0)
            sc = bb * lam - 0.5 * aa * lam * lam - over - 3.0 * (cnt - 1.0)
            if (c & W) == c:                                # 收到过指令的挂点：本来就该掉，少要一些证据
                sc = sc + 0.6 * thu * wp.min(sc, 1.0)
            if c == e.cur:
                sc0 = sc
            if sc > best:
                best = sc
                bi = c
    pick = int(0)
    if e.cur == 0:
        if best > thu * (1.0 + 6.0 * wp.exp((e.kl - k) * cfg.dt / 0.1)) and bi == e.bm and k > float(cfg.skip):
            pick = bi
            e.kev = k
    elif bi != e.cur and bi == e.bm and best > sc0 + 6.0:
        pick = bi
    if pick > 0:
        for j in range(4):
            if ((pick >> j) & 1) == 1:
                if e.trg[j] == 0.0:
                    e.trg = set4(e.trg, j, k)
            elif ((e.cur >> j) & 1) == 1:
                e.trg = set4(e.trg, j, 0.0)
        e.cur = pick
    if e.cur == 0:
        zz = 0.5 * (e.zr[1] * e.zr[1] + e.zr[2] * e.zr[2])
        if k > 100.0:
            e.zs = e.zs + (wp.min(zz, 6.0 * e.zs + 1.0) - e.zs) * wp.min(1.0, cfg.dt / 1.0)
        tb = float(0.1)
        if best > 0.3 * thu and k > float(cfg.skip):        # 有可疑突变时只慢慢更新平稳偏差，免得把证据吃掉
            tb = 0.6
        e.bb = e.bb + r * wp.min(1.0, cfg.dt / tb)
    elif k - e.kev >= 30.0:                                 # 处理完：账本里正式去掉
        e.cur = 0
        e.kl = k
        e.zr = wp.vec3(0.0, 0.0, 0.0)
        bi = 0
    e.bm = bi
    return e


@wp.func
def ledger_split(x: vec15, on: wp.vec4, cfg: Cfg) -> Rigid:
    """账本卡尔曼状态 → 整机（质量×力臂 换回 力臂，限制在挂点附近 5 cm）。"""
    m = wp.vec4(0.0, 0.0, 0.0, 0.0)
    lx = wp.vec4(0.0, 0.0, 0.0, 0.0)
    ly = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for j in range(4):
        q = wp.max(x[3 + 3 * j], 0.0) * on[j]
        r = mount(cfg, j)
        rx = float(r[0])
        ry = float(r[1])
        if q > 0.02:
            rx = wp.clamp(0.0 - x[5 + 3 * j] / q, r[0] - 0.05, r[0] + 0.05)
            ry = wp.clamp(x[4 + 3 * j] / q, r[1] - 0.05, r[1] + 0.05)
        m = set4(m, j, q)
        lx = set4(lx, j, rx)
        ly = set4(ly, j, ry)
    return rigid_sum(m, lx, ly, cfg)


@wp.func
def log_ratio(b: Rigid) -> float:
    return wp.log(wp.max(b.I[1, 1], 1.0e-4) / wp.max(b.I[0, 0], 1.0e-4))


@wp.func
def ledger_step(e0: Est, pr: EnvParam, k: float, hgt: float, wprev: wp.vec3, cfg: Cfg) -> Est:
    """离地后自己称重。推力 ÷ 加速度计 = 总质量；（力矩 − 惯量×角加速度）÷ 加速度计 = 偏心。爬升、晃动时都成立，不用等悬停。
    15 维卡尔曼把它们分到“母机偏差 + 每个挂点的质量和力臂”；四个一起挂时方程差一条，由滚转 / 俯仰惯量之比补上。"""
    e = e0
    dt = cfg.dt
    b = dt / 0.15
    al = (e.wm - wprev) / dt
    e.f1 = e.f1 + (wp.vec4(e.Tm, e.tm[0], e.tm[1], e.am[2]) - e.f1) * b
    e.f2 = e.f2 + (wp.vec2(al[0], al[1]) - e.f2) * b
    if e.kup < 0.0 and (hgt > 0.05 or (pr.tkh <= 0.0 and k > 60.0)):
        e.kup = k
    ok = int(1)
    A = int(0)
    act = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for j in range(4):
        if pr.att[j] <= 0.0 or k >= pr.att[j]:
            e.on = set4(e.on, j, 1.0)
            if k < pr.att[j] + pr.tatt + 60.0 and pr.att[j] > 0.0:
                ok = 0
                e.kn = 0.0                                    # 刚挂上新的：重新称，称出来之前不判掉落
        else:
            e.on = set4(e.on, j, 0.0)
        if e.on[j] > 0.5 and e.trg[j] == 0.0:
            act = set4(act, j, 1.0)
            A = A | (1 << j)
        if k >= pr.warn[j] and e.trg[j] == 0.0:
            ok = 0
    if e.kup < 0.0 or k < e.kup + 40.0 or e.cur > 0 or (e.kn > 3.5 and k < e.kl + 40.0):
        ok = 0
    if e.kn < 3.5:
        e.kl = k + 400.0                                     # 还没称出来，先不判“掉没掉”
    if ok == 0 or wp.mod(k, 10.0) > 0.5:
        return e
    x = e.Lx
    C = e.LP
    for i in range(3):
        C[i, i] = C[i, i] + wp.select(i == 0, 1.0e-7, 1.6e-5)
    bd = ledger_split(x, act, cfg)
    g = wp.max(e.f1[3], 3.0)
    y = wp.vec3(e.f1[0] / g - cfg.m0, (e.f1[1] - bd.I[0, 0] * e.f2[0]) / g, (e.f1[2] - bd.I[1, 1] * e.f2[1]) / g)
    for r in range(3):
        H = vec15()
        H[r] = 1.0
        for j in range(4):
            H[3 + 3 * j + r] = act[j]
        CH = C * H
        S = wp.dot(H, CH) + wp.select(r == 0, 5.0e-5, 5.0e-3)
        v = y[r] - wp.dot(H, x)
        x = x + CH * (v / S)
        C = C - wp.outer(CH, CH) * (1.0 / S)
    if wp.mod(k, 100.0) < 0.5 and k > e.kup + 200.0 and (e.kn < 3.5 or k > e.kl + 300.0) and e.gz[0] > 0.15 and e.gz[1] > 0.15:
        q0 = log_ratio(ledger_split(x, act, cfg))
        H = vec15()
        for i in range(12):
            h = wp.select(i % 3 == 0, 0.004, 0.02)
            xx = x
            xx[3 + i] = x[3 + i] + h
            H[3 + i] = (log_ratio(ledger_split(xx, act, cfg)) - q0) / h
        R = 0.3                                              # 实测误差约 0.19（换算后），且主要是固定偏差：约 8 次更新合起来只算一次独立量测
        CH = C * H
        S = wp.dot(H, CH) + R
        x = x + CH * ((wp.log(e.gz[0] / e.gz[1]) / 0.69 - q0) / S)
        C = C - wp.outer(CH, CH) * (1.0 / S)
    e.Lx = x
    e.LP = C
    e.kn = e.kn + 1.0
    if e.kn > 3.5:
        p0 = body_acc(ledger_body(e, A, cfg), e.Tm, e.tm)
        for j in range(4):
            if act[j] > 0.5:
                m = wp.max(x[3 + 3 * j], 0.0)
                q = mount(cfg, j)
                e.th = set4(e.th, j, m)
                if m > 0.05:
                    e.lx = set4(e.lx, j, wp.clamp(0.0 - x[5 + 3 * j] / m, q[0] - 0.05, q[0] + 0.05))
                    e.ly = set4(e.ly, j, wp.clamp(x[4 + 3 * j] / m, q[1] - 0.05, q[1] + 0.05))
        e.bb = e.bb + p0 - body_acc(ledger_body(e, A, cfg), e.Tm, e.tm)      # 账本改了数，平稳偏差同步折算，不会被当成“掉了东西”
        if e.kn < 4.5:
            e.kl = k + 40.0
    return e


@wp.func
def release_cdf(k: float, warn: float, td: float, jit: float) -> float:
    """只凭释放指令和机构延迟规格，到第 k 步已经释放的概率（均匀抖动）。"""
    j = wp.max(jit, 0.5)
    return wp.select(k < warn, wp.clamp((k - warn - td + j) / (2.0 * j), 0.0, 1.0), 0.0)


@wp.func
def timed_ff(pr: EnvParam, e: Est, src: int, k: float, lead: float, ramp: float, cfg: Cfg) -> wp.vec4:
    """到 k 时刻为止应撤掉的 (推力, τx, τy)。FUSE 时 ramp 的含义是时间先验信任度。"""
    dT = float(0.0)
    dx = float(0.0)
    dy = float(0.0)
    kc = 0.25 * (pr.kT[0] + pr.kT[1] + pr.kT[2] + pr.kT[3])
    for j in range(4):
        ks = pr.warn[j] + cfg.td_nom
        m = wp.max(e.th[j], 0.0)
        if src == C_FF_ORACLE:
            ks = pr.rel[j]
            m = pr.mp[j] / kc
        w = wp.clamp((k + lead - ks) / wp.max(ramp, 1.0) + 0.5, 0.0, 1.0)
        if src == C_FF_FUSE:
            w = wp.select(e.trg[j] > 0.0, release_cdf(k + lead, pr.warn[j], cfg.td_nom, pr.jit) * ramp, 1.0)
        if src == C_FF_DET:
            w = wp.select(e.trg[j] > 0.0, 0.0, wp.clamp((k - e.trg[j]) / wp.max(ramp, 1.0), 0.0, 1.0))
        r = wp.vec3(e.lx[j], e.ly[j], 0.0)
        dT = dT - m * 9.81 * w
        dx = dx - m * 9.81 * r[1] * w
        dy = dy + m * 9.81 * r[0] * w
    return wp.vec4(dT, dx, dy, 0.0)


@wp.func
def ledger_inertia(e0: Est, pr: EnvParam, G: wp.array2d(dtype=float), i: int, src: int, k: float, cfg: Cfg) -> Est:
    """惯量前馈：母机惯量、挂点位置已知，只要知道每个挂点挂着多重，整机惯量直接算出来，不用等辨识收敛。
    惯量一换，扰动角加速度的估计也按同样比例折算，补偿力矩不跳变。"""
    e = e0
    m = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for j in range(4):
        w = release_cdf(k, pr.warn[j], cfg.td_nom, pr.jit) * wp.select(src == C_FF_FUSE, 0.0, G[i, G_FF_PRIOR])
        if e.trg[j] > 0.0:
            w = 1.0
        m = set4(m, j, wp.max(e.th[j], 0.0) * e.on[j] * (1.0 - w))
    J = rigid_sum(m, e.lx, e.ly, cfg).I
    a = G[i, G_AD_L]
    if e.lJ[0] > 0.0:
        s = wp.vec3(wp.pow(e.lJ[0] / J[0, 0], a), wp.pow(e.lJ[1] / J[1, 1], a), 1.0)
        e.edw = wp.cw_mul(e.edw, s)
        e.db = wp.cw_mul(e.db, s)
    e.lJ = wp.vec3(J[0, 0], J[1, 1], J[2, 2])
    return e


# =================================================================================
# 一个控制步 = 控制 → 物理 → 感知。三个阶段分开，物理阶段可以换成 PhysX（见 isaac.py）
# =================================================================================
@wp.struct
class Step:
    s: EnvState
    e: Est
    m: Metric
    rb: Rigid          # 真实整机
    kT: wp.vec4        # 含下洗遮挡的实际推力系数
    app: wp.vec4       # 本拍生效的电机指令（控制器所知，含一拍延迟）
    act: wp.vec4       # 本拍真正生效的电机指令（可含未建模延迟）
    dcm: float         # 本拍指令变化量
    ga: wp.vec3        # 告诉 ESO 的前馈
    gw: wp.vec3
    fimu: wp.vec3      # 本拍平均比力（O 点，机体系）
    acc: wp.vec3       # 本拍平均加速度（世界系）、角加速度（机体系）
    alp: wp.vec3
    da: wp.vec3        # 真实总扰动（相对标称模型）
    dw: wp.vec3
    tilt: float
    atilt: float


@wp.struct
class Act:
    e: Est
    cmd: wp.vec4       # 单电机推力指令
    ga: wp.vec3        # 告诉 ESO 的前馈（加速度、角加速度）
    gw: wp.vec3


@wp.func
def controller(e0: Est, pr: EnvParam, G: wp.array2d(dtype=float), i: int, ct: int, src: int, k: float, ffa: wp.vec3,
               ffw: wp.vec3, esa: wp.vec3, esw: wp.vec3, mdl: Rigid, cfg: Cfg) -> Act:
    """估计器状态 → 电机指令。ffa/ffw 是外部（学习模块）前馈，esa/esw 是告诉 ESO 的对应量。"""
    o = Act()
    e = e0
    ez = wp.vec3(0.0, 0.0, 1.0)
    fa = ffa
    fw = ffw
    o.ga = esa
    o.gw = esw
    wx = mdl.I * ffw
    Wd = wp.vec3(ffa[2] * mdl.m, wx[0], wx[1])          # 前馈对应的 (推力, τx, τy)
    if src != 0:                                        # 经典辨识 + 前馈
        for jj in range(4):
            if pr.warn[jj] == k and G[i, G_LED] < 0.5:
                e = id_update(e, pr, k, cfg)
        gg = G[i, G_FF_GAIN]
        rp = wp.select(src == C_FF_FUSE, G[i, G_FF_RAMP], G[i, G_FF_PRIOR])
        c1 = timed_ff(pr, e, src, k + float(cfg.delay), G[i, G_FF_LEAD], rp, cfg) * gg
        c2 = timed_ff(pr, e, src, k + 1.0, 0.0, rp, cfg) * gg
        fa = fa + ez * (c1[0] / mdl.m)
        fw = fw + mdl.Ii * wp.vec3(c1[1], c1[2], 0.0)
        o.ga = o.ga + ez * (c2[0] / mdl.m)
        o.gw = o.gw + mdl.Ii * wp.vec3(c2[1], c2[2], 0.0)
        Wd = Wd + wp.vec3(c1[0], c1[1], c1[2])
    u = control_law(ct, G, i, e, mdl, fa, fw, cfg)
    # 前馈是干净信号，单独做电机滞后超前驱动：等效滞后 τ/(1+κ)，不放大反馈噪声
    cx = (Wd - e.xff) * G[i, G_FF_OVER]
    e.xff = e.xff + (Wd + cx - e.xff) * (1.0 - wp.exp(0.0 - cfg.dt / mdl.tau))
    e.Tc = u.T + cx[0]
    e.tc = u.tau + wp.vec3(cx[1], cx[2], 0.0)
    e.er = u.er
    Td = allocate(e.Tc, e.tc, cfg)
    ld = G[i, G_LEAD]
    if ld > 0.0:                                        # 全部指令的部分超前补偿（转速域）
        xd = sqrt4(Td)
        bb = 1.0 / (1.0 - wp.exp(0.0 - cfg.dt / mdl.tau)) - 1.0
        xl = xd + (xd - e.xh) * (bb * ld)
        xm = wp.sqrt(cfg.tmax)
        xl = wp.vec4(wp.clamp(xl[0], 0.0, xm), wp.clamp(xl[1], 0.0, xm), wp.clamp(xl[2], 0.0, xm),
                     wp.clamp(xl[3], 0.0, xm))
        Td = wp.cw_mul(xl, xl)
    o.e = e
    o.cmd = Td
    return o


@wp.func
def phase_control(x0: Step, pr: EnvParam, G: wp.array2d(dtype=float), i: int, ct: int, src: int, ffa: wp.vec3,
                  ffw: wp.vec3, esa: wp.vec3, esw: wp.vec3, mdl: Rigid, cfg: Cfg) -> Step:
    """控制器 + 指令延迟 + 指令抖动统计。"""
    x = x0
    s = x.s
    m = x.m
    o = controller(x.e, pr, G, i, ct, src, float(s.k), ffa, ffw, esa, esw, mdl, cfg)
    x.ga = o.ga
    x.gw = o.gw
    x.app = o.cmd
    if cfg.delay > 0:
        x.app = s.cmd
    x.act = x.app
    if pr.xd > 0.5:
        x.act = s.cmd1
    if pr.xd > 1.5:
        x.act = s.cmd2
    s.cmd2 = s.cmd1
    s.cmd1 = x.app
    dc = o.cmd - s.cmd
    x.dcm = 0.25 * (wp.abs(dc[0]) + wp.abs(dc[1]) + wp.abs(dc[2]) + wp.abs(dc[3]))
    if s.k >= cfg.skip:
        m.du = m.du + x.dcm
    s.cmd = o.cmd
    x.s = s
    x.e = o.e
    x.m = m
    return x


@wp.func
def phase_payload(x0: Step, pr: EnvParam, cfg: Cfg) -> Step:
    """更新真实载荷状态：质量 / 质心 / 惯量、下洗遮挡、释放事件与分离冲量。"""
    x = x0
    s = x.s
    m = x.m
    k = float(s.k)
    fr = load_frac(pr, k)
    mu = wp.cw_mul(pr.mp, fr)
    if pr.lc[0] > 0.0:                                      # 软链挂的不算进母机刚体
        mu = wp.vec4(0.0, 0.0, 0.0, 0.0)
    rb = true_rigid(pr, mu, cfg)
    # 遮挡：挂点 0(+x) 挡电机 0/3，1(−y) 挡 0/1，2(−x) 挡 1/2，3(+y) 挡 2/3
    x.kT = wp.cw_mul(pr.kT, wp.vec4(1.0 - pr.blk * (fr[0] + fr[1]), 1.0 - pr.blk * (fr[1] + fr[2]),
                                    1.0 - pr.blk * (fr[2] + fr[3]), 1.0 - pr.blk * (fr[3] + fr[0])))
    for jj in range(4):
        if pr.rel[jj] == k:
            c = m.nrel
            m.pre_p = set4(m.pre_p, c, m.acc_p)
            m.pre_tilt = set4(m.pre_tilt, c, m.acc_t)
            m.nrel = c + 1
            m.age = 0
            if m.pend == 0:
                m.p0 = s.p - reference(pr, k, cfg).p
            m.pend = 0
            if pr.vsep > 0.0:
                J = wp.vec3(0.0, 0.0, pr.vsep * pr.mp[jj])
                dwj = rb.Ii * wp.cross(mount(cfg, jj) - rb.rc, J)
                s.w = s.w + dwj
                s.v = s.v + wp.quat_rotate(s.q, J / rb.m - wp.cross(dwj, rb.rc))
    x.rb = rb
    x.s = s
    x.m = m
    return x


@wp.func
def row(a: mat43, j: int) -> wp.vec3:
    return wp.vec3(a[j, 0], a[j, 1], a[j, 2])


@wp.func
def set_row(a0: mat43, j: int, v: wp.vec3) -> mat43:
    a = a0
    a[j, 0] = v[0]
    a[j, 1] = v[1]
    a[j, 2] = v[2]
    return a


@wp.func
def plant_rope(x0: Step, pr: EnvParam, cfg: Cfg) -> Step:
    """子机用软链挂在挂点下：每个子机是独立的质点，链子只拉不推，也不传力矩。
    每个子步先算不受链子约束的速度，再逐条求冲量（反复几遍），保证“挂点到子机的距离不超过链长”。
    松弛、绷紧瞬间的猛拽、摆动、四条链互相牵连都从这一条约束里出来，不用另写规则。
    拉力沿这一步中点的链子方向，约束的是这一步结束时的速度：两头对称，摆动的能量不增不减。
    若图省事都用起点方向，每步都会给摆动加一点能量，链子越短加得越多，3 cm 的链子会凭空晃到坠毁。"""
    x = x0
    s = x.s
    rb = x.rb                                               # 只有母机自己
    grav = wp.vec3(0.0, 0.0, 9.81)
    h = cfg.dt / float(cfg.nsub)
    bm = 1.0 - wp.exp(0.0 - h / pr.tau)
    xc = sqrt4(x.act)
    fs = wp.vec3(0.0, 0.0, 0.0)
    acs = wp.vec3(0.0, 0.0, 0.0)
    als = wp.vec3(0.0, 0.0, 0.0)
    on = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for j in range(4):
        if float(s.k) < pr.rel[j]:
            on = set4(on, j, 1.0)
    nit = int(12)                                           # 写成变量，编译器才不会把循环整个展开（展开后冷编译要多等两分钟）
    push = mat43()                                          # 桨下气流对子机的乱推：每 0.1 s 换一次
    if pr.buf > 0.0:
        rn = wp.rand_init(s.k / 20 + 104729, pr.sid)
        for j in range(4):
            push = set_row(push, j, wp.vec3(wp.randn(rn), wp.randn(rn), 0.0) * (pr.buf * 9.81))
    for n in range(cfg.nsub):
        xo = s.x
        s.x = s.x + (xc - s.x) * bm
        xa = (xo + s.x) * 0.5
        W = wrench_of(wp.cw_mul(x.kT, wp.cw_mul(xa, xa)), cfg)
        Fb = wp.vec3(0.0, 0.0, W[0]) + wp.quat_rotate_inv(s.q, pr.wind - s.v * pr.cd)
        tv = wp.cross(wp.quat_rotate_inv(s.q, s.v), wp.vec3(0.0, 0.0, 1.0)) * pr.km
        al = rb.Ii * (wp.vec3(W[1], W[2], W[3]) + tv - wp.cross(rb.rc, Fb) - wp.cross(s.w, rb.I * s.w))
        fb = Fb / rb.m - wp.cross(al, rb.rc) - wp.cross(s.w, wp.cross(s.w, rb.rc))
        a = wp.quat_rotate(s.q, fb) - grav
        if pr.tkh > 0.0 and s.p[2] <= 0.0 - pr.tkh and a[2] < 0.0:      # 母机还压在地上
            a = wp.vec3(0.0, 0.0, 0.0)
            al = wp.vec3(0.0, 0.0, 0.0)
            s.v = wp.vec3(0.0, 0.0, 0.0)
            s.w = wp.vec3(0.0, 0.0, 0.0)
        v1 = s.v + a * h
        w1 = s.w + al * h
        lv = s.lv
        dn = mat43()                                        # 出力方向：这一步中点的链子方向（挂点指向子机，世界系）
        de = mat43()                                        # 约束方向：这一步结束时的链子方向
        bd = wp.vec4(0.0, 0.0, 0.0, 0.0)                    # 允许的分离速度
        kk = wp.vec4(1.0, 1.0, 1.0, 1.0)
        lam = wp.vec4(0.0, 0.0, 0.0, 0.0)
        for j in range(4):
            if on[j] > 0.5:
                r = mount(cfg, j) + mount_err(pr, j)
                d = row(s.lp, j) - s.p - wp.quat_rotate(s.q, r)
                L = wp.length(d)
                ue = wp.normalize(d + (row(s.lv, j) - s.v - wp.quat_rotate(s.q, wp.cross(s.w, r))) * h)
                um = wp.normalize(d / L + ue)
                dn = set_row(dn, j, um)
                de = set_row(de, j, ue)
                kk = set4(kk, j, wp.dot(ue, um) * (1.0 / wp.max(pr.mp[j], 0.001) + 1.0 / rb.m)
                          + wp.dot(wp.cross(r - rb.rc, wp.quat_rotate_inv(s.q, ue)), rb.Ii * wp.cross(r - rb.rc, wp.quat_rotate_inv(s.q, um))))
                gap = (pr.lc[j] - L) / h
                bd = set4(bd, j, wp.select(gap < 0.0, gap, 0.2 * gap))
                vj = row(lv, j)
                vj = vj + (row(push, j) - vj * pr.cpl - grav) * h
                if s.lp[j, 2] <= pr.flz[j] and vj[2] < 0.0:              # 子机还躺在地上
                    vj = wp.vec3(0.0, 0.0, 0.0)
                lv = set_row(lv, j, vj)
        for it in range(nit):
            for j in range(4):
                if on[j] > 0.5:
                    r = mount(cfg, j) + mount_err(pr, j)
                    u = row(dn, j)
                    vm = v1 + wp.quat_rotate(s.q, wp.cross(w1, r))
                    q = wp.max(lam[j] + (wp.dot(row(de, j), row(lv, j) - vm) - bd[j]) / kk[j], 0.0)
                    g = u * (q - lam[j])                                 # 母机受到的冲量
                    lam = set4(lam, j, q)
                    dw = rb.Ii * wp.cross(r - rb.rc, wp.quat_rotate_inv(s.q, g))
                    w1 = w1 + dw
                    v1 = v1 + g / rb.m - wp.quat_rotate(s.q, wp.cross(dw, rb.rc))
                    lv = set_row(lv, j, row(lv, j) - g / wp.max(pr.mp[j], 0.001))
        ac = (v1 - s.v) / h
        s.p = s.p + (s.v + v1) * (0.5 * h)
        s.lp = s.lp + (s.lv + lv) * (0.5 * h)
        s.q = quat_step(s.q, (s.w + w1) * 0.5, h)
        fs = fs + wp.quat_rotate_inv(s.q, ac + grav)
        acs = acs + ac
        als = als + (w1 - s.w) / h
        s.v = v1
        s.w = w1
        s.lv = lv
    c = 1.0 / float(cfg.nsub)
    x.fimu = fs * c
    x.acc = acs * c
    x.alp = als * c
    x.s = s
    return x


@wp.func
def phase_plant(x0: Step, pr: EnvParam, cfg: Cfg) -> Step:
    """电机一阶滞后 + 精确刚体动力学（见文件头公式），nsub 个子步。"""
    if pr.lc[0] > 0.0:
        return plant_rope(x0, pr, cfg)
    x = x0
    s = x.s
    rb = x.rb
    grav = wp.vec3(0.0, 0.0, 9.81)
    h = cfg.dt / float(cfg.nsub)
    bm = 1.0 - wp.exp(0.0 - h / pr.tau)
    xc = sqrt4(x.act)
    fs = wp.vec3(0.0, 0.0, 0.0)
    acs = wp.vec3(0.0, 0.0, 0.0)
    als = wp.vec3(0.0, 0.0, 0.0)
    for n in range(cfg.nsub):
        xo = s.x
        s.x = s.x + (xc - s.x) * bm
        xa = (xo + s.x) * 0.5
        W = wrench_of(wp.cw_mul(x.kT, wp.cw_mul(xa, xa)), cfg)
        Fb = wp.vec3(0.0, 0.0, W[0]) + wp.quat_rotate_inv(s.q, pr.wind - s.v * pr.cd)
        tv = wp.cross(wp.quat_rotate_inv(s.q, s.v), wp.vec3(0.0, 0.0, 1.0)) * pr.km
        al = rb.Ii * (wp.vec3(W[1], W[2], W[3]) + tv - wp.cross(rb.rc, Fb) - wp.cross(s.w, rb.I * s.w))
        fb = Fb / rb.m - wp.cross(al, rb.rc) - wp.cross(s.w, wp.cross(s.w, rb.rc))
        a = wp.quat_rotate(s.q, fb) - grav
        if pr.tkh > 0.0 and s.p[2] <= 0.0 - pr.tkh and a[2] < 0.0:      # 还压在地上
            a = wp.vec3(0.0, 0.0, 0.0)
            al = wp.vec3(0.0, 0.0, 0.0)
            fb = grav
            s.v = wp.vec3(0.0, 0.0, 0.0)
            s.w = wp.vec3(0.0, 0.0, 0.0)
        w1 = s.w + al * h
        s.p = s.p + (s.v + a * (0.5 * h)) * h
        s.v = s.v + a * h
        s.q = quat_step(s.q, (s.w + w1) * 0.5, h)
        s.w = w1
        fs = fs + fb
        acs = acs + a
        als = als + al
    q = 1.0 / float(cfg.nsub)
    x.fimu = fs * q
    x.acc = acs * q
    x.alp = als * q
    x.s = s
    return x


@wp.func
def phase_sense(x0: Step, pr: EnvParam, G: wp.array2d(dtype=float), i: int, src: int, mdl: Rigid, seed: int,
                cfg: Cfg) -> Step:
    """k+1 时刻：传感器采样 → 估计器更新 → 指标（指标全部用真实状态）。"""
    x = x0
    s = x.s
    m = x.m
    dt = cfg.dt
    ez = wp.vec3(0.0, 0.0, 1.0)
    s.k = s.k + 1
    # ---- 传感器 ----
    rs = wp.rand_init(seed + s.k, pr.sid)
    ng = clip5(wp.vec3(wp.randn(rs), wp.randn(rs), wp.randn(rs)))
    na = clip5(wp.vec3(wp.randn(rs), wp.randn(rs), wp.randn(rs)))
    n1 = clip5(wp.vec3(wp.randn(rs), wp.randn(rs), wp.randn(rs)))
    n2 = clip5(wp.vec3(wp.randn(rs), wp.randn(rs), wp.randn(rs)))
    nq = clip5(wp.vec3(wp.randn(rs), wp.randn(rs), wp.randn(rs)))
    rho = wp.exp(0.0 - dt / cfg.tc_pv)
    sr = wp.sqrt(1.0 - rho * rho)
    s.ep = s.ep * rho + n1 * (cfg.s_p * sr)
    s.ev = s.ev * rho + n2 * (cfg.s_v * sr)
    dq = pr.qbias + nq * cfg.s_q
    qm = wp.normalize(s.q * wp.quat(0.5 * dq[0], 0.5 * dq[1], 0.5 * dq[2], 1.0))
    wm = s.w + pr.gbias + ng * cfg.s_gyro
    am = x.fimu + pr.abias + na * cfg.s_acc
    # ---- 估计器 ----
    wprev = x.e.wm
    xs = s.x
    if G[i, G_RPM] > 0.5:                                       # 转速回传，相对误差 0.5 %
        xs = wp.cw_mul(s.x, wp.vec4(1.0 + 0.005 * wp.randn(rs), 1.0 + 0.005 * wp.randn(rs),
                                    1.0 + 0.005 * wp.randn(rs), 1.0 + 0.005 * wp.randn(rs)))
    rf = reference(pr, float(s.k), cfg)                         # 位置 / 速度都换成相对航线的误差
    rf0 = reference(pr, float(s.k - 1), cfg)
    pt = s.p - rf.p
    x.e.arp = (rf.v - rf0.v) / dt
    e = estimate(x.e, G, i, x.app, xs, mdl, pt + s.ep, s.v - rf.v + s.ev, qm, wm, am, x.ga, x.gw, cfg)
    e.ar = rf.a
    e.wr = rf.w
    e.alr = (reference(pr, float(s.k + 1), cfg).w - rf.w) / dt
    if src != 0:
        if G[i, G_LED] > 0.5:
            e = detect_drop(e, pr, float(s.k), wprev, cfg)
            e = ledger_step(e, pr, float(s.k), pt[2] + s.ep[2] + rf.p[2] + pr.tkh, wprev, cfg)
        else:
            e = detect_release(e, pr, float(s.k), G[i, G_FF_THR], G[i, G_DET_FIX], wprev, mdl, x.gw, cfg)
    fl = wp.min(1.0, dt / 0.3)
    e.Tl = e.Tl + (e.Tm - e.Tl) * fl
    e.tl = e.tl + (e.tm - e.tl) * fl
    # 真实总扰动 = 真实平均加速度 − 标称模型预测（学习模块的标签；真机上可由 IMU 日志算出）
    x.da = x.acc - (wp.quat_rotate(qm, ez * e.Tm) / mdl.m - wp.vec3(0.0, 0.0, 9.81))
    x.dw = x.alp - mdl.Ii * (e.tm - wp.cross(wprev, mdl.I * wprev))
    if cfg.imu_label == 1:
        x.da = x.da - x.acc + wp.quat_rotate(qm, am) - wp.vec3(0.0, 0.0, 9.81)
        x.dw = x.dw - x.alp + (wm - wprev) / dt
    # ---- 指标 ----
    zb = wp.quat_rotate(s.q, ez)
    x.atilt = wp.acos(wp.clamp(zb[2], -1.0, 1.0)) * 57.29578
    ztrim = wp.normalize(ez * (x.rb.m * 9.81) + rf.a * x.rb.m + rf.v * pr.cd - pr.wind)    # 完美跟踪所需的推力方向，倾角误差相对它计算
    tilt = wp.acos(wp.clamp(wp.dot(zb, ztrim), -1.0, 1.0)) * 57.29578
    x.tilt = tilt
    perr = wp.length(pt)
    if s.k > cfg.skip:
        m.n = m.n + 1
        m.sse_p = m.sse_p + perr * perr
        m.sse_t = m.sse_t + tilt * tilt
    fl = wp.min(1.0, dt / 0.25)
    m.acc_p = m.acc_p + (perr - m.acc_p) * fl
    m.acc_t = m.acc_t + (tilt - m.acc_t) * fl
    # 从释放指令发出起就计入本次释放的峰值：提前动作造成的倾斜和位移同样算账
    for jj in range(4):
        if float(s.k) >= pr.warn[jj] and float(s.k) <= pr.rel[jj] and pr.mrel < 0.5:
            if m.pend == 0:
                m.pend = 1
                m.p0 = pt
            c0 = m.nrel
            m.peak_tilt = set4(m.peak_tilt, c0, wp.max(m.peak_tilt[c0], tilt))
            m.peak_dp = set4(m.peak_dp, c0, wp.max(m.peak_dp[c0], wp.length(pt - m.p0)))
            m.peak_p = set4(m.peak_p, c0, wp.max(m.peak_p[c0], perr))
    if m.nrel > 0:
        m.age = m.age + 1
        if m.age <= cfg.window:
            c = m.nrel - 1
            dp = wp.length(pt - m.p0)
            m.peak_tilt = set4(m.peak_tilt, c, wp.max(m.peak_tilt[c], tilt))
            m.peak_dp = set4(m.peak_dp, c, wp.max(m.peak_dp[c], dp))
            m.peak_p = set4(m.peak_p, c, wp.max(m.peak_p[c], perr))
            m.ise_tilt = set4(m.ise_tilt, c, m.ise_tilt[c] + tilt * tilt * dt)
            m.ise_p = set4(m.ise_p, c, m.ise_p[c] + perr * perr * dt)
            if tilt > cfg.band_tilt or perr > cfg.band_p:
                m.settle_abs = set4(m.settle_abs, c, float(m.age))
            if tilt > cfg.band_tilt or dp > cfg.band_p:
                m.settle_rel = set4(m.settle_rel, c, float(m.age))
    if x.atilt > cfg.crash_tilt or perr > cfg.crash_p or not (perr >= 0.0):
        s.alive = 0
        m.crash_k = s.k
    x.s = s
    x.e = e
    x.m = m
    return x


@wp.func
def write_log(log: wp.array3d(dtype=float), i: int, kk: int, x: Step):
    s = x.s
    e = x.e
    zb = wp.quat_rotate(s.q, wp.vec3(0.0, 0.0, 1.0))
    for c in range(3):
        log[i, kk, c] = s.p[c]
        log[i, kk, 6 + c] = s.w[c]
        log[i, kk, 10 + c] = e.tc[c]
        log[i, kk, 28 + c] = s.v[c]
        log[i, kk, 31 + c] = x.da[c]
        log[i, kk, 34 + c] = x.dw[c]
        log[i, kk, 37 + c] = e.ed[c] - x.ga[c]            # 控制器当前的总扰动估计
        log[i, kk, 40 + c] = e.edw[c] - x.gw[c]
    log[i, kk, 3] = zb[0]
    log[i, kk, 4] = zb[1]
    log[i, kk, 5] = x.tilt
    log[i, kk, 9] = e.Tc
    log[i, kk, 13] = e.ed[2]
    log[i, kk, 14] = e.edw[0]
    log[i, kk, 15] = e.edw[1]
    log[i, kk, 16] = x.rb.m
    log[i, kk, 17] = x.rb.rc[0]
    log[i, kk, 18] = x.rb.rc[1]
    for c in range(4):
        log[i, kk, 20 + c] = x.act[c]
        log[i, kk, 24 + c] = s.q[c]


@wp.kernel
def advance(P: wp.array(dtype=EnvParam), S: wp.array(dtype=EnvState), X: wp.array(dtype=Est),
            M: wp.array(dtype=Metric), G: wp.array2d(dtype=float), ctype: wp.array(dtype=int),
            ffsrc: wp.array(dtype=int), ffa: wp.array(dtype=wp.vec3), ffw: wp.array(dtype=wp.vec3),
            esa: wp.array(dtype=wp.vec3), esw: wp.array(dtype=wp.vec3), da: wp.array(dtype=wp.vec3),
            dw: wp.array(dtype=wp.vec3), rw: RewW, rew: wp.array(dtype=float), cfg: Cfg, seed: int, decim: int,
            log: wp.array3d(dtype=float), nlog: int, klog: int):
    """推进 decim 个控制步。"""
    i = wp.tid()
    pr = P[i]
    x = Step()
    x.s = S[i]
    x.e = X[i]
    x.m = M[i]
    total = float(0.0)
    for j in range(decim):
        if x.s.alive == 1:
            if G[i, G_AD_L] > 0.0:
                x.e = ledger_inertia(x.e, pr, G, i, ffsrc[i], float(x.s.k), cfg)
            mdl = nominal_model(G, i, x.e, cfg)
            x = phase_control(x, pr, G, i, ctype[i], ffsrc[i], ffa[i], ffw[i], esa[i], esw[i], mdl, cfg)
            x = phase_payload(x, pr, cfg)
            x = phase_plant(x, pr, cfg)
            x = phase_sense(x, pr, G, i, ffsrc[i], mdl, seed, cfg)
            pe = wp.length(x.s.p - reference(pr, float(x.s.k), cfg).p)
            total = total - (rw.tilt * x.tilt * x.tilt + rw.p * pe * pe + rw.w * wp.dot(x.s.w, x.s.w)
                             + rw.v * wp.dot(x.s.v, x.s.v) + rw.du * x.dcm * x.dcm)
            if x.s.alive == 0:
                total = total - rw.crash
            if i < nlog:
                write_log(log, i, klog + j, x)
    S[i] = x.s
    X[i] = x.e
    M[i] = x.m
    rew[i] = total
    da[i] = x.da
    dw[i] = x.dw
