"""基线控制器统一调参：同场景、同预算、同代价、同电机抖动上限（交叉熵法 CEM）。"""
import json
import os
from typing import Dict, List, Optional

import numpy as np

from .core import ADRC, FF_DET, FF_EXT, FF_FUSE, FF_ID, FF_ORACLE, INDI, L1, PD, PID, Dist, Plant, ReleaseSim, episode_seconds

GAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gains")

# 搜索范围（对数均匀；lead 为线性 0~1）
RANGE = dict(kp_xy=(0.5, 60), kp_z=(1, 250), kv_xy=(1, 25), kv_z=(1, 50), kr=(20, 2400), kw=(5, 240),
             ki_p=(0.1, 40), ki_r=(5, 4000), wo_v=(1, 60), wo_z=(1, 60), wo_w=(4, 150), fc_lin=(0.3, 25), fc_z=(0.3, 25), fc_rot=(0.5, 60),
             m_scale=(0.8, 4.5), i_scale=(0.25, 3.0), l1_av=(3, 200), l1_aw=(3, 200), l1_fv=(0.2, 15),
             l1_fw=(0.5, 40), lead=(0.0, 1.0), ff_gain=(0.2, 1.5), ff_lead=(0.3, 40), ff_ramp=(1, 60), ff_thr=(1, 60), ff_over=(0.05, 8.0),
             ff_prev=(0.02, 4.0), ad_l=(0.0, 1.0), ff_prior=(0.0, 1.0),
             ad_tau=(0.0, 1.3), ad_i=(0.0, 1.3), ad_m=(0.0, 1.3), ad_b=(0.0, 1.5), gp_lead=(2, 80), wo_gp=(0.5, 60),
             q_p=(1, 1e6), q_v=(0.1, 1e4), q_t=(10, 1e6), q_w=(1e-2, 1e4), q_a=(1e-4, 10), q_z=(1e-2, 1e4), q_vz=(1e-3, 1e3),
             q_az=(1e-3, 100), t_scale=(0.5, 3.0))
LINEAR = {"ad_l", "lead", "ff_prior", "ad_tau", "ad_i", "ad_m", "ad_b"}
DEFAULT = dict(kp_xy=4., kp_z=8., kv_xy=3., kv_z=4.5, kr=120., kw=16., kr_yaw=15., kw_yaw=6., ki_p=2., ki_r=150.,
               wo_v=8., wo_w=25., fc_lin=4., fc_rot=12., m_scale=1.2, i_scale=1.3, l1_av=20., l1_aw=20.,
               l1_fv=2., l1_fw=5., lead=0.2, ff_gain=1.0, ff_lead=8., ff_ramp=8., ff_thr=8., ff_over=0.0,
               ff_prev=0.0, ff_prior=1.0, ad_tau=0.0, ad_i=0.0, ad_m=0.0, ad_b=0.0,
               rpm=0.0, led=0.0, ad_l=0.0, det_fix=0.0, gp_lead=25.0, wo_gp=0.0, wo_z=0.0, fc_z=0.0,
               q_p=3e4, q_v=300., q_t=2e4, q_w=200., q_a=0.01, q_z=200., q_vz=1.5, q_az=0.05, t_scale=1.6)
START = dict(DEFAULT, ff_over=1.0, ff_prior=0.6, ad_tau=0.4, ad_i=0.4, ad_m=0.4, ad_b=0.3, wo_z=8.0, fc_z=4.0)      # 搜索起点（默认 0 = 不用）
_ID = ["ad_tau", "ad_i", "ad_m"]
_IDB = _ID + ["ad_b"]                                   # 预演层按滞后查表换增益，自带这一条，不需要 ad_b
_Q = ["q_p", "q_v", "q_t", "q_w", "q_a", "q_z", "q_vz", "q_az", "t_scale"]
_FB = ["kp_xy", "kp_z", "kv_xy", "kv_z", "kr", "kw", "m_scale", "lead"]
METHODS: Dict[str, dict] = {
    "PD": dict(ctype=PD, keys=_FB),
    "PID": dict(ctype=PID, keys=_FB + ["ki_p", "ki_r"]),
    "L1": dict(ctype=L1, keys=_FB + ["i_scale", "l1_av", "l1_aw", "l1_fv", "l1_fw"]),
    "ADRC": dict(ctype=ADRC, keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w"]),
    "INDI": dict(ctype=INDI, keys=_FB + ["i_scale", "fc_lin", "fc_z", "fc_rot"]),
    "ADRC+FF": dict(ctype=ADRC, ff=FF_ID,
                    keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_lead", "ff_ramp", "ff_over"]),
    "ADRC+DET": dict(ctype=ADRC, ff=FF_DET,
                     keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_thr", "ff_over", "ff_ramp"]),
    "ADRC+FUSE": dict(ctype=ADRC, ff=FF_FUSE,
                      keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_lead", "ff_thr", "ff_over", "ff_prior"]),
    "ADRC+ID": dict(ctype=ADRC, keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w"] + _IDB),
    "INDI+ID": dict(ctype=INDI, keys=_FB + ["i_scale", "fc_lin", "fc_z", "fc_rot"] + _IDB),
    "ADRC+FUSE+ID": dict(ctype=ADRC, ff=FF_FUSE,
                         keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_lead", "ff_thr", "ff_over", "ff_prior"] + _IDB),
    # 载荷账本：起飞后自己称重，不靠指令认出哪几个掉了，惯量按平行轴公式当拍换（代替原来的质量辨识和释放检测）
    "ADRC+FUSE+LED": dict(ctype=ADRC, ff=FF_FUSE, fixed=dict(led=1.0),
                          keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_lead", "ff_thr", "ff_over", "ff_prior", "ad_l", "ad_tau", "ad_m", "ad_b"]),
    # 电机转速有回传（文献里最强的 INDI 都用它）；fixed 里的量不参与搜索
    "INDI+RPM": dict(ctype=INDI, keys=_FB + ["i_scale", "fc_lin", "fc_z", "fc_rot"] + _IDB, fixed=dict(rpm=1.0)),
    "ADRC+FUSE+RPM": dict(ctype=ADRC, ff=FF_FUSE, fixed=dict(rpm=1.0),
                          keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_lead", "ff_thr", "ff_over", "ff_prior"] + _IDB),
    # 预演层（mpc.py）：反馈和前馈都由 MPC 算；名字后面加 +GP 就再接上在线 GP（ogp.py）。这两类要用 fly() 逐拍闭环
    "MPC+ID": dict(ctype=PD, mpc=True, keys=_Q + ["m_scale", "i_scale", "wo_v", "wo_z", "wo_w"] + _ID),
    "MPC+FUSE+ID": dict(ctype=PD, mpc=True, ff=FF_FUSE,
                        keys=_Q + ["m_scale", "i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_thr", "ff_prior"] + _ID),
    "Oracle": dict(ctype=ADRC, ff=FF_ORACLE,
                   keys=_FB + ["i_scale", "wo_v", "wo_z", "wo_w", "ff_gain", "ff_lead", "ff_ramp", "ff_over"]),
}
DU_LIMIT = 0.20     # 电机指令平均逐拍变化上限 N（最大推力的 2%），所有方法共用


def cost(ev: Dict[str, np.ndarray]) -> np.ndarray:
    """逐架飞机代价：倾角峰值、位移峰值、全程位置误差、回稳时间；抖动超限和坠毁重罚。"""
    return (ev["peak_tilt"].mean(1) / 1.5 + ev["peak_dp"].mean(1) / 0.02 + ev["rms_p"] / 0.02
            + ev["settle_abs"].mean(1) / 0.5 + 10.0 * np.maximum(ev["du"] / DU_LIMIT - 1.0, 0.0)
            + 30.0 * ev["crashed"])


def split_axes(g: dict) -> dict:
    """热启动补全：竖直带宽没单独给时从“与水平相同”开始；GP 有把握时的 ESO 带宽从 2 rad/s 开始（没接 GP 时不起作用）。"""
    return dict(g, wo_z=g.get("wo_z") or g.get("wo_v", DEFAULT["wo_v"]), fc_z=g.get("fc_z") or g.get("fc_lin", DEFAULT["fc_lin"]),
                wo_gp=g.get("wo_gp") or 2.0)


def _enc(k, v):
    return v if k in LINEAR else np.log(v)


def _dec(k, x):
    lo, hi = RANGE[k]
    return np.clip(x if k in LINEAR else np.exp(x), lo, hi)


def _search(names, gens, pop, nsc, elite, seed, dist, plant, verbose, init=None, shrink=0.5):
    nm = len(names)
    sim = ReleaseSim(nm * pop * nsc, plant)
    sim.set_controller(np.repeat([METHODS[a]["ctype"] for a in names], pop * nsc),
                       np.repeat([METHODS[a].get("ff", FF_EXT) for a in names], pop * nsc))
    sid = np.tile(np.arange(nsc), nm * pop)
    rng = np.random.default_rng(seed)
    mean, std = {}, {}
    for a in names:
        ks = METHODS[a]["keys"]
        s0 = (init or {}).get(a)                                 # 热启动：从给定增益附近开始，步长按 shrink 缩小
        s0 = split_axes(s0) if s0 else None
        mean[a] = np.array([_enc(k, np.clip((s0 or START).get(k, START[k]), *RANGE[k])) for k in ks])
        std[a] = np.array([0.3 if k in LINEAR else 0.25 * (np.log(RANGE[k][1]) - np.log(RANGE[k][0])) for k in ks]) * (shrink if s0 else 1.0)
    T = episode_seconds(dist)
    for g in range(gens):
        table, cand = {k: np.empty(nm * pop) for k in DEFAULT}, {}
        for m, a in enumerate(names):
            ks, sl = METHODS[a]["keys"], slice(m * pop, (m + 1) * pop)
            z = mean[a] + std[a] * rng.standard_normal((pop, len(ks)))
            z[0] = mean[a]
            for k in DEFAULT:
                table[k][sl] = METHODS[a].get("fixed", {}).get(k, DEFAULT[k])
            for c, k in enumerate(ks):
                v = _dec(k, z[:, c])
                z[:, c] = _enc(k, v)
                table[k][sl] = v
            cand[a] = z
        sim.set_gains({k: np.repeat(v, nsc) for k, v in table.items()})
        sim.reset(seed + g, dist, sid=sid)                       # 每代换一批新场景，避免过拟合
        sim.run(T)
        J = cost(sim.events()).reshape(nm, pop, nsc).mean(2)
        for m, a in enumerate(names):
            o = np.argsort(J[m])[:max(4, int(elite * pop))]
            mean[a] = 0.25 * mean[a] + 0.75 * cand[a][o].mean(0)
            std[a] = np.maximum(0.25 * std[a] + 0.75 * cand[a][o].std(0), 0.015)
        if verbose and (g % 10 == 9 or g == 0):
            print(f"gen {g+1:3d} " + "  ".join(f"{a}={np.sort(J[m])[:8].mean():.3f}" for m, a in enumerate(names)), flush=True)
    out = {}
    for a in names:
        out[a] = dict(DEFAULT, **METHODS[a].get("fixed", {}))
        out[a].update({k: float(_dec(k, x)) for k, x in zip(METHODS[a]["keys"], mean[a])})
    return out


def tune(names: List[str], gens=40, pop=192, nsc=48, elite=0.12, seed=1000, dist=Dist(), plant=Plant(), restarts=1,
         verbose=True, inits: Optional[Dict[str, List[dict]]] = None, refine=15) -> Dict[str, dict]:
    """所有方法同批、同预算搜索；多次重启时用独立验证场景选优。inits[方法][r]：第 r 次重启的热启动增益。
    最后用 refine 代大样本精调（每个候选 6×nsc 个场景）：小样本看不到千分之几的失稳，不精调会留下尾部坠毁。
    restarts=0 时只精调 inits 给出的增益。"""
    best = {a: (np.inf, None) for a in names}
    if restarts == 0:
        g = {a: inits[a][0] for a in names}
        J = validate(names, g, dist, plant, nsc=4096)
        best = {a: (J[a], dict(DEFAULT, **g[a])) for a in names}
    for r in range(restarts):
        ini = {a: v[r] for a, v in (inits or {}).items() if r < len(v)}
        g = _search(names, gens, pop, nsc, elite, seed + 1000 * r, dist, plant, verbose, ini)
        J = validate(names, g, dist, plant, nsc=4096)
        for a in names:
            if J[a] < best[a][0]:
                best[a] = (J[a], g[a])
        if verbose:
            print(f"restart {r+1}: validation " + "  ".join(f"{a}={J[a]:.3f}" for a in names), flush=True)
    if refine:
        g = _search(names, refine, 48, 6 * nsc, 0.2, seed + 7000, dist, plant, False, {a: best[a][1] for a in names}, 0.2)
        J = validate(names, g, dist, plant, nsc=4096)
        for a in names:
            if verbose:
                print(f"精调 {a}: {best[a][0]:.3f} → {J[a]:.3f}", flush=True)
            if J[a] < best[a][0]:
                best[a] = (J[a], g[a])
    for a in names:                                     # 顶到搜索边界说明范围给窄了，对该方法不公平
        for k in METHODS[a]["keys"]:
            v, hi = best[a][1][k], RANGE[k][1]
            if k not in LINEAR and v > 0.97 * hi:
                print(f"注意：{a} 的 {k}={v:.3g} 接近搜索上限 {hi}", flush=True)
    return {a: best[a][1] for a in names}


def validate(names, gains, dist, plant, nsc=4096, seed=31337) -> Dict[str, float]:
    s = make_batch(names, gains, nsc, plant)
    s.reset(seed, dist, sid=s.default_sid)
    s.run(episode_seconds(dist))
    J = cost(s.events()).reshape(len(names), nsc).mean(1)
    return {a: float(j) for a, j in zip(names, J)}


def save_gains(gains: Dict[str, dict], tag="default"):
    os.makedirs(GAIN_DIR, exist_ok=True)
    p = os.path.join(GAIN_DIR, f"{tag}.json")
    old = json.load(open(p)) if os.path.isfile(p) else {}
    old.update(gains)
    json.dump(old, open(p, "w"), indent=1)
    return p


def load_gains(tag="default") -> Dict[str, dict]:
    return json.load(open(os.path.join(GAIN_DIR, f"{tag}.json")))


def make_batch(names: List[str], gains: Dict[str, dict], nsc: int, plant=Plant()) -> ReleaseSim:
    """每种方法 nsc 架飞机，场景号对齐，便于成对比较。"""
    bad = [a for a in names if a.endswith("+GP") or METHODS[a].get("mpc")]
    if bad:
        raise ValueError(f"{bad} 要逐拍闭环，请用 fly()")
    s = ReleaseSim(nsc * len(names), plant)
    rp = lambda f: np.repeat([f(a) for a in names], nsc)
    s.set_controller(rp(lambda a: METHODS[a]["ctype"]), rp(lambda a: METHODS[a].get("ff", FF_EXT)))
    s.set_gains({k: rp(lambda a: gains[a].get(k, DEFAULT[k])) for k in DEFAULT})
    s.default_sid = np.tile(np.arange(nsc), len(names))
    return s


def fly(name: str, table: dict, n: int, dist, plant=Plant(), seed=0, sid=None, edit=None, log=None, gp_kw=None, sim=None, law=None) -> ReleaseSim:
    """逐拍闭环飞完整回合。name 以 MPC 开头用预演层，以 +GP 结尾接在线 GP（gp_kw 传给 OnlineGP）；table 的值是数或长度 n 的数组。
    sim：可传入现成的 IsaacSim（n 架），用 PhysX 飞同一批场景。law：自定义控制律，law(sim) 返回带 apply(gp) 的对象（默认按 name 选）。"""
    from .mpc import MpcLaw
    from .ogp import OnlineGP
    m = METHODS[name.replace("+GP", "")]
    s = sim or ReleaseSim(n, plant)
    s.edit = edit
    s.set_controller(m["ctype"], m.get("ff", FF_EXT))
    s.set_gains({k: table.get(k, v) for k, v in DEFAULT.items()})
    for a in (s.ffa, s.ffw, s.esa, s.esw):
        a.zero_()
    s.reset(seed, dist, sid=np.arange(n) if sid is None else sid)
    law = law(s) if law else MpcLaw(s) if m.get("mpc") else None
    gp = OnlineGP(s, **(gp_kw or {})) if name.endswith("+GP") else None
    for k in range(int(episode_seconds(dist) / plant.dt)):
        if gp:
            gp.apply()
        if law:
            law.apply(gp)
        s.step(1, log, k)
    return s


def tune_fly(name: str, start: dict, dist, plant, gens=(24, 12), seed=5000, sigma=0.12, verbose=False) -> dict:
    """fly() 类方法调参：先 128×64 粗搜，再 32×384 精调（每个候选的场景数与 tune() 的精调相同）。
    起点、粗搜结果、精调结果在 4096 个验证场景上比，取最好的。"""
    keys = METHODS[name.replace("+GP", "")]["keys"] + (["gp_lead", "wo_gp"] if name.endswith("+GP") else [])
    g = split_axes(dict(DEFAULT, **start))
    check = lambda q: float(cost(fly(name, q, 4096, dist, plant, 31337).events()).mean())
    best = (check(g), g)
    for G, pop, nsc, sg in ((gens[0], 128, 64, sigma), (gens[1], 32, 384, 0.03)):
        sid = np.tile(np.arange(nsc), pop)
        g = tune_closed_loop(lambda t, s: cost(fly(name, t, pop * nsc, dist, plant, s, sid).events()), keys, g, gens=G, pop=pop, nsc=nsc,
                             elite=0.15, seed=seed, sigma=sg, verbose=verbose)
        seed += 1000
        best = min(best, (check(g), g), key=lambda q: q[0])
        g = best[1]
    return g


def tune_closed_loop(run, keys, start: dict, gens=12, pop=48, nsc=64, elite=0.2, seed=5000, sigma=0.12, verbose=True):
    """给定闭环评估函数 run(增益表, 场景种子) -> 每架代价，微调增益（用于含网络的闭环）。"""
    rng, start = np.random.default_rng(seed), split_axes(start)
    mean = np.array([_enc(k, np.clip(start.get(k, START[k]), *RANGE[k])) for k in keys])
    std = np.array([0.15 if k in LINEAR else sigma * (np.log(RANGE[k][1]) - np.log(RANGE[k][0])) for k in keys])
    for g in range(gens):
        z = mean + std * rng.standard_normal((pop, len(keys)))
        z[0] = mean
        table = {k: np.full(pop, float(start.get(k, DEFAULT[k]))) for k in DEFAULT}
        for c, k in enumerate(keys):
            v = _dec(k, z[:, c])
            z[:, c] = _enc(k, v)
            table[k] = v
        J = run({k: np.repeat(v, nsc) for k, v in table.items()}, seed + g).reshape(pop, nsc).mean(1)
        o = np.argsort(J)[:max(4, int(elite * pop))]
        mean = 0.3 * mean + 0.7 * z[o].mean(0)
        std = np.maximum(0.3 * std + 0.7 * z[o].std(0), 0.01)
        if verbose:
            print(f"  gen {g+1}: elite J={J[o].mean():.4f} center J={J[0]:.4f}", flush=True)
    out = dict(start)
    out.update({k: float(_dec(k, x)) for k, x in zip(keys, mean)})
    return out
