"""边飞 8 字航线边投放（场景 T）：在线 GP、预演层 MPC、预告网络各管哪一段误差，合起来怎么样。

同一批场景号逐架配对。场景：B 的飞机（四个 0~0.6 kg 载荷），8 字航线最大约 2.5 m/s，阻力与速度引起的力矩控制器都不知道；
先飞 9~11 s（约一圈多）再开始投放，每 3~3.5 s 放一个。方法名里 +GP 表示接了在线 GP（ogp.py），MPC 开头用预演层（mpc.py）。
"MPC+ID" / "MPC+ID+GP" 的结构对应论文 GP-MPC-GESO（Control Engineering Practice 165, 106587）里的 MPC-GESO / GP-MPC-GESO。
用法：python experiments/payload_compensation/track_and_release.py --out runs/release_benchmark/T
      python experiments/payload_compensation/track_and_release.py --gp-ablation --out runs/release_benchmark/T   （GP 三处改动各起多大作用）
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import warp as wp  # noqa: E402

from payload_release import nneso  # noqa: E402
from payload_release.core import episode_seconds, summarize  # noqa: E402
from payload_release.scenarios import scenario  # noqa: E402
from payload_release.sim import LOG_COLS  # noqa: E402
from payload_release.tune import cost, fly, load_gains  # noqa: E402

W = os.path.join(os.path.dirname(os.path.abspath(nneso.__file__)), "weights")
CLASSIC = ["ADRC+ID", "INDI+ID", "MPC+ID", "MPC+ID+GP", "MPC+FUSE+ID", "MPC+FUSE+ID+GP", "ADRC+FUSE+ID", "ADRC+FUSE+ID+GP"]
NETS = {"PL-ESO": "pleso_T.pt", "PL-ESO+GP": "pleso_T_gp.pt"}
CASES = {"标准": {}, "阻力加倍": dict(cd_lo=1.2, cd_hi=2.4), "航线更快": dict(trT_lo=5.2, trT_hi=6.5),
         "航线不重复": dict(trB=0.5, trAx_lo=0.9, trAx_hi=1.5),          # 叠加不可公约的第二个频率，速度范围相近，但从不走回头路
         "起飞就投": dict(t1_lo=2.5, t1_hi=3.5),                         # 第一次投放时 GP 还没攒够数据
         "电机滞后 0.10 s": dict(tau_lo=0.10, tau_hi=0.10)}              # 超出设计范围（0.02~0.08 s），看稳定裕度


OFF = dict(sd0=-2.0, sd1=-1.0)                                             # 把握程度恒为 0：ESO 一直用没把握时的带宽
GP_ABL = {"完整": {}, "学加速度，不学力": dict(force=0), "ESO 不随把握程度放慢": OFF, "常值偏置全程共用（不分段）": dict(bias=1),
          "不加常值偏置": dict(bias=0), "释放前后的数据也用": dict(skip=0), "更新时不修正 ESO": dict(sync=0),
          "上面几处都去掉": dict(OFF, force=0, bias=0, skip=0, sync=0)}


def run(name, n, plant, dist, seed, gains, wdir, log=None, gp_kw=None, sim=None):
    """飞一种方法，返回仿真对象。sim：可传入 IsaacSim，用 PhysX 飞同一批场景。"""
    if name in NETS:
        net, ex = nneso.load(os.path.join(wdir, NETS[name]))
        rig = nneso.rig_for(net, ex, n, plant, dist, sim=sim, **({"gp": gp_kw or True} if name.endswith("+GP") else {}))
        nneso.rollout(net, rig, dist, seed=seed, log=log)
        return rig.sim
    return fly(name, gains[name], n, dist, plant, seed, log=log, gp_kw=gp_kw, sim=sim)


def gp_ablation(a, gains):
    """只改 GP 的做法，其余（网络、增益、场景）都不变。"""
    plant, dist = scenario("T", (a.jit, a.jit))
    out = []
    for base in [m for m in a.methods if m.endswith("+GP")]:
        E = {label: run(base, a.nsc, plant, dist, a.seed, gains, a.weights, gp_kw=kw).events() for label, kw in GP_ABL.items()}
        ok = ~np.any([e["crashed"] for e in E.values()], axis=0)            # 除坠毁率外，都在共同存活的飞机上算
        for label, e in E.items():
            out.append(dict(method=base, name=label, J=float(cost(e)[ok].mean()), rms_cm=float(e["rms_p"][ok].mean()) * 100, tilt=float(e["peak_tilt"][ok].mean()),
                            dp_cm=float(e["peak_dp"][ok].mean()) * 100, du=float(e["du"][ok].mean()), crash=float(e["crashed"].mean()), n_ok=int(ok.sum())))
            r = out[-1]
            print(f"{base:16s} {label:18s} 航线RMS {r['rms_cm']:.3f} cm  倾角 {r['tilt']:.3f}°  位移 {r['dp_cm']:.2f} cm  J {r['J']:.3f}  坠毁 {r['crash']*100:.2f}%（共同存活 {r['n_ok']} 架）", flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "gp_ablation.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(out[0]))
            w.writeheader()
            w.writerows(out)


def boot_mean(x, n=2000, seed=0):
    """均值与 95 % 自助置信区间（按飞机重采样）。"""
    x = x.mean(1) if x.ndim == 2 else x
    m = x[np.random.default_rng(seed).integers(0, x.size, (n, x.size))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def horizontal_error(log, sim):
    """日志 → 每架每拍的水平航线误差 (n, 步)。"""
    c = [LOG_COLS.index("px"), LOG_COLS.index("py")]
    return np.linalg.norm(log[:, :, c] - sim.route(log.shape[1])[:, :, :2], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsc", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--jit", type=float, default=0.06)
    ap.add_argument("--weights", default=W)
    ap.add_argument("--methods", nargs="*", default=CLASSIC + list(NETS))
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--curves", type=int, default=256, help="另存多少架的误差曲线（标准场景）")
    ap.add_argument("--gp-ablation", action="store_true", help="只跑 GP 的消融")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    G, rows, curves, t0 = load_gains("T"), [], {}, time.time()
    if a.gp_ablation:
        return gp_ablation(a, G)
    for case in a.cases:
        plant, dist = scenario("T", (a.jit, a.jit), **CASES[case])
        ref = None
        print(f"\n{case}  {a.nsc} 架，抖动 ±{a.jit*1000:.0f} ms（“共同存活”= 所有方法都没坠的那些飞机）\n{'方法':18s} {'航线RMS cm':>10s} {'倾角峰°':>8s} {'重载°':>7s} {'位移峰cm':>8s} "
              f"{'抖动N':>6s} {'坠毁%':>6s} {'J':>6s} | 共同存活 {'RMS':>5s} {'倾角':>5s}   倾角差 / 航线误差差（共同存活，对 PL-ESO+GP，95% CI）")
        res = {}
        for m in a.methods:
            s = run(m, a.nsc, plant, dist, a.seed, G, a.weights)
            res[m], P = s.events(), s.P.numpy()
        hv = np.take_along_axis(P["mp"], np.argsort(P["rel"], 1), 1) > 0.75 * plant.mu_mean * 2
        ref = res.get("PL-ESO+GP")
        ok = ~np.any([e["crashed"] for e in res.values()], axis=0)          # 坠毁按最坏值计入平均，一两架就能带偏，所以另报共同存活的
        for m, e in res.items():
            z = summarize(e)
            r = dict(case=case, method=m, J=float(cost(e).mean()), rms_cm=z["rms_p"][0] * 100, rms_lo=z["rms_p"][1] * 100, rms_hi=z["rms_p"][2] * 100,
                     tilt=z["peak_tilt"][0], tilt_lo=z["peak_tilt"][1], tilt_hi=z["peak_tilt"][2], heavy=float(e["peak_tilt"][hv].mean()),
                     dp_cm=z["peak_dp"][0] * 100, du=z["du"][0], crash=z["crash"][0], n_ok=int(ok.sum()), dp_ok_cm=float(e["peak_dp"][ok].mean()) * 100, J_ok=float(cost(e)[ok].mean()))
            r.update(zip(("rms_ok_cm", "rms_ok_lo", "rms_ok_hi"), boot_mean(e["rms_p"][ok] * 100)))
            r.update(zip(("tilt_ok", "tilt_ok_lo", "tilt_ok_hi"), boot_mean(e["peak_tilt"][ok])))
            t = ""
            if ref is not None and m != "PL-ESO+GP":
                from release_benchmark import paired_ci
                c1, c2 = paired_ci(e["peak_tilt"][ok], ref["peak_tilt"][ok]), paired_ci(e["rms_p"][ok] * 100, ref["rms_p"][ok] * 100)
                r.update(dtilt=c1[0], dtilt_lo=c1[1], dtilt_hi=c1[2], drms=c2[0], drms_lo=c2[1], drms_hi=c2[2])
                t = f"{c1[0]:+.2f} [{c1[1]:+.2f},{c1[2]:+.2f}] / {c2[0]:+.2f} [{c2[1]:+.2f},{c2[2]:+.2f}]"
            rows.append(r)
            print(f"{m:18s} {r['rms_cm']:10.2f} {r['tilt']:8.2f} {r['heavy']:7.2f} {r['dp_cm']:8.2f} {r['du']:6.3f} {r['crash']*100:6.2f} {r['J']:6.2f} | {r['rms_ok_cm']:14.2f} {r['tilt_ok']:5.2f}   {t}  ({time.time()-t0:.0f}s)", flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        ks = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "method"), k))
        with open(os.path.join(a.out, "track.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, ks)
            w.writeheader()
            w.writerows(rows)
        if a.curves:
            plant, dist = scenario("T", (a.jit, a.jit), shuffle=1.0, t1_lo=10.0, t1_hi=10.0, ti_lo=3.0, ti_hi=3.0)      # 投放时刻对齐，便于平均
            K = int(episode_seconds(dist) / plant.dt)
            for m in a.methods:
                lg = wp.zeros((a.curves, K, len(LOG_COLS)), dtype=float, device="cuda:0")
                s = run(m, a.curves, plant, dist, a.seed + 5, G, a.weights, lg)
                P, L = s.P.numpy(), lg.numpy()
                curves[m] = (horizontal_error(L, s)[:, 1::2] * 100).astype(np.float16)       # 隔一拍存一个点，只为画图
                curves["ok|" + m] = s.S.numpy()["alive"]
            np.savez_compressed(os.path.join(a.out, "track_curves.npz"), t=np.arange(1, K + 1)[1::2] * plant.dt, rel=P["rel"], **curves)
        json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print("已写", a.out)


if __name__ == "__main__":
    main()
