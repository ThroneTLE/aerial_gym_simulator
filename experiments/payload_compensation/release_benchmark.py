"""载荷释放控制器同场评估：反馈型基线 / 经典前馈 / 学习型 ESO / 已知真实质量与时刻的前馈（Oracle）。

所有方法用同一批场景号（同飞机、同时序、同噪声）成对比较；指标按释放事件统计，坠毁按最坏值封顶计入；
置信区间按飞机做自助法。用法：
  python experiments/payload_compensation/release_benchmark.py --scenario B --out runs/release_benchmark/B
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
from payload_release.scenarios import JITTERS, scenario  # noqa: E402
from payload_release.sim import LOG_COLS  # noqa: E402
from payload_release.tune import DU_LIMIT, METHODS, cost, fly, load_gains, make_batch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(nneso.__file__))
FEEDBACK = ["PD", "PID", "L1", "ADRC", "INDI", "ADRC+ID", "INDI+ID", "MPC+ID"]
PREVIEW = ["ADRC+FF", "ADRC+DET", "ADRC+FUSE", "ADRC+FUSE+ID", "MPC+FUSE+ID", "Oracle"]
KEYS = ("peak_tilt", "peak_dp", "peak_p", "pre_p", "rms_p", "rms_tilt", "settle_abs", "du")


def heavy_mask(P, mass_hi):
    m = np.take_along_axis(P["mp"], np.argsort(P["rel"], 1), 1)          # 按释放先后排列
    return m > 0.75 * mass_hi


def default_net(name):
    return os.path.join(HERE, "weights", f"pleso_{name}.pt")


def evaluate(name, plant, dist, jit, nsc, seed, methods, nets, edit=None):
    """同一批场景上跑完所有方法。前馈型基线用 jit 对应等级的增益；nets = {显示名: 权重路径}，名字以“无监督”结尾的不开安全监督。
    返回 ({方法: 事件表}, 场景参数)。"""
    G, tag = load_gains(name), f"@{int(round(jit * 1000))}"
    key = lambda a: a if a in FEEDBACK else a + tag
    gains = {a: G[key(a)] for a in methods if key(a) in G}              # 没有调过这个抖动等级的方法跳过（MPC 只调了一档）
    names = [a for a in gains if not METHODS[a].get("mpc")]
    out, P = {}, None
    if names:
        s = make_batch(names, gains, nsc, plant)
        s.edit = edit
        s.reset(seed, dist, sid=s.default_sid)
        s.run(episode_seconds(dist))
        ev, P = s.events(), s.P.numpy()
        out = {a: {k: v[i * nsc:(i + 1) * nsc] for k, v in ev.items()} for i, a in enumerate(names)}
        P = P[:nsc]
    for a in [a for a in gains if METHODS[a].get("mpc")]:
        out[a] = fly(a, gains[a], nsc, dist, plant, seed, edit=edit).events()
    for a, path in nets.items():
        net, ex = nneso.load(path)
        rig = nneso.rig_for(net, ex, nsc, plant, dist, **({"guard": False} if a.endswith("无监督") else {}))
        rig.sim.edit = edit
        out[a] = nneso.rollout(net, rig, dist, seed=seed)
        q = rig.sim.P.numpy()
        assert P is None or np.allclose(q["mp"], P["mp"]), "场景没有对齐"
        P = q
    return out, P


def responses(name, jit, nsc, seed, methods, nets, before=0.8, after=1.5):
    """按真实释放时刻对齐的响应：{方法: (事件, 时间, 量)}。量 = 倾角°、相对指令时刻的位移 m、真实 / 估计的力矩扰动（主方向）。"""
    plant, dist = scenario(name, (jit, jit))
    G, tag = load_gains(name), f"@{int(round(jit * 1000))}"
    T, c = episode_seconds(dist), {n: j for j, n in enumerate(LOG_COLS)}
    K, b, f = int(T / plant.dt), int(before / plant.dt), int(after / plant.dt)
    out, hv, ok = {}, None, True
    for a in list(methods) + list(nets):
        if a in nets:
            net, ex = nneso.load(nets[a])
            rig = nneso.rig_for(net, ex, nsc, plant, dist)
            lg = wp.zeros((nsc, K, len(LOG_COLS)), dtype=float, device=rig.device)
            nneso.rollout(net, rig, dist, seed=seed, log=lg)
            s, L = rig.sim, wp.to_torch(lg)
        else:
            s = make_batch([a], {a: G[a] if a in FEEDBACK else G[a + tag]}, nsc, plant)
            s.reset(seed, dist, sid=s.default_sid)
            L = s.run(T, nlog=nsc)
        P = s.P.numpy()
        L = L[:, :, [c[k] for k in ("tilt", "px", "py", "pz", "dwx", "dwy", "hwx", "hwy")]].cpu().numpy()
        ev = []
        for i in range(nsc):
            for j in range(4):
                r, w = int(P["rel"][i][j]), int(P["warn"][i][j])
                if r + f >= K:
                    continue
                x = L[i, r - b:r + f]
                p0 = L[i, w, 1:4]
                ax = 4 if j in (1, 3) else 5                       # y 向挂点主要产生滚转扰动，x 向产生俯仰扰动
                sg = -1.0 if j in (0, 1) else 1.0                  # 统一成“释放后扰动增大”的方向
                ev.append(np.stack([x[:, 0], np.linalg.norm(x[:, 1:4] - p0, axis=1), x[:, ax] * sg, x[:, ax + 2] * sg], 1))
        out[a] = np.asarray(ev, dtype=np.float32)
        ij = [(i, j) for i in range(nsc) for j in range(4) if int(P["rel"][i][j]) + f < K]
        hv = np.array([P["mp"][i][j] for i, j in ij])
        ok = ok & (s.S.numpy()["alive"][[i for i, _ in ij]] == 1)          # 所有方法都没坠的飞机才进平均曲线
        del L
    return out, hv, (np.arange(-b, f)) * plant.dt, ok


def paired_ci(a, b, boot=2000, seed=0):
    """逐架配对差 a−b 的均值与 95 % 自助置信区间。"""
    d = (a - b).mean(1) if a.ndim == 2 else a - b
    ix = np.random.default_rng(seed).integers(0, d.size, (boot, d.size))
    m = d[ix].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="B", choices=["A", "B"])
    ap.add_argument("--nsc", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261222, help="评估场景种子，与调参 / 训练 / 验证种子都不同")
    ap.add_argument("--net", default=None)
    ap.add_argument("--jit", type=float, nargs="*", default=list(JITTERS))
    ap.add_argument("--ideal", action="store_true", help="关闭非理想分离")
    ap.add_argument("--out", default="")
    ap.add_argument("--response", type=float, default=0.0, help=">0：另存该抖动等级下按释放时刻对齐的响应曲线")
    a = ap.parse_args()
    net = a.net or default_net(a.scenario)
    rows, t0 = [], time.time()
    for J in a.jit:
        plant, dist = scenario(a.scenario, (J, J), ideal=a.ideal)
        res, P = evaluate(a.scenario, plant, dist, J, a.nsc, a.seed, FEEDBACK + PREVIEW,
                          {"PL-ESO": net} if os.path.isfile(net) else {})
        hv = heavy_mask(P, plant.mu_mean * 2)
        print(f"\n场景 {a.scenario}  释放抖动 ±{J*1000:.0f} ms  {a.nsc} 架 × 4 次释放  ({time.time()-t0:.0f}s)")
        print(f"{'方法':10s} {'倾角峰值°':>16s} {'重载释放°':>8s} {'位移峰值cm':>9s} {'位置RMS cm':>9s} {'回稳s':>6s} {'抖动N':>6s} {'坠毁%':>6s}  与 PL-ESO 的倾角差 [95% CI]")
        for m, ev in res.items():
            z = summarize(ev)
            r = dict(scenario=a.scenario, jitter_ms=J * 1000, method=m, J=float(cost(ev).mean()),
                     heavy_tilt=float(ev["peak_tilt"][hv].mean()), crash=z["crash"][0])
            for k in KEYS:
                r[k], r[k + "_lo"], r[k + "_hi"] = z[k]
            d = ""
            if "PL-ESO" in res and m != "PL-ESO":
                c = paired_ci(ev["peak_tilt"], res["PL-ESO"]["peak_tilt"])
                r["dtilt_vs_pleso"], r["dtilt_lo"], r["dtilt_hi"] = c
                d = f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"
            rows.append(r)
            t = z["peak_tilt"]
            print(f"{m:10s} {t[0]:5.2f} [{t[1]:.2f},{t[2]:.2f}] {r['heavy_tilt']:8.2f} {z['peak_dp'][0]*100:9.2f} {z['rms_p'][0]*100:9.2f} "
                  f"{z['settle_abs'][0]:6.3f} {z['du'][0]:6.3f} {z['crash'][0]*100:6.2f}  {d}{'  超抖动预算' if z['du'][0] > DU_LIMIT * 1.03 else ''}")
    if a.out and a.response > 0:
        os.makedirs(a.out, exist_ok=True)
        ev, mp, t, ok = responses(a.scenario, a.response, 256, a.seed + 1, ["ADRC", "INDI", "ADRC+FUSE+ID"], {"PL-ESO": net})
        np.savez_compressed(os.path.join(a.out, "response.npz"), t=t, mass=mp, ok=ok, jit=a.response, **{f"ev_{k}": v.astype(np.float16) for k, v in ev.items()})
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("scenario", "jitter_ms", "method"), k))
        with open(os.path.join(a.out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w", encoding="utf-8"), indent=1)
        print("已写", a.out)


if __name__ == "__main__":
    main()
