"""对照实验（场景 T）：不看投放指令，只让观测器自己按斜率往前外推扰动，够不够用？

思路来自 PRED-MPPI（https://pred-mppi.github.io/，高阶观测器给出扰动预告）。这里是按项目主页的描述自己搭的简化版，不是复现。
做法：扩张状态观测器估出扰动 d，后面串一个二阶跟踪微分器得到斜率，未来扰动 = d + 斜率 × 提前量，再交给同一个 MPC。
MPC 是线性、无约束的，沿时域逐步外推（斜坡）的效果就是“斜率 × 一个等效提前量”，所以只扫提前量；提前量 0 = 原来的 MPC。
用法：python experiments/payload_compensation/observer_extrapolation.py --out runs/release_benchmark/T            # 扫提前量，约 3 分钟
      python experiments/payload_compensation/observer_extrapolation.py --tune --out runs/release_benchmark/T     # 先把外推参数和 MPC 权重一起重调（约 10 分钟，增益存盘，之后不加 --tune 也会用）
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from payload_release import tune  # noqa: E402
from payload_release.core import Est  # noqa: E402
from payload_release.mpc import MpcLaw  # noqa: E402
from payload_release.scenarios import scenario  # noqa: E402

wp.set_module_options({"enable_backward": False})
V5 = wp.types.vector(length=5, dtype=float)
KEYS = dict(ex_w=(2.0, 40.0), ex_lin=(0.002, 0.3), ex_rot=(0.0002, 0.03))      # 微分器带宽 rad/s、加速度提前量 s、角加速度提前量 s
SCAN = [(5, 0, 0), (5, .05, 0), (5, .1, 0), (5, .2, 0), (5, 0, .005), (5, 0, .01), (5, 0, .02), (15, .025, 0), (15, .05, 0), (15, 0, .005), (15, 0, .01)]


@wp.kernel
def extrapolate(X: wp.array(dtype=Est), F: wp.array2d(dtype=float), q: wp.array2d(dtype=float), dt: float, out: wp.array(dtype=Est)):
    i = wp.tid()
    e = X[i]
    w = q[i, 0]
    z = V5(e.ed[0], e.ed[1], e.ed[2], e.edw[0], e.edw[1])            # 观测器现在的估计：三个方向加速度、滚转和俯仰角加速度
    for c in range(5):
        r = z[c] - F[i, c]
        F[i, c] = F[i, c] + dt * (F[i, 5 + c] + 2.0 * w * r)
        F[i, 5 + c] = F[i, 5 + c] + dt * w * w * r                   # 斜率
    a = q[i, 1]
    b = q[i, 2]
    e.ed = e.ed + wp.vec3(wp.clamp(F[i, 5] * a, -3.0, 3.0), wp.clamp(F[i, 6] * a, -3.0, 3.0), wp.clamp(F[i, 7] * a, -3.0, 3.0))
    e.edw = e.edw + wp.vec3(wp.clamp(F[i, 8] * b, -40.0, 40.0), wp.clamp(F[i, 9] * b, -40.0, 40.0), 0.0)
    out[i] = e


class Extrapolated(MpcLaw):
    """同一个 MPC，只是把观测器估计换成外推后的值；观测器本身不变。"""

    def __init__(self, sim, q):
        super().__init__(sim)
        self.q, self.F = q, wp.zeros((sim.n, 10), dtype=float, device=sim.device)
        self.X = wp.zeros(sim.n, dtype=Est, device=sim.device)

    def apply(self, gp=None):
        s = self.sim
        keep = s.X
        wp.launch(extrapolate, dim=s.n, device=s.device, inputs=[keep, self.F, self.q, s.plant.dt, self.X])
        s.X = self.X
        super().apply(gp)
        s.X = keep


def fly(name, table, n, dist, plant, seed, sid=None):
    q = np.stack([np.broadcast_to(np.asarray(table[k], np.float32), n) for k in KEYS], 1)
    q = wp.from_torch(torch.tensor(q, device="cuda:0"))
    return tune.fly(name, table, n, dist, plant, seed, sid, law=lambda s: Extrapolated(s, q))


def retune(name, start, dist, plant, seed=5000):
    """预算和起点的取法与 tune.tune_fly 相同，多搜三个外推参数。"""
    keys = tune.METHODS[name.replace("+GP", "")]["keys"] + list(KEYS) + (["gp_lead", "wo_gp"] if name.endswith("+GP") else [])
    check = lambda g: float(tune.cost(fly(name, g, 4096, dist, plant, 31337).events()).mean())
    g = tune.split_axes(dict(tune.DEFAULT, **start))
    best = (check(g), g)
    for gens, pop, nsc, sigma in ((24, 128, 64, 0.12), (12, 32, 384, 0.03)):
        sid = np.tile(np.arange(nsc), pop)
        g = tune.tune_closed_loop(lambda t, s: tune.cost(fly(name, t, pop * nsc, dist, plant, s, sid).events()), keys, best[1], gens=gens, pop=pop,
                                  nsc=nsc, elite=0.15, seed=seed, sigma=sigma, verbose=False)
        seed += 1000
        best = min(best, (check(g), g), key=lambda q: q[0])
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsc", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--jit", type=float, default=0.06)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    plant, dist = scenario("T", (a.jit, a.jit))
    G, rows, saved = tune.load_gains("T"), [], os.path.join(a.out, "extrapolation_gains.json")
    tune.RANGE.update(KEYS)
    tune.START.update(ex_w=5.0, ex_lin=0.02, ex_rot=0.002)
    best = json.load(open(saved)) if a.out and os.path.isfile(saved) else {}
    for name in ("MPC+ID", "MPC+ID+GP"):
        pre = name.replace("+ID", "+FUSE+ID")
        if a.tune:
            best[name] = retune(name, dict(G[name], **{k: tune.START[k] for k in KEYS}), dist, plant)
        runs = [("不外推", {}, tune.fly(name, G[name], a.nsc, dist, plant, a.seed).events()),
                ("投放指令预告", {}, tune.fly(pre, G[pre], a.nsc, dist, plant, a.seed).events())]
        for label, g in [("扫描", dict(G[name], ex_w=w, ex_lin=lin, ex_rot=rot)) for w, lin, rot in SCAN] + [("重调", best[name])] * (name in best):
            runs.append((label, g, fly(name, g, a.nsc, dist, plant, a.seed).events()))
        ok = ~np.any([e["crashed"] for *_, e in runs], axis=0)       # 一两架坠毁就能带偏平均值，所以误差只在全都没坠的飞机上比，坠毁率单列
        for label, g, e in runs:
            r = dict(method=name, name=label, **{k: g.get(k, 0.0) for k in KEYS}, J=float(tune.cost(e)[ok].mean()), rms_cm=float(e["rms_p"][ok].mean()) * 100,
                     tilt=float(e["peak_tilt"][ok].mean()), dp_cm=float(e["peak_dp"][ok].mean()) * 100, crash=float(e["crashed"].mean()), n_ok=int(ok.sum()))
            rows.append(r)
            print(f"{name:10s} {label:8s} 带宽 {r['ex_w']:4.1f} rad/s 提前 {r['ex_lin']*1000:3.0f} / {r['ex_rot']*1000:4.1f} ms  J {r['J']:.3f}  "
                  f"航线RMS {r['rms_cm']:.3f} cm  倾角 {r['tilt']:.3f}°  位移 {r['dp_cm']:.2f} cm  坠毁 {r['crash']*100:.2f}%（共同存活 {r['n_ok']} 架）", flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        if a.tune:
            json.dump(best, open(saved, "w"), indent=1)
        with open(os.path.join(a.out, "extrapolation.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
