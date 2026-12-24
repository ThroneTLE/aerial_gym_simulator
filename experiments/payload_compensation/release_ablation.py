"""消融与重复训练评估：把若干组权重放到同一批留出场景（抖动对数均匀 ±5–200 ms）上比较。

用法：python experiments/payload_compensation/release_ablation.py --scenario B --dir runs/release_benchmark/ablation \
          --run 完整方案=full_s0.pt,full_s1.pt,full_s2.pt --run 去掉释放指令=no_preview.pt --out runs/release_benchmark/ablation.csv
同一名称给出多个权重时报告均值和最小 / 最大值（不同随机种子）。
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.payload_compensation.release_benchmark import evaluate, heavy_mask  # noqa: E402
from payload_release.core import summarize  # noqa: E402
from payload_release.scenarios import scenario  # noqa: E402
from payload_release.tune import cost  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="B")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--ref", nargs="*", default=["ADRC", "INDI", "INDI+ID"])
    ap.add_argument("--nsc", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    plant, dist = scenario(a.scenario)
    rows = []

    def add(name, evs, P):
        q = []
        for ev in evs:
            z = summarize(ev, boot=5)
            q.append([float(cost(ev).mean()), z["peak_tilt"][0], float(ev["peak_tilt"][heavy_mask(P, plant.mu_mean * 2)].mean()),
                      z["peak_dp"][0] * 100, z["rms_p"][0] * 100, z["settle_abs"][0], z["du"][0], z["crash"][0] * 100])
        q = np.array(q)
        r = dict(name=name, n_seed=len(evs), **dict(zip(("J", "tilt", "heavy", "dp_cm", "rms_cm", "settle", "du", "crash"), q.mean(0))))
        r.update(J_min=q[:, 0].min(), J_max=q[:, 0].max(), tilt_min=q[:, 1].min(), tilt_max=q[:, 1].max())
        rows.append(r)
        print(f"{name:26s} J={r['J']:.3f} [{r['J_min']:.3f},{r['J_max']:.3f}] 倾角={r['tilt']:.3f}° 重载={r['heavy']:.3f}° 位移={r['dp_cm']:.2f}cm "
              f"RMS={r['rms_cm']:.2f}cm 回稳={r['settle']:.3f}s 抖动={r['du']:.3f}N 坠毁={r['crash']:.2f}%", flush=True)

    for spec in a.run:
        name, files = spec.split("=", 1)
        res, P = evaluate(a.scenario, plant, dist, 0.06, a.nsc, a.seed, [], {f: os.path.join(a.dir, f) for f in files.split(",")})
        add(name, list(res.values()), P)
    if a.ref:
        res, P = evaluate(a.scenario, plant, dist, 0.06, a.nsc, a.seed, a.ref, {})
        for m, ev in res.items():
            add(m, [ev], P)
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
