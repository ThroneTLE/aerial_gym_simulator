"""超出设计条件时的鲁棒性：所有控制器保持标称条件下调好 / 训好的参数不变，只改真实飞机或释放机构。

用法：python experiments/payload_compensation/release_robustness.py --scenario B --out runs/release_benchmark/robust_B
"""
import argparse
import csv
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import warp as wp  # noqa: E402

from experiments.payload_compensation.release_benchmark import default_net, evaluate  # noqa: E402
from payload_release.core import EnvParam, summarize  # noqa: E402
from payload_release.scenarios import MASS, make_dist, make_plant  # noqa: E402
from payload_release.sim import EnvState  # noqa: E402
from payload_release.tune import cost  # noqa: E402

METHODS_SHOWN = ("ADRC", "INDI", "ADRC+ID", "INDI+ID", "ADRC+FUSE+ID", "PL-ESO")


def edit_params(fn):
    """fn(p, n)：直接改 numpy 结构数组里的场景参数。"""
    def f(sim):
        p = sim.P.numpy().copy()
        fn(p)
        sim.P = wp.array(p, dtype=EnvParam, device=sim.device)
    return f


def _first(p):
    return np.arange(p.shape[0]), np.argmin(p["rel"], 1)          # 每架飞机最先释放的那个挂点


def _spec(s, dt=0.005):
    def f(p):
        p["jit"][:] = s / dt
    return edit_params(f)


def _late(s, dt=0.005):
    def f(p):
        p["warn"] -= round(s / dt)
    return edit_params(f)


def _delay2(p):
    p["xd"][:] = 2


def _jam(p):
    p["rel"][_first(p)] = 1e9


def _surprise(p):
    p["warn"][_first(p)] = 1e9


def _hit(sim, dw=6.0):
    """起飞瞬间被撞：滚转 / 俯仰转速各突变 ±dw 以内。同一场景号对所有方法给同样的冲击。"""
    s, sid = sim.S.numpy().copy(), sim.sid.numpy()
    s["w"][:, :2] += np.random.default_rng(5).uniform(-dw, dw, (sid.max() + 1, 2))[sid]
    sim.S = wp.array(s, dtype=EnvState, device=sim.device)


def cases(name):
    """(说明, 分布改动, 平台改动, 场景编辑)。标称条件：抖动 ±60 ms。"""
    m = MASS[name]
    noisy = make_plant(m)
    noise = {k: getattr(noisy, k) * 2 for k in ("s_gyro", "s_acc", "s_p", "s_v", "s_q")}
    return [
        ("标称（±60 ms）", {}, {}, None),
        ("载荷超重 1.0–1.33 倍上限", dict(mass_lo=m, mass_hi=m * 4 / 3), {}, None),
        ("电机滞后 0.10 s（设计 0.02–0.08）", dict(tau_lo=0.10, tau_hi=0.10), {}, None),
        ("未知延迟 10 ms（设计 0–5）", {}, {}, edit_params(_delay2)),
        ("全部传感器噪声 ×2", {}, noise, None),
        ("持续风力 2 N", dict(wind_hi=2.0), {}, None),
        ("推力系数误差 ±20 %", dict(kT_common=0.2, kT_motor=0.05), {}, None),
        ("惯量 / 空机质心误差 ×3", dict(I_rel=0.3, com_xy=0.015, com_z=0.03), {}, None),
        ("载荷质心偏差 ±6 cm", dict(mnt_xy=0.06, mnt_z=0.04), {}, None),
        ("分离更猛：0.6 m/s、卸载 0.2 s", dict(vsep_hi=0.6, sepT_hi=0.2), {}, None),
        ("机构抖动 ±200 ms，规格误填 ±30 ms", dict(jit_lo=0.2, jit_hi=0.2), {}, _spec(0.03)),
        ("机构平均延迟多 0.15 s，未告知", {}, {}, _late(0.15)),
        ("第一个载荷卡住没放下", {}, {}, edit_params(_jam)),
        ("第一个载荷无指令意外脱落", {}, {}, edit_params(_surprise)),
        ("满载时突然被撞：转速突变 ±6 rad/s", {}, {}, _hit),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="B", choices=["A", "B"])
    ap.add_argument("--nsc", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--net", action="append", help="权重文件，可多次给出：名称=路径")
    ap.add_argument("--methods", nargs="*", default=list(METHODS_SHOWN[:-1]))
    ap.add_argument("--no-guard", action="store_true", help="另加一列：同一个网络不开安全监督")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    nets = dict(x.split("=", 1) for x in a.net) if a.net else {"PL-ESO": default_net(a.scenario)}
    if a.no_guard:
        nets.update({f"{k} 无监督": v for k, v in list(nets.items())})
    rows, t0 = [], time.time()
    print(f"场景 {a.scenario}，{a.nsc} 架 × 4 次释放；倾角峰值 °（坠毁率 %）")
    head = list(a.methods) + list(nets)
    print(f"{'条件':22s} " + " ".join(f"{h:>14s}" for h in head))
    for label, over, plant_over, edit in cases(a.scenario):
        plant = dataclasses.replace(make_plant(MASS[a.scenario]), **plant_over)
        dist = make_dist(MASS[a.scenario], (0.06, 0.06), **over)
        res, P = evaluate(a.scenario, plant, dist, 0.06, a.nsc, a.seed, a.methods, nets, edit)
        cells = []
        for m, ev in res.items():
            z = summarize(ev, boot=200)
            rows.append(dict(scenario=a.scenario, case=label, method=m, J=float(cost(ev).mean()), tilt=z["peak_tilt"][0],
                             tilt_lo=z["peak_tilt"][1], tilt_hi=z["peak_tilt"][2],
                             tilt_p99=float(np.percentile(ev["peak_tilt"], 99)), dp_cm=z["peak_dp"][0] * 100,
                             rms_cm=z["rms_p"][0] * 100, du=z["du"][0], crash=z["crash"][0] * 100))
            cells.append(f"{z['peak_tilt'][0]:7.2f} ({z['crash'][0]*100:4.1f})")
        print(f"{label:22s} " + " ".join(f"{c:>14s}" for c in cells), flush=True)
    print(f"用时 {time.time()-t0:.0f}s")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "robustness.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
