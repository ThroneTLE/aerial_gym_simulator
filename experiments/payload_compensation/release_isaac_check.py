"""Isaac Gym / PhysX 交叉验证：同一批场景、同一份控制器和噪声，物理分别用 payload_release 自带动力学和 PhysX。

两套物理的结论应一致。用法：
  python experiments/payload_compensation/release_isaac_check.py --scenario B --n 64 --out runs/release_benchmark/physx_B.csv
  python experiments/payload_compensation/release_isaac_check.py --scenario T --n 128 --jit 0.06 --out runs/release_benchmark/physx_T.csv   （边飞航线边投放）
  python experiments/payload_compensation/release_isaac_check.py --chain 6 --n 64 --jit 0.06 --out runs/release_benchmark/physx_chain.csv   （软链挂子无人机）
软链在 PhysX 里是每条 6 节、节间万向节、每米 60 g 的真链子；自带动力学里是一根没有重量、只拉不推的绳。
"""
import isaacgym  # noqa: F401  必须最先导入
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402

from payload_release import nneso  # noqa: E402
from payload_release.core import FF_EXT, ReleaseSim, episode_seconds  # noqa: E402
from payload_release.isaac import IsaacSim  # noqa: E402
from payload_release.scenarios import scenario  # noqa: E402
from payload_release.tune import DEFAULT, METHODS, load_gains  # noqa: E402


def report(a, names, res, calls):
    print(f"\n场景 {a.scenario}，每种方法 {a.n} 架 × 4 次释放，抖动 ±{a.jit*1000:.0f} ms；PhysX 刚体属性更新 {calls} 次")
    rows = []
    print(f"{'方法':16s} {'倾角峰值° 自带/PhysX':>22s} {'位移峰值cm 自带/PhysX':>22s} {'全程误差RMS cm 自带/PhysX':>24s} {'逐次释放相关系数':>10s} {'坠毁':>8s}")
    for x in names:
        A, B = res["自带动力学", x], res["PhysX", x]
        r = np.corrcoef(A["peak_tilt"].ravel(), B["peak_tilt"].ravel())[0, 1]
        rows.append(dict(method=x, n=a.n, tilt_own=A["peak_tilt"].mean(), tilt_physx=B["peak_tilt"].mean(), dp_own_cm=A["peak_dp"].mean() * 100,
                         dp_physx_cm=B["peak_dp"].mean() * 100, rms_own_cm=A["rms_p"].mean() * 100, rms_physx_cm=B["rms_p"].mean() * 100, corr=r,
                         crash_own=int(A["crashed"].sum()), crash_physx=int(B["crashed"].sum())))
        q = rows[-1]
        print(f"{x:16s} {q['tilt_own']:10.3f} / {q['tilt_physx']:.3f} {q['dp_own_cm']:12.2f} / {q['dp_physx_cm']:.2f} {q['rms_own_cm']:14.2f} / {q['rms_physx_cm']:.2f} "
              f"{r:12.4f}   {q['crash_own']} / {q['crash_physx']}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    sys.stdout.flush()
    os._exit(0)


def route(a):
    """航线场景：每种方法各飞一遍自带动力学和 PhysX（逐拍闭环，方法一个一个来，每种约 2 分钟）。"""
    from experiments.payload_compensation.track_and_release import W, run
    plant, dist = scenario("T", (a.jit, a.jit))
    G, isim, res, names = load_gains("T"), IsaacSim(a.n, plant), {}, a.methods
    for m in names:
        for eng, s in (("自带动力学", None), ("PhysX", isim)):
            t = time.time()
            res[eng, m] = run(m, a.n, plant, dist, a.seed, G, a.weights or W, sim=s).events()
            print(m, eng, f"{time.time()-t:.0f}s", flush=True)
    report(a, names, res, isim.props_calls)


def chain(a):
    """软链挂子无人机：从悬停开始（带初始摆角），重量、链长每架都不同。经典用场景 C 的增益，网络用场景 C 的权重。"""
    from payload_release.isaac import IsaacChain
    from payload_release.tune import fly
    plant, dist = scenario("B", (a.jit, a.jit), rope=True, buf_hi=0.0, sw0=0.2, **(dict(lc_lo=a.chain_len, lc_hi=a.chain_len) if a.chain_len else {}))
    W, sid, res = os.path.join(os.path.dirname(nneso.__file__), "weights"), np.arange(a.n), {}
    isim = IsaacChain(a.n, plant, dist, seed=a.seed, seg=a.chain, chain_m=0.06 if a.chain > 1 else 0.0, sub=8 if a.chain > 1 else 4)
    names = a.methods
    for m in names:
        for eng, s in (("自带动力学", ReleaseSim(a.n, plant)), ("PhysX", isim)):
            t = time.time()
            if m.endswith(".pt"):
                net, ex = nneso.load(os.path.join(W, m))
                res[eng, m] = nneso.rollout(net, nneso.rig_for(net, ex, a.n, plant, dist, sim=s), dist, sid=torch.as_tensor(sid, dtype=torch.int32, device="cuda:0"), seed=a.seed)
            else:
                res[eng, m] = fly(m.split("@")[0], load_gains("C")[m], a.n, dist, plant, a.seed, sid=sid, sim=s).events()
            print(m, eng, f"{time.time()-t:.0f}s", flush=True)
    a.scenario = "B（软链）"
    report(a, names, res, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="B")
    ap.add_argument("--n", type=int, default=64, help="每种方法的飞机数")
    ap.add_argument("--jit", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--net", default=None)
    ap.add_argument("--methods", nargs="*", default=None, help="航线 / 软链场景比哪些方法")
    ap.add_argument("--chain-len", type=float, default=0.0, help="链长 m，不给就按场景范围随机")
    ap.add_argument("--chain", type=int, default=0, help="载荷用软链挂；数字 = 每条链几节")
    ap.add_argument("--weights", default=None, help="航线场景的权重目录")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.chain:
        a.methods = a.methods or ["ADRC", "ADRC+FUSE+ID@60", "ADRC+FUSE+LED@60", "pleso_C_led.pt"]
        return chain(a)
    a.methods = a.methods or ["ADRC+ID", "MPC+ID+GP", "ADRC+FUSE+ID+GP", "PL-ESO", "PL-ESO+GP"]
    if a.scenario == "T":
        return route(a)
    plant, dist = scenario(a.scenario, (a.jit, a.jit))
    tag = f"@{int(round(a.jit * 1000))}"
    names = ["PID", "ADRC", "INDI", "INDI+ID", "ADRC+FUSE+ID" + tag]
    G = load_gains(a.scenario)
    N = len(names) * a.n
    sid = np.tile(np.arange(a.n), len(names))
    net_path = a.net or os.path.join(os.path.dirname(nneso.__file__), "weights", f"pleso_{a.scenario}.pt")
    base = lambda x: x.split("@")[0]
    T = episode_seconds(dist)
    res, t0 = {}, time.time()
    isim = IsaacSim(N, plant)
    print("PhysX 就绪", round(time.time() - t0, 1), "s", flush=True)
    for eng, s in (("自带动力学", ReleaseSim(N, plant)), ("PhysX", isim)):
        s.set_controller(np.repeat([METHODS[base(x)]["ctype"] for x in names], a.n),
                         np.repeat([METHODS[base(x)].get("ff", FF_EXT) for x in names], a.n))
        s.set_gains({k: np.repeat([G[x].get(k, DEFAULT[k]) for x in names], a.n) for k in DEFAULT})
        s.reset(a.seed, dist, sid=sid)
        t1 = time.time()
        s.run(T)
        ev = s.events()
        for i, x in enumerate(names):
            res[eng, x] = {k: v[i * a.n:(i + 1) * a.n] for k, v in ev.items()}
        print(eng, "用时", round(time.time() - t1, 1), "s", flush=True)
    if os.path.isfile(net_path):
        net, ex = nneso.load(net_path)
        for eng, s in (("自带动力学", None), ("PhysX", isim)):
            rig = nneso.rig_for(net, ex, N, plant, dist, sim=s)
            ev = nneso.rollout(net, rig, dist, sid=torch.as_tensor(sid, dtype=torch.int32, device="cuda:0"), seed=a.seed)
            res[eng, "PL-ESO"] = {k: v[:a.n] for k, v in ev.items()}
        names.append("PL-ESO")
    report(a, names, res, isim.props_calls)


if __name__ == "__main__":
    main()
