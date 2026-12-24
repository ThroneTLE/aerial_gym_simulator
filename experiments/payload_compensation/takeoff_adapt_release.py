"""起飞自适应：没见过的飞机挂着没见过的重物起飞 → 飞几秒摸清重量、偏心、惯量、电机滞后 → 投放时当拍换模型并补偿（场景 U）。

比较的是同一批飞机：有 / 没有释放指令，一次掉一个 / 两个同时掉。指标统一从载荷真正掉落那一刻算起，这样有没有指令都能公平比。
用法：python experiments/payload_compensation/takeoff_adapt_release.py --out runs/release_benchmark/U      （约 3 分钟）
      --adapt  只看适应过程：离地后每个时刻的重量 / 偏心 / 电机滞后误差
      --tune   重调本场景的经典增益（约 25 分钟，写回 payload_release/gains/<场景>.json）
      --swing  数一数有多少架把还挂着的子机甩过 90°（约 10 分钟）
      --scenario C  载荷换成用软链挂着的子无人机（会晃、会松、会猛地绷紧）；--tuned U 表示直接拿刚性场景调好的增益和网络去飞
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from payload_release import nneso  # noqa: E402
from payload_release.core import ReleaseSim, episode_seconds, summarize  # noqa: E402
from payload_release.scenarios import scenario  # noqa: E402
from payload_release.tune import METHODS, cost, fly, load_gains, save_gains, tune_closed_loop  # noqa: E402

W = os.path.join(os.path.dirname(nneso.__file__), "weights")
NAMES = {"ADRC": "ADRC（线性 ESO）", "ADRC+FUSE+ID@60": "原来的最强经典组合", "ADRC+FUSE+LED@60": "载荷账本（经典）",
         "pleso.pt": "预告网络，不带账本", "pleso_led.pt": "预告网络 + 载荷账本"}
SC, TUNED = "U", "U"                       # 飞哪个场景、用哪个场景调出来的增益和网络（main 里按参数改）


def weights(name):
    return os.path.join(W, name.replace("pleso", f"pleso_{TUNED}"))


def setup(cmd, pair):
    """改场景：cmd=False 收不到指令；pair=True 改成第 1、2 个同时掉，第 3、4 个同时掉。指标从真正掉落算起。"""
    def f(sim):
        P = sim.P.numpy()
        r, o = np.arange(len(P)), np.argsort(P["rel"], 1)
        P["mrel"] = 1.0
        if pair:
            for x, y in ((0, 1), (2, 3)):
                for q in ("rel", "warn"):
                    P[q][r, o[:, y]] = P[q][r, o[:, x]]
        if not cmd:
            P["warn"][:] = 1e9
        sim.P.assign(P)
    return f


def run(name, n, dist, plant, edit, seed=20261224, log=None):
    if name.endswith(".pt"):
        net, ex = nneso.load(weights(name))
        rig = nneso.rig_for(net, ex, n, plant, dist)
        rig.sim.edit = edit
        nneso.rollout(net, rig, dist, seed=seed, log=log)
        return rig.sim
    return fly(name.split("@")[0], load_gains(TUNED)[name], n, dist, plant, seed, edit=edit, log=log)


def identified(sim, pair):
    """0.15 kg 以上的载荷，掉落后 0.2 s 内认出来的比例；认出用时的中位数；还没掉就报成掉了的比例（四个挂点都算）。"""
    X, P = sim.X.numpy(), sim.P.numpy()
    d = (X["trg"] - P["rel"]) * sim.plant.dt
    heavy = P["mp"] > 0.15
    good = (X["trg"] > 0) & (d >= -0.03) & (d < 0.2)
    early = (X["trg"] > 0) & (d < -0.03)
    return float(good[heavy].mean()), float(np.median(d[heavy & good])), float(early.mean())


def adapt(n, plant, dist):
    """适应过程：各时刻的单个质量误差、偏心力矩误差、电机滞后误差。"""
    m = METHODS["ADRC+FUSE+LED"]
    s = ReleaseSim(n, plant)
    s.set_controller(m["ctype"], m["ff"])
    s.set_gains(load_gains(TUNED)["ADRC+FUSE+LED@60"])
    s.reset(20261224, dist, sid=np.arange(n))
    P = s.P.numpy()
    kt, R = P["kT"].mean(1), np.array(plant.mounts)
    arm = np.stack([(R[j, 0] + P[f"dr{j}"][:, 0]) + 1j * (R[j, 1] + P[f"dr{j}"][:, 1]) for j in range(4)], 1)
    lag = P["tau"] + P["xd"] * plant.dt
    rows = []
    for k in range(1, int(3.4 / plant.dt) + 1):                  # 第一条投放指令最早在 3.44 s
        s.step(1)
        if k % 10:
            continue
        X = s.X.numpy()
        F = X["th"] * (X["lx"] + 1j * X["ly"])
        rows.append(dict(t=k * plant.dt, 离地后=k * plant.dt - float(np.median(X["kup"])) * plant.dt if (X["kup"] > 0).mean() > 0.5 else np.nan,
                         总重误差g=float(np.sqrt(np.mean((X["th"].sum(1) - P["mp"].sum(1) / kt) ** 2)) * 1000),
                         单个质量误差g=float(np.sqrt(np.mean((X["th"] - P["mp"] / kt[:, None]) ** 2)) * 1000),
                         偏心力矩误差=float(np.median(np.abs(F.sum(1) - (P["mp"] * arm).sum(1) / kt)) / np.median(np.abs((P["mp"] * arm).sum(1)))),
                         电机滞后误差=float(np.median(np.abs(np.exp(X["lag"]) * plant.tau0 / lag - 1)))))
    return rows


def episode(name, n, plant, dist, edit, seed=20261224):
    """逐步飞完一个回合，每步交出 (步数, 仿真)，给需要中途读状态的统计用。name 可以写成 "U:ADRC"，表示用场景 U 调出来的增益。"""
    net = None
    if name.endswith(".pt"):
        net, ex = nneso.load(weights(name))
        rig = nneso.rig_for(net, ex, n, plant, dist)
        s, rig.seed = rig.sim, seed
        s.edit = edit
        rig.reset(dist=dist)
    else:
        src, key = name.split(":") if ":" in name else (TUNED, name)
        m = METHODS[key.split("@")[0]]
        s = ReleaseSim(n, plant)
        s.set_controller(m["ctype"], m.get("ff", 0))
        s.set_gains(load_gains(src)[key])
        s.edit = edit
        s.reset(seed, dist, sid=np.arange(n))
    for k in range(int(episode_seconds(dist) / plant.dt)):
        if net is not None:
            with torch.no_grad():
                rig.command(net(rig.x()))
        s.step(1)
        if net is not None:
            rig.sense()
        yield k, s


def timeline(names, plant, dist, n=256, seed=20261224):
    """同一架飞机从起飞到投完的全过程（没有指令、单个掉）。挑账本方法倾角最接近中位数的那架，不挑最好看的。"""
    logs, pick = {}, None
    for name in names:
        L = []
        for k, s in episode(name, n, plant, dist, setup(False, False), seed):
            if k % 2 == 0:
                S, X = s.S.numpy(), s.X.numpy()
                q = S["q"]
                L.append(np.concatenate([S["p"][:, 2:3], np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 0:1] ** 2 + q[:, 1:2] ** 2), -1, 1))),
                                         X["th"] * (X["trg"] == 0), X["lJ"][:, :1], S["p"], q, S["lp"].reshape(n, 12)], 1))      # 后 19 列只有软链作图用
        P, ev = s.P.numpy(), s.events()
        if pick is None:                                   # names[0] = 主角
            mp = np.sort(P["mp"], 1)
            ok = ~ev["crashed"] & (mp[:, 0] > 0.08) & (np.diff(mp, axis=1).min(1) > 0.06)      # 四个重量拉得开，图上才分得清
            if plant.rope:
                ok &= P["lc"].min(1) > 0.13                    # 链子长一点，图上才看得见
            d = np.abs(ev["peak_tilt"].mean(1) - np.median(ev["peak_tilt"].mean(1)))
            pick = int(np.where(ok, d, np.inf).argmin())
            truth = P[pick]
        logs[name] = np.stack(L)[:, pick]
    return logs, truth


def swings(names, n, plant, dist, t0=3.0):
    """还挂着的子机最大摆角（链子绷紧时算，离地松着的头 3 s 不算）。摆过 90° 链子会松、会缠会撞，仿真里没坠毁也不能当成没事，单独数出来。"""
    out, R = [], np.array(plant.mounts)
    for pair in (False, True):
        for name in names:
            mx = np.zeros((n, 4))
            for k, s in episode(name, n, plant, dist, setup(False, pair)):
                if k == 0:
                    P = s.P.numpy()
                if k % 4 or k * plant.dt < t0:
                    continue
                S = s.S.numpy()
                q = S["q"]
                for j in range(4):
                    r = np.broadcast_to(R[j] + P[f"dr{j}"], (n, 3))
                    t = 2 * np.cross(q[:, :3], r)
                    d = S["lp"][:, j] - S["p"] - (r + q[:, 3:4] * t + np.cross(q[:, :3], t))      # 挂点指向子机
                    ln = np.linalg.norm(d, axis=1)
                    ok = (ln > 0.98 * P["lc"][:, j]) & (S["alive"] > 0) & (k < P["rel"][:, j])
                    mx[:, j] = np.maximum(mx[:, j], np.where(ok, np.degrees(np.arccos(np.clip(-d[:, 2] / ln, -1, 1))), 0.0))
            w, c = mx.max(1), s.events()["crashed"]
            out.append(dict(方法=NAMES.get(name, name), 参数=TUNED, 掉法="两个同时" if pair else "单个", 摆角中位=float(np.median(w)), 摆角99=float(np.percentile(w, 99)),
                            过90=(w > 90).mean() * 100, 坠毁=c.mean() * 100, 坠毁或过90=((w > 90) | c).mean() * 100))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    return out


def lengths(names, n, jit, Ls=(0.03, 0.05, 0.10, 0.20, 0.30, 0.50, 0.80)):
    """链子多长好飞：同一批飞机只换链长（不重调；训练范围是 5–20 cm）。没有投放指令，单个掉。"""
    out = []
    for L in Ls:
        plant, dist = scenario("C", (jit, jit), lc_lo=L, lc_hi=L, slk_hi=min(0.02, 0.3 * L))
        for name in names:
            s = run(name, n, dist, plant, setup(False, False))
            z, hit = summarize(s.events(), boot=5), identified(s, False)
            out.append(dict(方法=NAMES.get(name, name), 指令="没有", 掉法="单个", 链长cm=L * 100, 倾角=z["peak_tilt"][0], 位移cm=z["peak_dp"][0] * 100, 抖动=z["du"][0],
                            坠毁=z["crash"][0] * 100, 认出=hit[0], 误报=hit[2]))
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    return out


def retune(t0):
    """三组经典控制器各自调参：先小样本找，再大样本精调，验证变好才保存。"""
    plant, dist = scenario(SC, (0.06, 0.06))
    U = load_gains(TUNED)                                        # 起点：已有的增益
    todo = {k: (U[k], not k.endswith("无指令")) for k in ("ADRC", "ADRC+FUSE+ID@60", "ADRC+FUSE+LED@60", "ADRC+FUSE+LED@60无指令")}
    for name, (g, cmd) in todo.items():
        m = name.split("@")[0]

        def go(tab, n, seed, sid=None):
            def hide(sim):
                P = sim.P.numpy()
                P["warn"][:] = 1e9
                sim.P.assign(P)
            return cost(fly(m, tab, n, dist, plant, seed, sid=sid, edit=None if cmd else hide).events())
        best = go(g, 4096, 31337).mean()
        if name == "ADRC":                                       # 再给一个更稳的起点：软链场景里刚性调好的 ADRC 会把子机越带越晃，从那里出发找不回来
            h = dict(g, **{k: U["ADRC+FUSE+ID@60"][k] for k in METHODS[m]["keys"] if k in U["ADRC+FUSE+ID@60"]})
            v = go(h, 4096, 31337).mean()
            g, best = (h, v) if v < best else (g, best)
        for gens, pop, nsc, sig in ((12, 128, 64, 0.10), (6, 32, 384, 0.03)):
            sid = np.tile(np.arange(nsc), pop)
            h = tune_closed_loop(lambda t, s: go(t, pop * nsc, s, sid), METHODS[m]["keys"], g, gens=gens, pop=pop, nsc=nsc, elite=0.15,
                                 seed=5000 + gens, sigma=sig, verbose=False)
            v = go(h, 4096, 31337).mean()
            if v < best:
                g, best = h, v
        save_gains({name: g}, SC)
        print(name, round(float(best), 3), f"{time.time()-t0:.0f}s", flush=True)


def main():
    global SC, TUNED
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="U", choices=["U", "C"])
    ap.add_argument("--tuned", help="用哪个场景调出来的增益和网络，默认就是本场景的")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--jit", type=float, default=0.06)
    ap.add_argument("--methods", nargs="*", default=list(NAMES))
    ap.add_argument("--out", help="结果写到这个目录的 summary.csv / adapt.csv；用别的场景的增益飞时写 from_<增益来源>.csv")
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--lengths", action="store_true", help="扫链长，写 lengths.csv")
    ap.add_argument("--swing", action="store_true", help="数一数有多少架把还挂着的子机甩过 90°，写 swing_<增益来源>.csv")
    ap.add_argument("--timeline", nargs="*", help="只存全过程曲线（第一个是主角），给 plot_release_benchmark.py 画图用")
    a = ap.parse_args()
    t0 = time.time()
    SC, TUNED = a.scenario, a.tuned or a.scenario
    if a.tune:
        return retune(t0)
    plant, dist = scenario(SC, (a.jit, a.jit))

    if a.timeline:
        logs, P = timeline(a.timeline, plant, dist)
        kt = P["kT"].mean()
        R = np.array(plant.mounts) + np.stack([P[f"dr{j}"] for j in range(4)])
        np.savez(os.path.join(a.out, "timeline.npz"), dt=2 * plant.dt, names=list(logs), logs=np.stack(list(logs.values())), rel=P["rel"] * plant.dt,
                 mp=P["mp"], kt=kt, mounts=R, mb=P["mb"], cb=P["cb"], Ib=P["Ib"], climb=P["tkT"], lc=P["lc"], flz=P["flz"])
        return

    def write(rows, f):
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, f), "w", newline="", encoding="utf-8-sig") as h:
                w = csv.DictWriter(h, rows[0].keys())
                w.writeheader()
                w.writerows([{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])

    if a.lengths:
        return write(lengths([m for m in a.methods if m != "ADRC+FUSE+ID@60"], a.n, a.jit), "lengths.csv")
    if a.swing:
        return write(swings(a.methods, a.n, plant, dist), f"swing_{TUNED}.csv")
    rows = adapt(a.n, plant, dist)
    if TUNED == SC:
        write(rows, "adapt.csv")
    for r in rows[4::10]:
        print({k: round(v, 3) for k, v in r.items()}, flush=True)
    if a.adapt:
        return
    out = []
    for name in a.methods:
        if name.endswith(".pt") and not os.path.isfile(weights(name)):
            continue
        for cmd in (True, False):
            for pair in (False, True):
                s = run(name, a.n, dist, plant, setup(cmd, pair))
                ev = s.events()
                if pair:                                   # 两个同时掉只算两次事件：每一对都落在同一时刻，留后登记的那次
                    ev = dict(ev, **{k: v[:, 1::2] for k, v in ev.items() if v.ndim == 2 and v.shape[1] == 4})
                z = summarize(ev)
                hit = identified(s, pair) if "FUSE" in name or name.endswith(".pt") else (np.nan,) * 3
                out.append(dict(方法=NAMES.get(name, name), 指令="有" if cmd else "没有", 掉法="两个同时" if pair else "单个",
                                倾角=z["peak_tilt"][0], 倾角低=z["peak_tilt"][1], 倾角高=z["peak_tilt"][2], 倾角95=float(np.percentile(ev["peak_tilt"], 95)),
                                位移cm=z["peak_dp"][0] * 100, 位移低=z["peak_dp"][1] * 100, 位移高=z["peak_dp"][2] * 100, 抖动=z["du"][0], 坠毁=z["crash"][0] * 100,
                                认出=hit[0], 认出用时ms=hit[1] * 1000, 误报=hit[2]))
                r = out[-1]
                print(f"[{time.time()-t0:3.0f}s] {r['方法']}  指令{r['指令']}  {r['掉法']}  倾角 {r['倾角']:.2f}°  位移 {r['位移cm']:.2f} cm  抖动 {r['抖动']:.3f}  坠毁 {r['坠毁']:.2f}%"
                      f"  认出 {r['认出']*100:.0f}%  用时 {r['认出用时ms']:.0f} ms  误报 {r['误报']*100:.2f}%", flush=True)
    write(out, "summary.csv" if TUNED == SC else f"from_{TUNED}.csv")


if __name__ == "__main__":
    main()
