"""基线控制器统一调参（同场景、同预算、同代价、同电机抖动上限）。结果写到 payload_release/gains/<场景>.json。

反馈型（PD / PID / L1 / ADRC / INDI）与抖动无关，每个场景调一组；
前馈型（按标称延迟定时 FF、检测触发 DET、融合 FUSE、已知真实质量与时刻 Oracle）按抖动等级各调一组；
+ID 表示控制器模型用在线辨识出的电机滞后 / 控制效能 / 总质量修正。组合方法从它的特例热启动，避免因搜索失败而吃亏。
航线场景 T 从悬停增益热启动；MPC 开头和 +GP 结尾的方法要逐拍闭环，较慢（每种约 5 分钟），搜索预算与其他方法相近。
用法：python experiments/payload_compensation/tune_release_baselines.py --scenario B        （单卡约 20 分钟）
      python experiments/payload_compensation/tune_release_baselines.py --scenario B --mpc  （预演层对照）
      python experiments/payload_compensation/tune_release_baselines.py --scenario T        （要先有 B 的增益和预演层增益）
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from payload_release.scenarios import JITTERS, scenario  # noqa: E402
from payload_release.tune import cost, fly, load_gains, save_gains, tune, tune_fly, validate  # noqa: E402

FEEDBACK = ["PD", "PID", "L1", "ADRC", "INDI"]
ADAPTIVE = ["ADRC+ID", "INDI+ID"]                      # 从对应的普通版本热启动
PREVIEW = ["ADRC+FF", "ADRC+DET", "Oracle"]
FUSED = ["ADRC+FUSE", "ADRC+FUSE+ID"]                  # 分别从定时版和检测版热启动
RPM = ["INDI+RPM", "ADRC+FUSE+RPM"]                    # 电机转速有回传时的对照（--rpm 才调）
MPC = ["MPC+ID", "MPC+FUSE+ID"]                        # 预演层对照（--mpc 才调）
TRACK = ["ADRC+ID", "INDI+ID", "ADRC+FUSE+ID"]         # 航线场景：整批仿真的方法
TRACK_FLY = ["ADRC+FUSE+ID+GP", "MPC+ID", "MPC+ID+GP", "MPC+FUSE+ID", "MPC+FUSE+ID+GP"]      # 航线场景：逐拍闭环的方法
ID0 = dict(ad_tau=0.4, ad_i=0.3, ad_m=0.3)
TR0 = dict(m_scale=1.4, ad_m=0.9, wo_v=6.0)            # 飞航线时模型质量要准、位置观测器要快，从这里起步


def tune_steps(names, start, tag, scene, jit, t0):
    """逐拍闭环的方法：一个一个调，调完就存。"""
    plant, dist = scenario(scene, (jit, jit))
    for m in names:
        g = tune_fly(m, start(m), dist, plant)
        save_gains({m + (tag if "FUSE" in m else ""): g}, scene)
        print(m, round(float(cost(fly(m, g, 4096, dist, plant, 31337).events()).mean()), 3), f"{time.time()-t0:.0f}s", flush=True)


def tune_track(a, jit, t0):
    plant, dist = scenario("T", (jit, jit))
    B, tag = load_gains("B"), f"@{round(jit * 1000)}"
    old = load_gains("T") if a.warm else {}
    names = [m for m in TRACK if not a.only or m in a.only]
    if names:
        ini = {m: [old.get(m) or dict(B[m + (tag if "FUSE" in m else "")], **TR0)] for m in names}
        g = tune(names, gens=30, pop=160, nsc=64, restarts=1, verbose=False, dist=dist, plant=plant, inits=ini, refine=12)
        save_gains(g, "T")
        print({k: round(v, 3) for k, v in validate(names, g, dist, plant).items()}, f"{time.time()-t0:.0f}s", flush=True)

    def start(m):                                      # 带 GP 的从不带 GP 的热启动，预演层从悬停增益热启动
        T = load_gains("T")
        if m in old:
            return old[m]
        return T[m[:-3]] if m.endswith("+GP") else dict(B[m + (tag if "FUSE" in m else "")], **TR0)
    tune_steps([m for m in TRACK_FLY if not a.only or m in a.only], start, "", "T", jit, t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="B", choices=["A", "B", "T"])
    ap.add_argument("--gens", type=int, default=50)
    ap.add_argument("--jit", type=float, nargs="*", help="默认：A、B 五个抖动等级，T 只调 ±60 ms")
    ap.add_argument("--mpc", action="store_true", help="只调预演层对照（悬停）")
    ap.add_argument("--warm", action="store_true", help="从已保存的增益出发再搜一遍（改了控制器结构或搜索范围之后用）")
    ap.add_argument("--only", nargs="*", help="只调列出的方法")
    ap.add_argument("--rpm", action="store_true", help="只调电机转速有回传的两个对照（抖动取 --jit 的第一个）")
    ap.add_argument("--refine-only", action="store_true", help="从已保存的增益出发，只做最后的大样本精调")
    a = ap.parse_args()
    t0 = time.time()
    a.jit = a.jit or ([0.06] if a.scenario == "T" or a.mpc else list(JITTERS))
    if a.scenario == "T":
        return tune_track(a, a.jit[0], t0)
    if a.mpc:
        tag = f"@{round(a.jit[0] * 1000)}"
        old = load_gains(a.scenario) if a.warm else {}
        return tune_steps(MPC, lambda m: old.get(m + (tag if "FUSE" in m else ""), ID0), tag, a.scenario, a.jit[0], t0)

    def go(names, dist, plant, tag="", inits=None):
        names = [m for m in names if not a.only or m in a.only]
        if not names:
            return
        if a.refine_only or a.warm:
            G0 = load_gains(a.scenario)
            inits = {m: [G0[m + tag]] for m in names}
        g = tune(names, gens=30 if a.warm else a.gens, pop=192, nsc=64, restarts=0 if a.refine_only else 1 if a.warm else 2,
                 verbose=False, dist=dist, plant=plant, inits=inits)
        save_gains({k + tag: v for k, v in g.items()}, a.scenario)
        print(tag or "反馈型", {k: round(v, 3) for k, v in validate(names, g, dist, plant).items()}, f"{time.time()-t0:.0f}s", flush=True)

    if a.rpm:
        J = a.jit[0]
        plant, dist = scenario(a.scenario, (J, J))
        tag, G = f"@{round(J * 1000)}", load_gains(a.scenario)
        go(RPM[:1], dist, plant, "", {RPM[0]: [dict(G["INDI+ID"], fc_rot=8.0)]})
        go(RPM[1:], dist, plant, tag, {RPM[1]: [G["ADRC+FUSE+ID" + tag]]})
        return
    plant, dist = scenario(a.scenario, (0.1, 0.1))
    go(FEEDBACK, dist, plant)
    if not a.only or set(ADAPTIVE) & set(a.only):
        G = load_gains(a.scenario)
        go(ADAPTIVE, dist, plant, inits={m: [dict(G[m[:4]], **ID0)] for m in ADAPTIVE})
    for J in a.jit:
        plant, dist = scenario(a.scenario, (J, J))
        tag = f"@{round(J * 1000)}"
        go(PREVIEW, dist, plant, tag)
        if not a.only or set(FUSED) & set(a.only):
            G = load_gains(a.scenario)
            w = [dict(G["ADRC+FF" + tag], ff_prior=1.0, ff_thr=20.0), dict(G["ADRC+DET" + tag], ff_prior=0.1, ff_lead=1.0)]
            go(FUSED, dist, plant, tag, {"ADRC+FUSE": w, "ADRC+FUSE+ID": [dict(x, **ID0) for x in w]})


if __name__ == "__main__":
    main()
