"""训练带预警的学习型扩张状态观测器（PL-ESO），并和反馈增益联合调参。

流程（重复 rounds 轮）：网络自己闭环飞 → 监督学习总扰动 → 固定网络、用和基线相同的代价搜索增益。
用法：python experiments/payload_compensation/train_pleso.py --scenario B --out payload_release/weights/pleso_B.pt   （单卡约 10 分钟）
消融：--no-preview（收不到释放指令） --no-prior（不加物理先验） --no-eso（去掉 ESO 兜底） --imu-label（标签只用带噪 IMU）
起飞自适应：--scenario U --led --nowarn 0.5 --pair 0.3（没见过的飞机挂着没见过的重物起飞；一半飞机收不到释放指令，三成两个同时掉）
软链：--scenario C，其余同上（载荷换成用软链挂着的子无人机）
      --hist 1（没有历史） --fixed-gains（沿用 ADRC 的增益，只换掉观测器） --no-id（不用在线辨识修正模型）
精调：--refine 权重.pt 只做大样本增益精调（小样本看不到千分之几的失稳）；再加 --gp 则同时接入在线 GP（边飞航线边投放用）。
续训：--init 权重.pt 从已有网络和增益出发再跑几轮（接入 GP 或改了增益项以后，让网络见到新的闭环数据）。
"""
import argparse
import dataclasses
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402

from payload_release import nneso  # noqa: E402
from payload_release.core import summarize  # noqa: E402
from payload_release.scenarios import MASS, scenario  # noqa: E402
from payload_release.tune import cost, load_gains, tune_closed_loop  # noqa: E402

KEYS = ["kp_xy", "kp_z", "kv_xy", "kv_z", "kr", "kw", "m_scale", "i_scale", "wo_v", "wo_z", "wo_w", "ff_over", "ff_prev",
        "ad_tau", "ad_i", "ad_m", "ad_b"]


GP_KEYS = ["gp_lead", "wo_gp"]


def searched_keys(args):
    """这份权重训练时搜索过的增益。"""
    keys = list(KEYS)
    if args.get("no_eso"):
        keys = [k for k in keys if k not in ("wo_v", "wo_z", "wo_w")]
    if args.get("no_id"):
        keys = [k for k in keys if not k.startswith("ad_")]
    if args.get("led"):
        keys = [k for k in keys if k != "ad_i"] + ["ad_l"]
    return ["ff_over", "ff_prev"] if args.get("fixed_gains") else keys


def refine(a, plant, dist, t0, pop=32, nsc=256):
    """大样本精调：每个候选 256 个场景。在 4096 架新飞机上比较前后，变好才保存。"""
    net, ex = nneso.load(a.refine)
    ex.setdefault("args", {})
    ex["gp"] = bool(a.gp or ex.get("gp", False))
    keys = searched_keys(ex["args"]) + (GP_KEYS if ex["gp"] else [])
    sid = torch.arange(nsc, device="cuda", dtype=torch.int32).repeat(pop)
    nw = dict(nowarn=ex["args"].get("nowarn", 0.0), pair=ex["args"].get("pair", 0.0))
    rc, rv = nneso.rig_for(net, ex, pop * nsc, plant, dist, **nw), nneso.rig_for(net, ex, 4096, plant, dist, **nw)

    def fly(table, seed):
        rc.set_gains(table)
        return cost(nneso.rollout(net, rc, dist, sid=sid, seed=seed))

    def check(g):
        rv.set_gains(g)
        e = nneso.rollout(net, rv, dist, seed=31337)
        z = summarize(e, boot=5)
        return dict(J=float(cost(e).mean()), tilt=z["peak_tilt"][0], dp=z["peak_dp"][0], rms=z["rms_p"][0], du=z["du"][0], crash=z["crash"][0])

    g0 = dict(ex["gains"])
    g0.setdefault("gp_lead", 25.0)
    r0 = check(g0)
    g = g0
    if a.gp:                                                    # 刚接上 GP，先用小样本、大步长找一遍
        g = tune_closed_loop(lambda t, s: fly(t, s), keys, g, gens=10, pop=pop * 4, nsc=nsc // 4, elite=0.15, seed=8000, sigma=0.06, verbose=False)
    g = tune_closed_loop(fly, keys, g, gens=10, pop=pop, nsc=nsc, elite=0.2, seed=9000 + 10000 * a.seed, sigma=0.03, verbose=False)
    r = check(g)
    show = lambda q: {k: round(v, 4) for k, v in q.items()}
    print("精调前", show(r0), "→ 后", show(r), {k: round(g[k], 2) for k in keys}, f"{time.time()-t0:.0f}s", flush=True)
    ex["gains"] = g if r["J"] < r0["J"] else g0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    nneso.save(net, a.out, **ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="B", choices=["A", "B", "T", "U", "C"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--refine", help="从已有权重出发，只精调增益")
    ap.add_argument("--init", help="从已有权重出发继续训练")
    ap.add_argument("--gp", action="store_true", help="接入在线 GP")
    ap.add_argument("--updates", type=int, nargs="*", default=[6000, 3000, 3000], help="每轮的梯度更新次数")
    ap.add_argument("--gens", type=int, nargs="*", default=[10, 12, 8], help="每轮增益搜索的代数")
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hist", type=int, default=nneso.HIST)
    ap.add_argument("--hidden", type=int, nargs="*", default=[256, 128])
    ap.add_argument("--gain-rand", type=float, default=0.10)
    ap.add_argument("--kick", type=float, nargs=2, default=[0.002, 4.0], help="训练时的转速冲击：每拍概率、大小 rad/s")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--no-eso", action="store_true")
    ap.add_argument("--imu-label", action="store_true")
    ap.add_argument("--fixed-gains", action="store_true")
    ap.add_argument("--no-id", action="store_true", help="模型不用在线辨识结果修正（网络仍看得到辨识量）")
    ap.add_argument("--ideal", action="store_true", help="关闭非理想分离")
    ap.add_argument("--led", action="store_true", help="用载荷账本：起飞后自己称重、不靠指令认出哪几个掉了、惯量当拍换")
    ap.add_argument("--nowarn", type=float, default=0.0, help="训练 / 调参时收不到释放指令的飞机比例（测试时两种情况都要会）")
    ap.add_argument("--pair", type=float, default=0.0, help="训练 / 调参时两个载荷同时掉的飞机比例")
    ap.add_argument("--rpm", action="store_true", help="电机转速有回传，用实测转速代替电机模型")
    a = ap.parse_args()
    t0 = time.time()
    plant, d_eval = scenario(a.scenario, ideal=a.ideal)
    _, d_train = scenario(a.scenario, train=True, ideal=a.ideal)
    p_train = dataclasses.replace(plant, imu_label=int(a.imu_label))
    keys, prev = list(KEYS), not a.no_preview
    if a.refine:
        return refine(a, plant, d_eval, t0)
    g = dict(load_gains(a.scenario)["ADRC+ID" if a.scenario == "T" else "ADRC"])
    g.update(ff_over=0.6, ff_prev=1.0, rpm=float(a.rpm))
    if a.led:
        g.update(led=1.0, ad_l=0.5)
        keys = [k for k in keys if k != "ad_i"] + ["ad_l"]
    if a.scenario == "T":                                       # 网络刚接上时输出还抖，先把放大抖动的两处调轻，否则增益搜索会把网络关小、停在普通 ADRC 附近
        g.update(kr=g["kr"] / 2, kw=g["kw"] / 2, ff_over=0.2)
    if a.no_eso:
        g.update(wo_v=0.05, wo_z=0.05, wo_w=0.05)
        keys = [k for k in keys if k not in ("wo_v", "wo_z", "wo_w")]
    if a.no_id:
        keys = [k for k in keys if not k.startswith("ad_")]
    if a.fixed_gains:
        keys = ["ff_over", "ff_prev"]
    net = None
    if a.init:
        net, ex = nneso.load(a.init)
        g = dict(g, **ex["gains"])
    if a.no_id:                                                 # 续训时把原权重里的辨识系数也关掉
        g.update(ad_tau=0.0, ad_i=0.0, ad_m=0.0, ad_b=0.0)
    if a.gp:
        keys += GP_KEYS
    rig_kw = dict(hist=a.hist, preview=prev, track=a.scenario == "T", gp=a.gp, nowarn=a.nowarn, pair=a.pair)
    er = nneso.Rig(1024, g, plant, d_eval, **rig_kw)

    def evaluate(net, seed=555):
        er.set_gains(g)
        e = nneso.rollout(net, er, d_eval, seed=seed)
        z, P = summarize(e, boot=5), er.sim.P.numpy()
        m = np.take_along_axis(P["mp"], np.argsort(P["rel"], 1), 1)
        return dict(J=float(cost(e).mean()), tilt=z["peak_tilt"][0], heavy=float(e["peak_tilt"][m > 0.75 * MASS[a.scenario]].mean()),
                    dp=z["peak_dp"][0], rms=z["rms_p"][0], du=z["du"][0], crash=z["crash"][0])

    pop, nsc = a.pop, 64
    rc = nneso.Rig(pop * nsc, g, plant, d_eval, **rig_kw)
    sid = torch.arange(nsc, device="cuda", dtype=torch.int32).repeat(pop)

    def fly(table, seed):
        rc.set_gains(table)
        return cost(nneso.rollout(net, rc, d_eval, sid=sid, seed=seed))

    for c, n_up in enumerate(a.updates):
        rig = nneso.Rig(a.n, g, p_train, d_train, seed=1 + c + 100 * a.seed, gain_rand=a.gain_rand, kick=tuple(a.kick), **rig_kw)
        net, _ = nneso.fit(rig, updates=n_up, net=net, lr=2e-3 if net is None else 1e-3, evaluate=evaluate, eval_every=3000,
                           seed=c + 100 * a.seed, hidden=tuple(a.hidden), prior=not a.no_prior)
        del rig
        if a.gens[c] > 0:
            g = tune_closed_loop(fly, keys, g, gens=a.gens[c], pop=pop, nsc=nsc, elite=0.15, seed=7000 + 100 * c + 10000 * a.seed,
                                 sigma=(0.12, 0.08, 0.05)[min(c, 2)], verbose=False)
            r = evaluate(net, 777)
            print("增益", {k: round(g[k], 2) for k in keys}, {k: round(v, 4) for k, v in r.items()}, f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    nneso.save(net, a.out, gains=g, args=vars(a), gp=a.gp)
    print("留出场景：", {k: round(v, 4) for k, v in evaluate(net, 777).items()}, f"总用时 {time.time()-t0:.0f}s，已写 {a.out}")


if __name__ == "__main__":
    main()
