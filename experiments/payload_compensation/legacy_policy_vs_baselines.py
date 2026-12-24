"""旧环境同场诊断：旧 Teacher / Student 与 PD、L1、ADRC、INDI 在旧 AerialGym 任务里逐架配对比较。

一个 Isaac Gym 进程里同时放所有方法，每种 nsc 架；同编号的飞机载荷质量、释放时序、随机扰动完全相同。
“T+解析推力 / T+解析力矩”把旧 Teacher 的某个通道换成解析教师的精确值，用来定位误差来自哪个通道。
用法：python experiments/payload_compensation/legacy_policy_vs_baselines.py --nsc 48 --out runs/release_benchmark/legacy.csv
"""
import isaacgym  # noqa: F401  必须最先导入
import argparse
import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
os.chdir(REPO)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import experiments.payload_compensation.run_reviewer_eval as rev  # noqa: E402
from aerial_gym.registry.controller_registry import controller_registry  # noqa: E402
from aerial_gym.rl_training.common.payload_env_factory import create_payload_teacher_task  # noqa: E402
from aerial_gym.utils.math import quat_axis, quat_rotate_inverse  # noqa: E402
from experiments.payload_compensation.defaults import (DEFAULT_STUDENT_CHECKPOINT, DEFAULT_TEACHER_CHECKPOINT,  # noqa: E402
                                                       DEFAULT_TEACHER_CONFIG)
from payload_release.core import FF_EXT, GI, Plant  # noqa: E402
from payload_release.isaac import AerialGymLaw  # noqa: E402
from payload_release.tune import DEFAULT, METHODS, load_gains  # noqa: E402

TUNED = ["PD", "PID", "L1", "ADRC", "INDI", "ADRC+DET"]
OLD = ["旧PD底座", "旧Teacher", "旧Student", "解析教师", "T+解析推力", "T+解析力矩", "仓库L1"]
LIM = dict(tilt=25.0, dp=2.0)          # 旧任务的坠毁阈值，坠毁事件按它封顶


def simulate(nsc, seed=2026, warm=200, T=1500, dev="cuda:0"):
    names = OLD + ["调好的" + a for a in TUNED]
    M, N = len(names), len(names) * nsc
    rows = {a: torch.arange(i * nsc, (i + 1) * nsc, device=dev) for i, a in enumerate(names)}
    task = create_payload_teacher_task(num_envs=N, headless=True, device=dev, seed=42,
                                       config_overrides={"episode_len_steps": 10 ** 6})
    pm, robot = task.payload_manager, task.sim_env.robot_manager.robot
    gd = task.sim_env.IGE_env.global_tensor_dict
    # ---- 成对场景 ----
    rng = np.random.default_rng(seed)
    mass, start = rng.uniform(0.0, 0.3, nsc), rng.integers(250, 351, nsc)
    itv, warn = rng.integers(300, 351, (nsc, 3)), rng.integers(30, 71, nsc)
    order = np.stack([rng.permutation(4) for _ in range(nsc)])
    tile = lambda a: torch.as_tensor(np.tile(a, (M,) + (1,) * (a.ndim - 1)), device=dev)
    task.reset()
    pm.payload_mass_per_env[:] = tile(mass).float()
    pm.next_release_step[:] = tile(start).long()
    pm.release_orders[:] = tile(order).long()
    pm.warning_steps_per_env[:] = tile(warn).long()
    pm.release_cursor[:] = 0
    pm._update_mass_properties(torch.arange(N, device=dev))
    release = pm._release_payload

    def paired_release(env_id):
        release(env_id)
        c = int(pm.release_cursor[env_id])
        if 1 <= c <= 3:
            pm.next_release_step[env_id] = int(itv[env_id % nsc, c - 1])

    pm._release_payload = paired_release
    gen = torch.Generator(device=dev)
    gen.manual_seed(7)
    lim, prob = robot.max_force_and_torque_disturbance[0], robot.cfg.disturbance.prob_apply_disturbance

    def paired_disturbance():
        occ = (torch.rand(nsc, 1, device=dev, generator=gen) < prob).float()
        d = ((torch.rand(nsc, 6, device=dev, generator=gen) * 2 - 1) * lim * occ).repeat(M, 1)
        robot.robot_force_tensors[:, 0, :] += d[:, :3]
        robot.robot_torque_tensors[:, 0, :] += d[:, 3:]

    robot.apply_disturbance = paired_disturbance
    # ---- 控制器路由 ----
    l1, _ = controller_registry.make_controller("l1_position_control_with_compensation", N, dev)
    l1.init_tensors(gd)
    mr = torch.cat([rows["调好的" + a] for a in TUNED])
    law = AerialGymLaw(mr.numel(), Plant(dt=0.01, delay=0, tmax=40.0, td_nom=50.0))
    G = load_gains("legacy")
    for arr, f in ((law.ctype, lambda a: METHODS[a]["ctype"]), (law.ffsrc, lambda a: METHODS[a].get("ff", FF_EXT))):
        wp.to_torch(arr)[:] = torch.as_tensor(np.repeat([f(a) for a in TUNED], nsc), device=dev, dtype=torch.int32)
    g = wp.to_torch(law.G)
    for k in DEFAULT:
        g[:, GI[k]] = torch.as_tensor(np.repeat([G[a].get(k, DEFAULT[k]) for a in TUNED], nsc), device=dev, dtype=torch.float32)
    base, ix = robot.controller, torch.arange(mr.numel(), device=dev)

    class Router:
        def __getattr__(self, n):
            return getattr(base, n)

        def __call__(self, a):
            w = base.update(a).clone()
            w[rows["仓库L1"]] = l1.update(a)[rows["仓库L1"]]
            nx = pm.release_orders[mr, pm.release_cursor[mr].clamp(max=3)]
            new = pm.release_warning_flag[mr] & (law.warn[ix, nx] > 1e8)
            law.warn[ix[new], nx[new]] = law.k[ix[new]]
            q = gd["robot_orientation"][mr]
            w[mr] = law.update(gd["robot_position"][mr], gd["robot_linvel"][mr], q, gd["robot_body_angvel"][mr],
                               lambda x: quat_rotate_inverse(q, x))
            return w

    robot.controller = Router()
    residual = task._update_teacher_residual

    def patched_residual():
        residual()
        ana = task.teacher_residual
        task.actions[rows["解析教师"]] = ana[rows["解析教师"]]
        task.actions[rows["T+解析推力"], 0] = ana[rows["T+解析推力"], 0]
        task.actions[rows["T+解析力矩"], 1:3] = ana[rows["T+解析力矩"], 1:3]

    task._update_teacher_residual = patched_residual
    d = torch.device(dev)
    teacher = rev.TeacherCheckpointController(DEFAULT_TEACHER_CHECKPOINT, DEFAULT_TEACHER_CONFIG, N, d)
    teacher.bind_task(task)
    student = rev.StudentDeployController(DEFAULT_TEACHER_CHECKPOINT, DEFAULT_TEACHER_CONFIG, DEFAULT_STUDENT_CHECKPOINT, N, d)
    student.bind_task(task)
    student.warmup(task)
    tr, sr = torch.cat([rows[a] for a in ("旧Teacher", "T+解析推力", "T+解析力矩")]), rows["旧Student"]
    P, Z, REL, AE = [], [], [], []
    dead, deadk = torch.zeros(N, dtype=torch.bool, device=dev), torch.full((N,), 10 ** 6, device=dev)
    with torch.no_grad():
        for t in range(-warm, T):
            if t <= 0:
                pm.step_counter[:] = 0                     # 预热段不计入释放时序
            if t == 0:
                dead[:] = False
            act = torch.zeros(N, 3, device=dev)
            act[tr] = teacher.act(task)[0][tr]
            act[sr] = student.act(task)[0][sr]
            raw = act.clone()
            _, _, term, _, _ = task.step(act)
            done = term.bool()
            deadk[done & ~dead] = t
            dead |= done
            if t >= 0:
                P.append(gd["robot_position"].clone())
                Z.append(quat_axis(gd["robot_orientation"], 2).clone())
                REL.append(pm.just_released_flag.clone())
                AE.append((raw - task.teacher_residual).clone())
            i = done.nonzero().squeeze(-1)
            if i.numel():
                teacher.on_done(i)
                student.on_done(i)
    P, Z, REL, AE = (torch.stack(x).cpu().numpy() for x in (P, Z, REL, AE))
    return dict(P=P.astype(np.float32), Z=Z.astype(np.float32), REL=REL, AE=AE.astype(np.float32), deadk=deadk.cpu().numpy(),
                names=np.array(names), nsc=nsc, mass=mass)


def table(z, W=200):
    """逐架、逐次释放的指标；坠毁按旧阈值封顶。"""
    P, REL, dk, names, nsc = z["P"], z["REL"], z["deadk"], list(z["names"]), int(z["nsc"])
    T = REL.shape[0]
    tilt = np.degrees(np.arccos(np.clip(z["Z"][:, :, 2], -1, 1)))
    err = np.linalg.norm(P, axis=2)
    out = {}
    for m, a in enumerate(names):
        r = np.full((nsc, 4, 4), np.nan)                    # 倾角峰值, 位移峰值, 释放前静差, 释放前倾角
        for s in range(nsc):
            i = m * nsc + s
            ks = np.where(REL[:, i])[0][:4]
            for j in range(4):
                if j >= len(ks) or dk[i] < ks[j] + W:
                    r[s, j, :2] = LIM["tilt"], LIM["dp"]
                    continue
                k = ks[j]
                sl = slice(k, min(k + W, T))
                r[s, j] = (tilt[sl, i].max(), np.linalg.norm(P[sl, i] - P[k - 1, i], axis=1).max(), err[k - 25:k, i].mean(),
                           tilt[k - 25:k, i].mean())
        out[a] = dict(r=r, crash=float((dk[m * nsc:(m + 1) * nsc] < T).mean()))
    return out


def show(z):
    t = table(z)
    print(f"旧环境同场对比：每种方法 {int(z['nsc'])} 架 × 4 次释放，逐架配对")
    print(f"{'方法':14s} {'坠毁%':>6s} {'倾角峰值°':>8s} {'位移峰值cm':>9s} {'释放前静差cm':>10s} {'释放前倾角°':>9s}")
    for a, v in t.items():
        r = v["r"]
        print(f"{a:14s} {v['crash']*100:6.1f} {r[..., 0].mean():8.2f} {r[..., 1].mean()*100:9.2f} {np.nanmean(r[..., 2])*100:10.2f} {np.nanmean(r[..., 3]):9.2f}")
    names, nsc, dk = list(z["names"]), int(z["nsc"]), z["deadk"]
    for a in ("旧Teacher", "旧Student"):
        m = names.index(a)
        e = z["AE"][:, m * nsc:(m + 1) * nsc] * np.array([20.0, 12.0, 12.0])
        ok = np.arange(e.shape[0])[:, None] < dk[None, m * nsc:(m + 1) * nsc]
        print(f"{a} 输出相对解析教师的误差：推力 RMS {np.sqrt((e[..., 0][ok]**2).mean()):.2f} N，力矩 RMS {np.sqrt((e[..., 1:][ok]**2).mean()):.3f} N·m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsc", type=int, default=48)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    z = simulate(a.nsc)
    show(z)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["name", "tilt", "dp_cm", "static_cm", "static_tilt", "crash", "n"])
            for k, v in table(z).items():
                r = v["r"]
                w.writerow([k, r[..., 0].mean(), r[..., 1].mean() * 100, np.nanmean(r[..., 2]) * 100, np.nanmean(r[..., 3]),
                            v["crash"] * 100, int(z["nsc"])])
        np.savez_compressed(os.path.splitext(a.out)[0] + "_raw.npz", **z)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
