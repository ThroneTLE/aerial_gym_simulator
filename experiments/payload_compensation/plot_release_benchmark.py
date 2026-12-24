"""把 runs/release_benchmark/ 下的评估结果画成图（中文标注，统一版式）。只读已有结果，不重新仿真。

用法：python experiments/payload_compensation/plot_release_benchmark.py --data runs/release_benchmark --out payload_release/figures
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, SUB, GRID, QUIET = "#191919", "#666666", "#e6e6e6", "#b9bdc4"
# 颜色跟着方法走，所有图一致
COL = {"PL-ESO": "#257de0", "ADRC": "#f47230", "INDI": "#00b894", "INDI+ID": "#00b894", "ADRC+FUSE+ID": "#f2a600", "旧": "#ee7fac"}
NAME = {"PL-ESO": "学习型 ESO（新方案）", "ADRC": "ADRC", "INDI": "INDI", "INDI+ID": "INDI + 在线辨识", "ADRC+FUSE+ID": "最强经典组合",
        "ADRC+FF": "ADRC + 定时前馈", "ADRC+DET": "ADRC + 检测前馈", "Oracle": "ADRC + 已知质量与时刻"}


def style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    f = [n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "SimHei") if n in have]
    plt.rcParams.update({"font.sans-serif": f + ["DejaVu Sans"], "font.family": "sans-serif", "axes.unicode_minus": False,
                         "font.size": 11, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": SUB, "text.color": INK,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "figure.facecolor": "white", "savefig.dpi": 160, "lines.linewidth": 2, "lines.solid_capstyle": "round"})


def head(fig, title, sub, top=0.86):
    fig.text(0.03, 0.965, title, fontsize=16, fontweight="bold", va="top")
    fig.text(0.03, 0.965 - 0.40 / fig.get_figheight(), sub, fontsize=11, color=SUB, va="top")
    fig.subplots_adjust(top=top)


def foot(fig, s):
    fig.text(0.03, 0.015, s, fontsize=9, color=SUB, va="bottom")


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return [{k: (float(v) if k not in ("scenario", "method", "case", "name", "方法", "指令", "掉法") and v != "" else v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def hbar(ax, labels, vals, colors, fmt="{:.2f}", xmax=None):
    """横条图。比 xmax 还长的条截断，数值写在条里。"""
    y = np.arange(len(vals))[::-1]
    xmax = xmax or max(vals) * 1.18
    for yy, v, c in zip(y, vals, colors):
        if v > xmax:
            ax.barh(yy, xmax, height=0.52, color=c, linewidth=0)
            ax.text(0.985 * xmax, yy, fmt.format(v) + "（超出范围）", ha="right", va="center", color="white", fontsize=11)
            continue
        r = min(0.012 * xmax, v / 2)
        ax.barh(yy, v - r, height=0.52, color=c, linewidth=0)
        ax.add_patch(FancyBboxPatch((max(v - 2 * r, 0), yy - 0.26), min(2 * r, v), 0.52, boxstyle=f"round,pad=0,rounding_size={r}",
                                    mutation_aspect=0.52 / (0.05 * xmax), color=c, linewidth=0))
        ax.text(v + 0.015 * xmax, yy, fmt.format(v), va="center", fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=INK)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.spines["left"].set_color("#cfcfcf")


# ---------------------------------------------------------------- 0 一页看懂
def fig_overview(d, out):
    """三栏同一版式：旧策略为什么弱 / 悬停投放 / 边飞边投。只比倾角峰值，粉 = 旧方法，蓝 = 新方案，灰 = 其他。"""
    leg = {r["name"]: r["tilt"] for r in rows(os.path.join(d, "legacy.csv"))}
    hov = {r["method"]: r["peak_tilt"] for r in rows(os.path.join(d, "B", "summary.csv")) if r["jitter_ms"] == 60.0}
    trk = {r["method"]: r["tilt_ok"] for r in rows(os.path.join(d, "T", "track.csv")) if r["case"] == "标准"}
    col = [("① 旧策略弱在力矩不准", "旧环境（电机 40 N、无噪声）",
            [("旧 Student", leg["旧Student"], COL["旧"]), ("旧 Teacher", leg["旧Teacher"], COL["旧"]), ("只把 PD 调好", leg["调好的PD"], QUIET),
             ("ADRC", leg["调好的ADRC"], QUIET), ("INDI", leg["调好的INDI"], QUIET), ("旧 Teacher\n换成精确力矩", leg["T+解析力矩"], COL["PL-ESO"])]),
           ("② 悬停投放：新方案最稳", "新环境（电机 15 N、有噪声和延迟）",
            [("PID", hov["PID"], QUIET), ("ADRC", hov["ADRC"], QUIET), ("INDI", hov["INDI"], QUIET), ("ADRC + 在线辨识", hov["ADRC+ID"], QUIET),
             ("最强经典组合", hov["ADRC+FUSE+ID"], QUIET), ("预告网络 + ESO", hov["PL-ESO"], COL["PL-ESO"])]),
           ("③ 边飞边投：融入获奖论文的思路", "新环境，8 字航线，最快约 2.5 m/s",
            [("ADRC + 在线辨识", trk["ADRC+ID"], QUIET), ("INDI + 在线辨识", trk["INDI+ID"], QUIET), ("预告网络 + ESO", trk["PL-ESO"], QUIET),
             ("获奖论文结构\nGP+MPC+观测器", trk["MPC+ID+GP"], QUIET), ("最强经典组合\n+ GP", trk["ADRC+FUSE+ID+GP"], QUIET), ("融合方案\n网络+GP+ESO", trk["PL-ESO+GP"], COL["PL-ESO"])])]
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 5.6))
    for a, (t, s, v) in zip(ax, col):
        hbar(a, [x[0] for x in v], [x[1] for x in v], [x[2] for x in v])
        a.set_title(t, loc="left", fontsize=13, fontweight="bold", pad=26, x=-0.295)
        a.text(-0.295, 1.03, s, transform=a.transAxes, fontsize=10.5, color=SUB)
        a.set_xlabel("放下载荷后的倾角峰值 / °（越小越稳）")
    head(fig, "一页看懂：旧策略为什么弱，新方案好在哪", "粉色 = 旧方法，蓝色 = 修正后 / 新方案，灰色 = 经典控制器和对照组", 0.74)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, wspace=0.52)
    foot(fig, "三栏的飞机和条件不同，只能在栏内比较。全部是仿真；同一栏内所有方法飞同一批场景，都单独调过参（旧策略用它自己训练好的权重）。")
    fig.savefig(os.path.join(out, "fig0_一页看懂.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 1 旧策略差在哪
def fig_diagnosis(d, out):
    z = rows(os.path.join(d, "legacy.csv"))
    pick = [("旧PD底座", "旧 PD 底座"), ("旧Student", "旧 Student（部署用）"), ("旧Teacher", "旧 Teacher（看真实载荷）"),
            ("T+解析推力", "旧 Teacher，推力换成精确值"), ("T+解析力矩", "旧 Teacher，力矩换成精确值"),
            ("调好的PD", "只把 PD 增益调好"), ("调好的ADRC", "ADRC（带 ESO）"), ("调好的INDI", "INDI")]
    m = {r["name"]: r for r in z}
    pick = [p for p in pick if p[0] in m]
    c = [COL["旧"] if a.startswith("旧") else {"T+解析推力": "#f8c9dc", "T+解析力矩": COL["PL-ESO"]}.get(a, QUIET) for a, _ in pick]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for a, k, fmt, lab in ((ax[0], "tilt", "{:.2f}", "释放后倾角峰值 / °"), (ax[1], "dp_cm", "{:.1f}", "释放后位移峰值 / cm")):
        v = [m[n][k] for n, _ in pick]
        s = sorted(v)
        hbar(a, [b for _, b in pick], v, c, fmt, s[-2] * 1.3 if s[-1] > 2.2 * s[-2] else None)      # PD 底座太长，截断
        a.set_xlabel(lab)
    ax[1].tick_params(labelleft=False)
    head(fig, f"旧策略输在力矩通道：换成精确力矩，倾角就从 {m['旧Teacher']['tilt']:.2f}° 降到 {m['T+解析力矩']['tilt']:.2f}°",
         "旧 Aerial Gym 环境，同一批飞机、同样的释放时刻逐架配对；粉色 = 旧方法（浅粉 = 只换推力），灰色 = 调好的经典控制器", 0.83)
    fig.subplots_adjust(left=0.23, right=0.98, bottom=0.17, wspace=0.08)
    foot(fig, f"每种方法 {int(m[pick[0][0]]['n'])} 架 × 4 次释放；坠毁按旧任务阈值（25°、2 m）计入，不剔除。")
    fig.savefig(os.path.join(out, "fig1_旧策略差在哪.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 2 结构：谁在算、传过去的是什么
C_NET, C_ESO, C_GP, C_LINE = COL["PL-ESO"], "#00a383", "#f2a600", "#7d838c"


def _box(ax, x, y, w, h, name, lines=(), c=C_LINE, fs=14, lfs=11.5):
    """方框 = 谁在算：第一行名字，下面几行说明。"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.10", fc=to_rgba(c, 0.10), ec=c, lw=1.5))
    dy = 0.27
    top = y + h / 2 + (0.32 + dy * len(lines)) / 2 if lines else y + h / 2 + 0.16
    ax.text(x + w / 2, top - 0.16, name, ha="center", va="center", fontsize=fs, fontweight="bold")
    for k, s in enumerate(lines):
        ax.text(x + w / 2, top - 0.32 - dy * (k + 0.62), s, ha="center", va="center", fontsize=lfs)


def _flow(ax, a, b, above=(), below=(), c=C_LINE, ls="-", x=None):
    """箭头 = 传数据：above 写传过去的是什么（正文色），below 写补充（灰色小字）。竖直箭头的字都放右边。"""
    if ls != "-":                                                # 虚线只画杆，箭头头部另画，免得头部也被打断
        q = b[1] + (0.16 if a[1] > b[1] else -0.16)
        ax.plot([a[0], b[0]], [a[1], q], color=c, lw=2.0, ls=ls, solid_capstyle="butt", dash_capstyle="butt")
        a, a0 = (b[0], q), a
    else:
        a0 = a
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=2.0, color=c, shrinkA=0, shrinkB=2))
    a = a0
    if abs(a[0] - b[0]) < 1e-6:
        s = [(t, INK, 11.5) for t in above] + [(t, SUB, 10.5) for t in below]
        for k, (t, col, f) in enumerate(s):
            ax.text(a[0] + 0.18, (a[1] + b[1]) / 2 + 0.25 * ((len(s) - 1) / 2 - k), t, ha="left", va="center", fontsize=f, color=col)
        return
    x = a[0] + 0.05 if x is None else x
    for k, t in enumerate(reversed(above)):
        ax.text(x, a[1] + 0.17 + 0.25 * k, t, ha="left", va="center", fontsize=11.5, color=INK)
    for k, t in enumerate(below):
        ax.text(x, a[1] - 0.18 - 0.25 * k, t, ha="left", va="center", fontsize=10.5, color=SUB)


def fig_structure(out):
    W, H = 15.2, 10.1
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])                              # 坐标单位 = 英寸，字号和间距好对
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, xb, wb, xc, wc, xm, wm = 0.35, 4.05, 3.45, 11.15, 1.85, 13.85, 1.0
    ax.text(x0, 9.75, "新方案的分工：网络管投放，GP 管风阻，ESO 补剩下的", fontsize=18, fontweight="bold", va="center")
    ax.text(x0, 9.32, "方框 = 谁在算，箭头上的字 = 传过去的是什么。“扰动” = 载荷掉落、风阻这些把飞机推歪的力和力矩", fontsize=11.5, color=SUB, va="center")
    h, yn, ye, yg = 1.35, 7.45, 5.25, 3.05
    _box(ax, xb, yn, wb, h, "预告网络", ("管投放那一下：上下、滚转、俯仰", "起飞前在仿真里练好，飞行中不再变"), C_NET)
    _box(ax, xb, ye, wb, h, "ESO（观测器）", ("管剩下的：六个方向都看", "不用训练，就是一组公式"), C_ESO)
    _box(ax, xb, yg, wb, h, "在线 GP（高斯过程）", ("管每圈重复的风阻：水平两个方向", "起飞时是空白，边飞边记"), C_GP)
    _box(ax, xc, yg, wc, yn + h - yg, "控制律", ("三份加起来，", "反着出力抵消", "", "再加上位置、", "姿态误差的纠正"))
    _box(ax, xm, ye, wm, h, "飞机", ("电机出力",))
    n, e, g = yn + h / 2, ye + h / 2, yg + h / 2
    _flow(ax, (x0, n), (xb, n), ("投放指令、辨识出的载荷质量", "最近 80 ms 的陀螺、加速度计", "ESO 上一拍的结果"))
    _flow(ax, (x0, e), (xb, e), ("实测的飞行速度、机身转速", "自己刚发出的推力、力矩"))
    _flow(ax, (x0, g), (xb, g), ("航线要求的速度、加速度", "最近约 9 s 里，实测和模型差多少"))
    r = xb + wb
    _flow(ax, (r, n), (xc, n), ("10 ms、35 ms 以后的扰动",), ("电机要几十毫秒才跟得上，得提前给",), C_NET, x=r + 0.2)
    _flow(ax, (r, e), (xc, e), ("剩下的扰动",), ("= 实测总扰动 − 另外两家报过的",), C_ESO, x=r + 0.2)
    _flow(ax, (r, g), (xc, g), ("0.1 s 以后的扰动",), ("水平方向要先歪机身才有力，得更提前",), C_GP, x=r + 0.2)
    _flow(ax, (xb + 0.45, yn), (xb + 0.45, ye + h), ("现在的扰动有多大",), ("“这份我报过了，你别再补”",), C_NET, (0, (3.5, 2)))
    _flow(ax, (xb + 0.45, yg + h), (xb + 0.45, ye), ("现在的扰动有多大，我有几成把握",), ("把握越大，水平方向的 ESO 放得越慢",), C_GP, (0, (3.5, 2)))
    _flow(ax, (xc + wc, e), (xm, e), ("推力", "力矩"), x=xc + wc + 0.2)
    ax.plot([x0, x0 + 0.6], [2.62] * 2, color=C_NET, lw=2)
    ax.text(x0 + 0.72, 2.62, "实线：拿去出力", fontsize=11.5, va="center")
    ax.plot([x0 + 2.45, x0 + 3.05], [2.62] * 2, color=C_NET, lw=2, ls=(0, (3.5, 2)))
    ax.text(x0 + 3.17, 2.62, "虚线：只通知 ESO，免得同一份扰动补两遍", fontsize=11.5, va="center")
    ax.text(x0 + 7.35, 2.62, "悬停投放时 GP 输出 0，黄色整块可以先盖住不看", fontsize=11.5, va="center")
    # ---- 旧方案，同样的列
    ax.plot([x0, W - x0], [2.32] * 2, color="#dcdfe4", lw=1)
    ax.text(x0, 2.02, "对照：一年前的旧方案才有 Teacher / Student，新方案没有谁教谁", fontsize=13, fontweight="bold", va="center")
    pk, hs, yt, ys = COL["旧"], 0.52, 1.18, 0.22
    _box(ax, xb, yt, wb, hs, "Teacher（老师，只在仿真里用）", c=pk, fs=12)
    _box(ax, xb, ys, wb, hs, "Student（学生，上真机用）", c=pk, fs=12)
    _box(ax, xc, ys, wc, yt + hs - ys, "软 PD", ("没有 ESO，网络", "错多少就歪多少"), lfs=11)
    _box(ax, xm, ys + 0.35, wm, 0.78, "飞机", ("电机出力",))
    _flow(ax, (x0, yt + hs / 2), (xb, yt + hs / 2), ("真实质量、挂载状态（真机上拿不到）",))
    _flow(ax, (x0, ys + hs / 2), (xb, ys + hs / 2), ("传感器短历史",))
    _flow(ax, (xb + 0.45, yt), (xb + 0.45, ys + hs), ("教它：照着我的内部编码学",), c=pk, ls=(0, (3.5, 2)))
    _flow(ax, (r, yt + hs / 2), (xc, yt + hs / 2), ("推力、力矩各补多少",), c=pk, x=r + 0.2)
    _flow(ax, (r, ys + hs / 2), (xc, ys + hs / 2), ("同样的输出，上真机时顶替 Teacher",), c=pk, x=r + 0.2)
    _flow(ax, (xc + wc, ys + 0.74), (xm, ys + 0.74), ("推力", "力矩"), x=xc + wc + 0.2)
    fig.savefig(os.path.join(out, "fig2_新旧结构.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 3 释放响应
def fig_response(d, out, name):
    z = np.load(os.path.join(d, name, "response.npz"))
    t, mp = z["t"], z["mass"]
    hv = mp > 0.75 * mp.max()
    lost = int((hv & ~z["ok"]).sum())
    hv = hv & z["ok"]
    show = ["ADRC", "INDI", "ADRC+FUSE+ID", "PL-ESO"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.9))
    for a in show:
        e = z[f"ev_{a}"][hv].astype(np.float32)
        ax[0].plot(t, e[:, :, 0].mean(0), color=COL[a], label=NAME[a], zorder=3 if a == "PL-ESO" else 2)
        ax[1].plot(t, e[:, :, 1].mean(0) * 100, color=COL[a], zorder=3 if a == "PL-ESO" else 2)
    # 总扰动是相对各自的模型定义的，大小不能直接比：各画各的真值，都除以自己的真实稳态值
    pre, late, lag = t < -0.65, t > 0.5, {}
    half = lambda y: t[np.argmax((t > 0) & (y > 0.5))]          # 升到一半的时刻
    for a, lab in (("ADRC", "线性 ESO 的估计"), ("PL-ESO", "网络 + ESO 的估计")):
        e = z[f"ev_{a}"][hv].astype(np.float32)
        tr, h = (e[:, :, k].mean(0) - e[:, pre, 2].mean() for k in (2, 3))
        tr, h = tr / tr[late].mean(), h / tr[late].mean()
        lag[a] = 1000 * (half(h) - half(tr))
        ax[2].plot(t, tr, color=COL[a], lw=1.4, ls=(0, (5, 3)), label="同一次飞行的真实扰动")
        ax[2].plot(t, h, color=COL[a], label=lab)
    for k, (l, xl) in enumerate((("倾角 / °", (-0.6, 1.0)), ("相对指令时刻的位移 / cm", (-0.6, 1.5)), ("滚转 / 俯仰扰动（真实稳态值 = 1）", (-0.15, 0.35)))):
        ax[k].set_title(l, loc="left", fontsize=11, color=INK)
        ax[k].set_xlim(*xl)
        ax[k].set_xlabel("距真实释放时刻 / s")
        ax[k].axvline(0, color=SUB, lw=1, zorder=1)
        ax[k].tick_params(length=0)
    ax[0].set_ylim(0)
    ax[1].set_ylim(0)
    ax[0].legend(frameon=False, fontsize=10, loc="upper right")
    ax[2].legend(frameon=False, fontsize=10, loc="lower right")
    d = abs(lag["PL-ESO"])
    head(fig, f"放下重载荷的瞬间：线性 ESO 晚约 {lag['ADRC']:.0f} ms 才跟上扰动，网络相差" + ("不到 5 ms" if d < 5 else f"约 {d:.0f} ms"),
         f"场景 {name}，机构抖动 ±{float(z['jit'])*1000:.0f} ms，最重四分之一载荷的 {int(hv.sum())} 次释放按真实释放时刻对齐取平均", 0.76)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.17, wspace=0.17)
    foot(fig, "竖线 = 真实释放时刻。右图比的是升到一半的时刻；虚线、实线来自同一次飞行。" + (f"有 {lost} 次释放所在的飞机坠毁，不计入平均，坠毁率见表。" if lost else ""))
    fig.savefig(os.path.join(out, f"fig3_释放响应_{name}.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 4 抖动扫描
def fig_jitter(d, out):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.5))
    for k, name in enumerate(("A", "B")):
        z = rows(os.path.join(d, name, "summary.csv"))
        J = sorted({r["jitter_ms"] for r in z})
        x = np.arange(len(J))
        get = lambda m, f="peak_tilt": np.array([next(r[f] for r in z if r["method"] == m and r["jitter_ms"] == j) for j in J])
        for m in ("ADRC", "INDI+ID"):
            ax[k].plot(x, get(m), color=COL[m], marker="o", ms=6, mec="white", mew=1.5, label=NAME[m])
        for m in ("ADRC+FF", "ADRC+FUSE+ID", "PL-ESO"):
            c = COL.get(m, QUIET)
            ax[k].fill_between(x, get(m, "peak_tilt_lo"), get(m, "peak_tilt_hi"), color=c, alpha=0.15, lw=0)
            ax[k].plot(x, get(m), color=c, marker="o", ms=6, mec="white", mew=1.5, label=NAME[m], zorder=4 if m == "PL-ESO" else 3)
        ax[k].set_xticks(x)
        ax[k].set_xticklabels([f"±{j:.0f}" for j in J])
        ax[k].set_xlabel("释放机构的时间抖动 / ms")
        ax[k].set_ylim(0)
        ax[k].tick_params(length=0)
        ax[k].set_title({"A": "场景 A：四个 0–0.3 kg（本项目论文）", "B": "场景 B：四个 0–0.6 kg（重载）"}[name], loc="left", fontsize=11.5, color=INK)
    ax[0].set_ylabel("倾角峰值 / °")
    ax[1].legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig, ax


def fig_jitter_save(d, out, title, sub, note):
    fig, _ = fig_jitter(d, out)
    head(fig, title, sub, 0.78)
    fig.subplots_adjust(left=0.055, right=0.82, bottom=0.13, wspace=0.13)
    foot(fig, note)
    fig.savefig(os.path.join(out, "fig4_抖动扫描.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 5 鲁棒性
def fig_robust(d, out, name, xmax=None):
    z = rows(os.path.join(d, f"robust_{name}", "robustness.csv"))
    cs = list(dict.fromkeys(r["case"] for r in z))
    ms = ["INDI+ID", "ADRC+FUSE+ID", "PL-ESO"]
    get = {(r["case"], r["method"]): r for r in z}
    fig, ax = plt.subplots(figsize=(12, 0.44 * len(cs) + 2.3))
    y = np.arange(len(cs))[::-1]
    xm = xmax or max(get[c, m]["tilt"] for c in cs for m in ms) * 1.1
    for yy, c in zip(y, cs):
        v = [min(get[c, m]["tilt"], xm) for m in ms]
        ax.plot([min(v), max(v)], [yy, yy], color="#d9dce1", lw=2, zorder=1)
        for m, q in zip(ms, v):
            ax.scatter(q, yy, s=85, color=COL[m], edgecolor="white", linewidth=1.6, zorder=3, label=NAME[m] if yy == y[0] else None)
        cr = [get[c, m]["crash"] for m in ms]
        ax.text(xm * 1.03, yy, " / ".join(f"{q:.1f}" for q in cr), va="center", fontsize=10, color=INK if max(cr) >= 0.5 else SUB)
    ax.text(xm * 1.03, len(cs) - 0.35, "坠毁率 %（顺序同图例）", fontsize=10, color=SUB)
    ax.set_yticks(y)
    ax.set_yticklabels(cs, color=INK)
    ax.set_xlim(0, xm)
    ax.set_ylim(-0.6, len(cs) - 0.4)
    ax.set_xlabel("倾角峰值 / °")
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=10.5, handletextpad=0.3)
    H = fig.get_figheight()
    best = sum(get[c, "PL-ESO"]["tilt"] <= min(r["tilt"] for r in z if r["case"] == c) for c in cs)      # 和表里全部方法比，不只图上三种
    head(fig, f"{len(cs)} 种条件下，新方案的倾角都最小" if best == len(cs) else f"{len(cs)} 种条件里，新方案有 {best} 种倾角最小", f"场景 {name}：第一行是标称条件，其余都超出设计；所有控制器参数不变，只改真实飞机或释放机构", 1 - 1.25 / H)
    fig.subplots_adjust(left=0.27, right=0.72, bottom=0.62 / H)
    fig.savefig(os.path.join(out, f"fig5_鲁棒性_{name}.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 6 消融
ABL_NAMES = {"完整方案": "完整的新方案", "去掉ESO兜底": "去掉 ESO 兜底", "去掉释放指令": "收不到投放指令", "没有传感器历史": "只给最新一拍传感器数据", "不用在线辨识": "不用在线辨识修正模型",
             "标签只用带噪IMU": "训练标签只用带噪 IMU", "ADRC": "ADRC", "INDI": "INDI", "ADRC+ID": "ADRC + 在线辨识", "INDI+ID": "INDI + 在线辨识"}


def fig_ablation(d, out):
    z = {r["name"]: r for r in rows(os.path.join(d, "ablation.csv"))}
    ks = [k for k in ABL_NAMES if k in z]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 0.42 * len(ks) + 2.3), sharey=True)
    c = [COL["PL-ESO"] if k == "完整方案" else QUIET if k in ("ADRC", "INDI", "ADRC+ID", "INDI+ID") else "#a9cbf3" for k in ks]
    for a, k, lab in ((ax[0], "tilt", "倾角峰值 / °"), (ax[1], "rms_cm", "全程位置误差 RMS / cm")):
        hbar(a, [ABL_NAMES[n] for n in ks], [z[n][k] for n in ks], c)
        a.set_xlabel(lab)
    ax[1].tick_params(labelleft=False)
    H = fig.get_figheight()
    f, e = z["完整方案"], z["去掉ESO兜底"]
    head(fig, f"ESO 兜底最重要：去掉后位置误差从 {f['rms_cm']:.2f} cm 变成 {e['rms_cm']:.2f} cm",
         "蓝色 = 完整的新方案（三个随机种子平均），浅蓝 = 拆掉一样、重新训练和调参，灰色 = 经典控制器；悬停投放，机构抖动 ±5–200 ms", 1 - 0.95 / H)
    fig.subplots_adjust(left=0.235, right=0.98, bottom=0.62 / H, wspace=0.06)
    fig.savefig(os.path.join(out, "fig6_消融.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 7 边飞航线边投放
TROWS = [("INDI+ID", "INDI + 在线辨识"), ("ADRC+ID", "ADRC + 在线辨识"), ("MPC+ID", "MPC + 观测器\n（接 GP 后 = 获奖论文的结构）"),
         ("MPC+FUSE+ID", "MPC + 观测器 + 投放预告"), ("ADRC+FUSE+ID", "ADRC + 投放预告 + 辨识\n（最强经典组合）"),
         ("PL-ESO", "预告网络 + 观测器\n（接 GP 后 = 融合方案）")]


def fig_track(d, out, title):
    """每行一种结构：灰点 = 不接 GP，蓝点 = 接上在线 GP。"""
    z = {r["method"]: r for r in rows(os.path.join(d, "T", "track.csv")) if r["case"] == "标准"}
    pick = [p for p in TROWS if p[0] in z]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    for a, k, lab in ((ax[0], "rms_ok_cm", "航线误差 RMS / cm"), (ax[1], "tilt_ok", "投放时倾角峰值 / °")):
        xm = max(z[m][k] for m, _ in pick) * 1.14
        for y, (m, _) in zip(range(len(pick) - 1, -1, -1), pick):
            v, g = z[m][k], z.get(m + "+GP", {}).get(k)
            if g is not None:
                a.plot([v, g], [y, y], color="#cfd6de", lw=3, zorder=1)
                a.scatter(g, y, s=110, color=COL["PL-ESO"], edgecolor="white", linewidth=1.6, zorder=3, label="接上在线 GP" if y == 0 else None)
                a.text(g + (-0.02 if g < v else 0.02) * xm, y, f"{g:.2f}", ha="right" if g < v else "left", va="center", fontsize=11)
            a.scatter(v, y, s=110, color="#9aa1ab", edgecolor="white", linewidth=1.6, zorder=2, label="不接 GP" if y == 0 else None)
            a.text(v + (0.02 if g is None or g < v else -0.02) * xm, y, f"{v:.2f}", ha="left" if g is None or g < v else "right", va="center", fontsize=11, color=SUB)
        a.set_xlim(0, xm)
        a.set_xlabel(lab)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
        a.set_ylim(-0.6, len(pick) - 0.4)
    ax[0].set_yticks(range(len(pick) - 1, -1, -1))
    ax[0].set_yticklabels([n for _, n in pick], color=INK)
    ax[1].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=11, handletextpad=0.3)
    head(fig, title, "8 字航线（最快约 2.5 m/s）上连续投放四个 0–0.6 kg 载荷；同一批飞机逐架配对，每种方法都单独调过参", 0.80)
    fig.subplots_adjust(left=0.23, right=0.985, bottom=0.16, wspace=0.06)
    foot(fig, f"误差在所有方法都没坠毁的 {z[pick[0][0]]['n_ok']:.0f} 架上算（共 2048 架 × 4 次投放），坠毁率另列。“MPC + 观测器”是按获奖论文的结构自己搭的对照组，不是原作者的代码。")
    fig.savefig(os.path.join(out, "fig7_边飞边投放.png"))
    plt.close(fig)


def fig_learning(d, out):
    z = np.load(os.path.join(d, "T", "track_curves.npz"))
    t = z["t"]
    n = round(0.3 / (t[1] - t[0]))                              # 0.3 s 滑动平均
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    for k, (a, b, c, ttl) in enumerate((("MPC+ID", "MPC+ID+GP", COL["ADRC"], "MPC + 观测器（获奖论文的底座）"), ("PL-ESO", "PL-ESO+GP", COL["PL-ESO"], "预告网络 + 观测器（我们的底座）"))):
        for m, col, lab in ((a, QUIET, "不带 GP"), (b, c, "带在线 GP")):
            e = z[m][z["ok|" + m] == 1].astype(np.float32).mean(0)
            e = np.convolve(np.pad(e, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, "valid")
            ax[k].plot(t, e, color=col, label=lab, zorder=3 if col != QUIET else 2)
        ax[k].set_title(ttl, loc="left", fontsize=11.5, color=INK)
        ax[k].set_xlabel("时间 / s")
        ax[k].tick_params(length=0)
        ax[k].set_xlim(0.5, t[-1])
        ax[k].set_ylim(0, 2.0)                                  # 起步那一下有几厘米，截掉，不然后面看不清
        ax[k].axvline(2.9, color=SUB, lw=1, ls=":")
        for r in (10, 13, 16, 19):
            ax[k].axvline(r, color="#d9b8b0", lw=1)
        ax[k].legend(frameon=False, fontsize=10.5, loc="upper right")
    ax[0].set_ylabel("水平航线误差 / cm（全部飞机平均）")
    top = ax[0].get_ylim()[1]
    for k in (0, 1):
        ax[k].text(3.0, top * 0.02, "GP 开始补偿", fontsize=9.5, color=SUB)
        ax[k].text(10.1, top * 0.02, "四条红线 = 投放", fontsize=9.5, color="#a8705f")
    head(fig, "在线 GP 飞几秒就学会：之后航线误差更低，投放后也不用重学", "同一批飞机，投放时刻对齐；曲线做了 0.3 s 滑动平均；起步瞬态超出纵轴", 0.79)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.15, wspace=0.05)
    fig.savefig(os.path.join(out, "fig8_在线学习过程.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 9 在线辨识：闭环偏差
def fig_ident(d, out):
    """估计的控制效能 ÷ 真值，对齐到投放时刻。id_bias.csv 是改动前后各飞一遍录下来的，旧算法已不在代码里。"""
    z = rows(os.path.join(d, "id_bias.csv"))
    t = np.array([r["t"] for r in z])
    g = lambda k: np.array([r[k] for r in z])
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    for k, col, lab, y in (("old", COL["ADRC"], "直接拿“角加速度 ÷ 力矩”（旧做法）", 0.55), ("new", COL["PL-ESO"], "把扰动也写进模型（现在的做法）", 1.07)):
        ax.fill_between(t, g(k + "_lo"), g(k + "_hi"), color=col, alpha=0.14, lw=0)
        ax.plot(t, g(k), color=col)
        ax.text(2.48, y, lab, ha="right", fontsize=12.5, fontweight="bold", color=INK)
    ax.axhline(1.0, color=SUB, lw=1, ls=":")
    ax.text(-0.49, 0.93, "1 = 估计正好等于真值", fontsize=10, color=SUB)
    ax.axvline(0, color="#d9b8b0", lw=1)
    ax.text(0.02, 1.52, "放下一个载荷：惯量变小，真实效能跳高", fontsize=10, color="#a8705f")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("距投放的时间 / s")
    ax.set_ylabel("估计的控制效能 ÷ 真值")
    ax.tick_params(length=0)
    head(fig, "控制器自己在抵消扰动，辨识时不把扰动算进去，就会一直低估", "场景 B，512 架 × 4 次投放；线 = 中位数，阴影 = 中间 80 % 的飞机", 0.80)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.13)
    fig.savefig(os.path.join(out, "fig9_在线辨识的坑.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 10 起飞 → 适应 → 投放
MOUNT = ("#257de0", "#f47230", "#00b894", "#8a5cd6")


def fig_takeoff(d, out):
    """同一架飞机从起飞到投完：高度、四个载荷称出来的重量、滚转惯量、倾角。没有释放指令。"""
    z = np.load(os.path.join(d, "U", "timeline.npz"))
    L, dt, rel, kt = z["logs"], float(z["dt"]), z["rel"], float(z["kt"])
    t = (np.arange(L.shape[1]) + 1) * dt
    hang = t[:, None] < rel[None, :]
    m = np.concatenate([np.full((len(t), 1), float(z["mb"])), z["mp"] * hang], 1)
    p = np.vstack([z["cb"], z["mounts"]])
    c = m @ p / m.sum(1, keepdims=True)
    Ix = (z["Ib"][0] + (m * (p[:, 1] ** 2 + p[:, 2] ** 2)).sum(1) - m.sum(1) * (c[:, 1] ** 2 + c[:, 2] ** 2)) / kt * 1000
    t1, up = np.sort(rel)[0], float(z["climb"])
    fig, ax = plt.subplots(4, 1, figsize=(13.5, 10.2), sharex=True, gridspec_kw=dict(height_ratios=(0.75, 1.5, 1.0, 1.15), hspace=0.42))
    ax[0].plot(t, L[0][:, 0] + 1.0, color=INK)
    ax[0].set_ylim(-0.1, 1.75)
    for a, b, s in ((0, up, "① 挂着重物起飞"), (up, t1, "② 边飞边称重"), (t1, t[-1], "③ 投放：没有指令，自己认出哪个掉了，当拍换模型")):
        ax[0].text(a + 0.05, 1.42, s, fontsize=12, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5))
    for j in range(4):
        on = hang[:, j]
        ax[1].plot(t[on], z["mp"][j] / kt * np.ones(on.sum()) * 1000, color=MOUNT[j], lw=1.3, ls=(0, (4, 3)))
        ax[1].plot(t, L[0][:, 2 + j] * 1000, color=MOUNT[j])
        ax[1].text(rel[j] + 0.07, z["mp"][j] / kt * 1000, f"挂点 {j + 1}：真值 {z['mp'][j] / kt * 1000:.0f} g", fontsize=10.5, va="center")
    ax[1].set_ylim(-20, max(z["mp"]) / kt * 1000 + 110)
    ax[2].plot(t, Ix, color=SUB, lw=1.3, ls=(0, (4, 3)))
    ax[2].plot(t, L[0][:, 6] * 1000, color=COL["PL-ESO"])
    ax[2].set_ylim(0, max(Ix.max(), L[0][:, 6].max() * 1000) * 1.18)
    for k, col, lab in ((1, COL["ADRC"], "普通 ADRC"), (0, COL["PL-ESO"], "预告网络 + 载荷账本")):
        ax[3].plot(t, L[k][:, 1], color=col, label=lab, lw=1.6)
    ax[3].legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
    for a, s in zip(ax, ("高度 / m", "四个载荷的重量 / g      实线 = 自己称出来的，虚线 = 真值", "滚转惯量 / 10$^{-3}$ kg·m²      实线 = 按账本算出来的，虚线 = 真值", "倾角 / °")):
        a.set_title(s, loc="left", fontsize=11.5, color=INK)
        a.tick_params(length=0)
        for r in rel:
            a.axvline(r, color="#d9b8b0", lw=1)
    ax[3].set_xlim(0, t[-1])
    ax[3].set_xlabel("时间 / s（竖线 = 载荷真正掉落的时刻）")
    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.085, top=0.875)
    head(fig, "起飞后先粗称，每掉一个就分得更准；掉落时惯量当拍换掉", "同一架飞机的全过程；机身质量、惯量、推力系数、电机滞后和四个载荷的重量，控制器事先都不知道", 0.875)
    foot(fig, "仿真。在 256 架里，从四个重量拉得开的飞机中，挑倾角最接近中位数的一架，不是挑最好的。重量和惯量的真值都按这架飞机的推力系数折算：推力偏大和重量偏小在飞行中分不开，控制也只需要两者之比。")
    fig.savefig(os.path.join(out, "fig10_起飞适应投放.png"))
    plt.close(fig)


def fig_takeoff_bars(d, out):
    z = rows(os.path.join(d, "U", "summary.csv"))
    names = list(dict.fromkeys(r["方法"] for r in z))
    col = lambda n: COL["PL-ESO"] if n == names[-1] else COL["ADRC"] if n.startswith("ADRC") else COL["ADRC+FUSE+ID"] if "账本" in n and "不带" not in n else QUIET
    fig, ax = plt.subplots(1, 4, figsize=(15, 0.5 * len(names) + 2.4), sharey=True)
    for a, (cmd, how) in zip(ax, (("有", "单个"), ("有", "两个同时"), ("没有", "单个"), ("没有", "两个同时"))):
        v = [next(r["倾角"] for r in z if (r["方法"], r["指令"], r["掉法"]) == (n, cmd, how)) for n in names]
        hbar(a, names, v, [col(n) for n in names], "{:.2f}°", 1.2 * max(r["倾角"] for r in z))
        a.set_title(f"{'收到' if cmd == '有' else '收不到'}投放指令\n{how}掉", loc="left", fontsize=12, color=INK)
        a.set_xticklabels([])
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.10, wspace=0.08)
    v = lambda n, c: next(r["倾角"] for r in z if (r["方法"], r["指令"], r["掉法"]) == (n, c, "单个"))
    head(fig, f"收不到指令时，老方案倾角从 {v(names[1], '有'):.2f}° 升到 {v(names[1], '没有'):.2f}°，网络 + 账本只从 {v(names[-1], '有'):.2f}° 升到 {v(names[-1], '没有'):.2f}°", "掉落后的倾角峰值；同一批 2048 架没见过的飞机，挂着没见过的重物从地面起飞", 1 - 1.55 / fig.get_figheight())
    foot(fig, "仿真。峰值从载荷真正掉落那一刻算起。")
    fig.savefig(os.path.join(out, "fig11_有没有指令.png"))
    plt.close(fig)


def _hang(L, z):
    """软链回放：每一帧挂点的世界坐标、四条链的摆角。"""
    p, q, lp = L[:, 7:10], L[:, 10:14], L[:, 14:26].reshape(-1, 4, 3)
    r = np.broadcast_to(z["mounts"], lp.shape)
    t = 2 * np.cross(q[:, None, :3], r)
    m = p[:, None] + r + q[:, None, 3:4] * t + np.cross(q[:, None, :3], t)
    d = lp - m
    return p, q, m, lp, np.degrees(np.arccos(np.clip(-d[..., 2] / np.linalg.norm(d, axis=2), -1, 1)))


def _side(ax, k, p, q, m, lp, hang, lc, drop=None):
    """侧视图：母机、四条链、四个子无人机。松着的链画成弯的。"""
    R = lambda v: v + 2 * np.cross(q[k, :3], np.cross(q[k, :3], v) + q[k, 3] * v)
    for s in ((0.159, 0.159, 0), (0.159, -0.159, 0)):
        a, b = p[k] + R(np.array(s)), p[k] - R(np.array(s))
        ax.plot([a[0], b[0]], [a[2], b[2]], color=INK, lw=3, solid_capstyle="round")
        for e in (a, b):
            n = R(np.array([0.09, 0, 0]))
            c = e + R(np.array([0, 0, 0.03]))
            ax.plot([c[0] - n[0], c[0] + n[0]], [c[2] - n[2], c[2] + n[2]], color=SUB, lw=2)
    for j in range(4):
        c0 = p[k] + R(np.array([m[0, j, 0] - p[0, 0], m[0, j, 1] - p[0, 1], 0]))
        ax.plot([c0[0], m[k, j, 0]], [c0[2], m[k, j, 2]], color=QUIET, lw=1.6)
        if hang[k, j]:
            a, b = m[k, j], lp[k, j]
            sag = np.sqrt(max(lc[j] ** 2 - ((a - b) ** 2).sum(), 0.0)) * 0.6
            u = np.linspace(0, 1, 15)
            ax.plot(a[0] + (b[0] - a[0]) * u + sag * np.sin(np.pi * u), a[2] + (b[2] - a[2]) * u, color=MOUNT[j], lw=1.4, ls=(0, (2, 1)))
        pos = lp[k, j] if hang[k, j] else None if drop is None else drop[k, j]
        if pos is not None:
            ax.plot([pos[0] - 0.05, pos[0] + 0.05], [pos[2], pos[2]], color=MOUNT[j], lw=5, solid_capstyle="round", alpha=1 if hang[k, j] else 0.35)
    ax.axhline(lp[0, :, 2].min() - 0.02, color="#c9c5bd", lw=1.2)
    ax.set_aspect("equal")


def _fall(lp, hang, dt, floor):
    """掉落以后的子机只为画图：从脱钩时的位置和速度自由落体。"""
    o = lp.copy()
    for j in range(4):
        i = int(np.argmin(hang[:, j])) if not hang[:, j].all() else len(lp)
        if i < len(lp) and i > 1:
            v = (lp[i - 1, j] - lp[i - 2, j]) / dt
            t = (np.arange(i, len(lp)) - i + 1)[:, None] * dt
            o[i:, j] = lp[i - 1, j] + v * t - np.array([0, 0, 4.905]) * t ** 2
            o[i:, j, 2] = np.maximum(o[i:, j, 2], floor[j])
    return o


def fig_chain(d, out):
    """软链挂子无人机：分镜 + 摆角 + 倾角。"""
    z = np.load(os.path.join(d, "C", "timeline.npz"))
    L, dt, rel, up = z["logs"], float(z["dt"]), z["rel"], float(z["climb"])
    t = (np.arange(L.shape[1]) + 1) * dt
    hang = t[:, None] < rel[None]
    p, q, m, lp, sw = _hang(L[0], z)
    fall = _fall(lp, hang, dt, z["flz"])
    taut = np.linalg.norm(lp - m, axis=2) > z["lc"] - 0.001
    k1 = int(np.argmax(taut.all(1)))
    first = np.sort(rel)
    shots = [(0, "地上，链子松着"), (k1, "刚绷紧"), (int(0.55 * up / dt), "爬升"), (int((first[0] - 0.1) / dt), "悬停，边飞边晃"),
             (int((first[0] + 0.12) / dt), "掉第 1 个"), (int((first[2] + 0.12) / dt), "掉第 3 个")]
    fig = plt.figure(figsize=(14, 9.4))
    g = fig.add_gridspec(3, 6, height_ratios=(1.1, 1.05, 1.05), hspace=0.42, wspace=0.05)
    for i, (k, s) in enumerate(shots):
        a = fig.add_subplot(g[0, i])
        _side(a, k, p, q, m, lp, hang, z["lc"], fall)
        a.set_xlim(-0.36, 0.36)
        a.set_ylim(p[k, 2] - 0.42, p[k, 2] + 0.08)                          # 镜头跟着母机走
        a.set_xticks([])
        a.set_yticks([])
        for e in a.spines.values():
            e.set_visible(False)
        a.set_title(f"{t[k]:.1f} s  {s}", fontsize=11.5, loc="left", color=INK)
    a = fig.add_subplot(g[1, :])
    for j in range(4):
        on = hang[:, j]
        a.plot(t[on], sw[on, j], color=MOUNT[j], lw=1.3, label=f"挂点 {j + 1}：{z['mp'][j] * 1000:.0f} g，链长 {z['lc'][j] * 100:.0f} cm")
    a.legend(frameon=False, fontsize=10.5, ncol=4, loc="upper right")
    a.set_ylim(0, 1.35 * max(sw[(t > 0.5) & hang[:, j], j].max() for j in range(4)))
    b = fig.add_subplot(g[2, :], sharex=a)
    for k, col, lab in ((1, COL["ADRC"], "ADRC，按刚性挂载调的参数"), (0, COL["PL-ESO"], "预告网络 + 载荷账本，按软链训练")):
        b.plot(t, L[k][:, 1], color=col, lw=1.6, label=lab)
    b.legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
    b.set_ylim(0, 1.25 * L[:, :, 1].max())
    for e, s in ((a, "四个子无人机的摆角 / °"), (b, "母机倾角 / °")):
        e.set_title(s, loc="left", fontsize=11.5, color=INK)
        e.tick_params(length=0)
        for x in rel:
            e.axvline(x, color="#d9b8b0", lw=1)
    b.set_xlim(0, t[-1])
    b.set_xlabel("时间 / s（竖线 = 子无人机脱钩的时刻）")
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.085, top=0.86)
    head(fig, "子无人机用软链挂着：会松、会绷、会晃，掉一个母机抖一下", "同一架飞机从地面起飞到投完；重量、链长、电机滞后控制器事先都不知道，也收不到投放指令", 0.86)
    foot(fig, "仿真。在 256 架里，从四个重量拉得开、链子都长于 13 cm 的飞机中，挑倾角最接近中位数的一架。链长 5–20 cm 是假设的，没有实测；脱钩后的子机按自由落体画，只作示意。分镜的镜头跟着母机走。")
    fig.savefig(os.path.join(out, "fig12_软链子无人机.png"))
    plt.close(fig)


def movie_chain(d, out, fps=25):
    """软链全过程动画（侧视，实际速度）。"""
    from matplotlib.animation import FuncAnimation, PillowWriter
    z = np.load(os.path.join(d, "C", "timeline.npz"))
    L, dt, rel = z["logs"], float(z["dt"]), z["rel"]
    t = (np.arange(L.shape[1]) + 1) * dt
    hang = t[:, None] < rel[None]
    p, q, m, lp, sw = _hang(L[0], z)
    fall = _fall(lp, hang, dt, z["flz"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 5.4), gridspec_kw=dict(width_ratios=(1, 1.25)))
    sw = np.where(hang, sw, np.nan)

    def draw(f):
        k = min(int(f / fps / dt), len(t) - 1)
        a.clear()
        _side(a, k, p, q, m, lp, hang, z["lc"], fall)
        a.set_xlim(-0.55, 0.55)
        a.set_ylim(-1.38, 0.16)
        a.axis("off")
        a.set_title(f"{t[k]:.1f} s   " + ("起飞" if t[k] < float(z["climb"]) else "边飞边称重" if t[k] < rel.min() else f"已投 {int((~hang[k]).sum())} 个"), loc="left", fontsize=13, color=INK)
        b.clear()
        for j in range(4):
            b.plot(t[:k + 1], sw[:k + 1, j], color=MOUNT[j], lw=1.2)
        b.set_xlim(0, t[-1])
        b.set_ylim(0, np.nanmax(sw[t > 0.5]) * 1.1)
        b.set_title("四个子无人机的摆角 / °", loc="left", fontsize=11.5, color=INK)
        b.set_xlabel("时间 / s")
        b.tick_params(length=0)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.9, wspace=0.1)
    FuncAnimation(fig, draw, frames=int(t[-1] * fps), interval=1000 / fps).save(os.path.join(out, "软链子无人机.gif"), writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def fig_chain_bars(d, out):
    """软链场景：刚性调好的直接飞 / 按软链重调重训，四种掉法里最难和最平常的两种。"""
    A, B = rows(os.path.join(d, "C", "from_U.csv")), rows(os.path.join(d, "C", "summary.csv"))
    names = list(dict.fromkeys(r["方法"] for r in B))
    get = lambda z, n, c, h, k: next(r[k] for r in z if (r["方法"], r["指令"], r["掉法"]) == (n, c, h))
    fig, ax = plt.subplots(1, 4, figsize=(15, 0.5 * len(names) + 2.6), sharey=True)
    for i, (z, w) in enumerate(((A, "参数按刚性挂载调"), (B, "参数按软链重调"))):
        for k, (key, fmt, lab, cap) in enumerate((("倾角", "{:.2f}°", "掉落后倾角峰值", 5.0), ("坠毁", "{:.2f}%", "坠毁率", 3.6))):
            a = ax[i * 2 + k]
            v = [np.mean([get(z, n, c, h, key) for c in ("有", "没有") for h in ("单个", "两个同时")]) for n in names]
            col = [COL["PL-ESO"] if n == names[-1] else COL["ADRC"] if n.startswith("ADRC") else COL["ADRC+FUSE+ID"] if "账本" in n and "不带" not in n else QUIET for n in names]
            hbar(a, names, v, col, fmt, cap)
            a.set_title(f"{w}\n{lab}", loc="left", fontsize=12, color=INK)
            a.set_xticklabels([])
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.10, wspace=0.08)
    head(fig, "子机改用软链挂以后，参数要按软链重调；两版网络最稳，带不带账本打平", "有 / 没有投放指令、单个 / 两个同时掉，四种情况取平均；同一批没见过的飞机从地面起飞", 1 - 1.6 / fig.get_figheight())
    foot(fig, "仿真。链长 5–20 cm、桨下气流强度是假设的。")
    fig.savefig(os.path.join(out, "fig13_软链重调前后.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/release_benchmark")
    ap.add_argument("--out", default="payload_release/figures")
    ap.add_argument("--movie", help="另存软链全过程动画（GIF，约 1 分钟）到这个目录")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    has = lambda *p: os.path.isfile(os.path.join(a.data, *p))
    fig_structure(a.out)
    if has("legacy.csv") and has("B", "summary.csv") and has("T", "track.csv"):
        fig_overview(a.data, a.out)
    if has("legacy.csv"):
        fig_diagnosis(a.data, a.out)
    for n in ("A", "B"):
        if has(n, "response.npz"):
            fig_response(a.data, a.out, n)
    if has("A", "summary.csv") and has("B", "summary.csv"):
        fig_jitter_save(a.data, a.out, "释放越准，前馈越有用；任何抖动等级下，新方案的倾角都最小", "同一批场景逐架配对；阴影 = 95 % 置信区间", "")
    for n in ("A", "B"):
        if has(f"robust_{n}", "robustness.csv"):
            fig_robust(a.data, a.out, n)
    if has("ablation.csv"):
        fig_ablation(a.data, a.out)
    if has("T", "track.csv"):
        fig_track(a.data, a.out, "四种结构接上在线 GP 都更准；预告网络 + GP + 观测器误差最小")
    if has("T", "track_curves.npz"):
        fig_learning(a.data, a.out)
    if has("id_bias.csv"):
        fig_ident(a.data, a.out)
    if has("U", "timeline.npz"):
        fig_takeoff(a.data, a.out)
    if has("U", "summary.csv"):
        fig_takeoff_bars(a.data, a.out)
    if has("C", "timeline.npz"):
        fig_chain(a.data, a.out)
    if has("C", "summary.csv") and has("C", "from_U.csv"):
        fig_chain_bars(a.data, a.out)
    if a.movie:
        movie_chain(a.data, a.movie)
    print("图已写到", a.out)


if __name__ == "__main__":
    main()
