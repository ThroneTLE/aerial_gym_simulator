"""标准场景。所有调参、训练、评估都从这里取，保证口径一致。

A：本项目论文的载荷，四个挂点各 0~0.3 kg（独立随机），电机 10 N。
B：重载，各 0~0.6 kg，电机按满载推重比 1.6 放大到 15.3 N。
非理想分离（默认开）：卸载过程 0~0.1 s、分离速度 0~0.2 m/s、下洗遮挡 0~6 %、载荷质心偏差 ±3 cm（水平）±2 cm（竖直）。
释放机构：收到指令后标称 0.5 s 释放，抖动规格 ±jit（逐架在 [lo, hi] 内取，控制器已知规格、不知实际值）。
执行机构：电机滞后 0.02~0.08 s（本项目论文表 1），另有 0 或 5 ms 控制器不知道的延迟；范围取窄了，调出来的增益会贴着稳定边缘。
"""
from dataclasses import replace

from .core import Dist, Plant

NONIDEAL = dict(sepT_hi=0.10, blk_hi=0.06, mnt_xy=0.03, mnt_z=0.02, vsep_hi=0.2)
MASS = {"A": 0.3, "B": 0.6, "T": 0.6, "U": 0.6, "C": 0.6}
# U：没见过的飞机（机身质量、惯量、推力系数、重心大范围随机）挂着没见过的重物从地面起飞，4 s 后开始逐个投放
UNKNOWN = dict(m_rel=0.10, I_rel=0.25, kT_common=0.10, com_xy=0.008, com_z=0.015, tkh=1.0, tkT_lo=1.6, tkT_hi=2.4)
# 软链：子机用一小段链子挂着，会晃、会松、会猛地绷紧。链长、阻尼、气流强度没有实测，按合理范围随机。
# 脱钩是一瞬间的事，所以没有“慢慢卸载”和弹开冲量；挂点本身是加工出来的，误差只有几毫米
ROPE = dict(lc_lo=0.05, lc_hi=0.20, slk_hi=0.02, sw0=0.09, cpl_lo=0.1, cpl_hi=0.6, buf_hi=0.03, sepT_hi=0.0, vsep_hi=0.0, mnt_xy=0.005, mnt_z=0.005)
# T：B 的飞机边飞 8 字航线边投放。最大速度约 2.5 m/s，阻力和速度引起的力矩控制器都不知道；先飞约一圈再开始投放。
TRACK = dict(trk=1.0, trAx_lo=1.2, trAx_hi=2.0, trAy_lo=0.4, trAy_hi=0.7, trT_lo=6.5, trT_hi=9.0, cd_lo=0.4, cd_hi=1.2, km_hi=0.03)
JITTERS = (0.01, 0.03, 0.06, 0.10, 0.20)            # 评估用的抖动等级 ± s


def make_plant(mass_hi: float) -> Plant:
    tmax = 10.0 if mass_hi <= 0.3 else round(1.6 * (1.5 + 4 * mass_hi) * 9.81 / 4, 1)
    return Plant(tmax=tmax, mu_mean=mass_hi / 2, mu_std=mass_hi * 0.29)


def make_dist(mass: float, jit=(0.005, 0.2), train=False, ideal=False, **over) -> Dist:
    kw = dict(mass_hi=mass, jit_lo=jit[0], jit_hi=jit[1])
    if not ideal:
        kw.update(NONIDEAL)
    if train:                                         # 训练数据：释放更密，样本效率更高；载荷和电机滞后比规格宽一些，
        kw.update(t1_lo=1.5, t1_hi=2.5, ti_lo=1.3, ti_hi=2.5, mass_hi=1.35 * mass, tau_hi=0.10)      # 免得到了规格边上就要外推
    kw.update(over)
    return Dist(**kw)


def scenario(name: str, jit=(0.005, 0.2), **kw):
    if name == "T":
        kw = {**TRACK, **(dict(trk=0.85) if kw.get("train") else dict(t1_lo=9.0, t1_hi=11.0)), **kw}
    rope = kw.pop("rope", name == "C")                # 任何场景都可以加 rope=True 换成软链
    if rope:
        kw = {**ROPE, **(dict(lc_lo=0.04, lc_hi=0.30) if kw.get("train") else {}), **kw}
    if name in ("U", "C"):
        kw = {**UNKNOWN, **(dict(t1_lo=3.0, t1_hi=4.5) if kw.get("train") else dict(t1_lo=4.0, t1_hi=5.5, ti_lo=2.5, ti_hi=3.0)), **kw}
    return replace(make_plant(MASS[name]), rope=int(rope)), make_dist(MASS[name], jit, **kw)
