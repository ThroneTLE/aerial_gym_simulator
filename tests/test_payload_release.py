"""payload_release 自测。运行：python -m pytest -q tests/test_payload_release.py（约 1 分钟，不需要 Isaac Gym）。"""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warp as wp  # noqa: E402

from payload_release import nneso, sim  # noqa: E402
from payload_release.core import ADRC, FF_EXT, Dist, Plant, ReleaseSim, episode_seconds  # noqa: E402
from payload_release.mpc import MpcLaw  # noqa: E402
from payload_release.scenarios import NONIDEAL, TRACK, scenario  # noqa: E402
from payload_release.tune import DEFAULT, METHODS, fly, load_gains, make_batch  # noqa: E402

G0 = dict(DEFAULT, kp_xy=4., kp_z=8., kv_xy=3., kv_z=4.5, kr=120., kw=16., wo_v=8., wo_w=25., m_scale=1.0, i_scale=1.3,
          lead=0.0)


# ---------------------------------------------------------------- 物理：独立推导 + 高精度积分复算
def _ode_replay(P, U, i, K, dt):
    """对真实质心的线动量 / 角动量方程（世界系），DOP853；与 sim.py 的 O 点推导相互独立。"""
    from scipy.integrate import solve_ivp
    from scipy.spatial.transform import Rotation as Rot
    g = np.array([0, 0, -9.81])
    arm, cy = 0.159, 0.01
    mnt = np.array([[0.2, 0, -0.1], [0, -0.2, -0.1], [-0.2, 0, -0.1], [0, 0.2, -0.1]])
    mnt = mnt + np.stack([P["dr0"][i], P["dr1"][i], P["dr2"][i], P["dr3"][i]])
    nom = np.array([[0.2, 0, -0.1], [0, -0.2, -0.1], [-0.2, 0, -0.1], [0, 0.2, -0.1]])
    mx, my, yw = np.array([1, -1, -1, 1.]) * arm, np.array([-1, -1, 1, 1.]) * arm, np.array([-1, 1, -1, 1.]) * cy

    def frac(k):
        x = np.clip((k - P["rel"][i] + 1) / (P["tsep"][i] + 1), 0, 1)
        return 1 - x * x * (3 - 2 * x)

    def props(fr):
        ms = np.concatenate([[P["mb"][i]], P["mp"][i] * fr])
        rs = np.vstack([P["cb"][i], mnt])
        m = ms.sum()
        rc = (ms[:, None] * rs).sum(0) / m
        J = np.diag(P["Ib"][i]).astype(float)
        for mk, rk in zip(ms, rs):
            d = rk - rc
            J += mk * (d @ d * np.eye(3) - np.outer(d, d))
        return m, rc, J

    x = np.full(4, np.sqrt(1.5 * 9.81 / 4))
    q, R, pO, vO, wW = np.array([0, 0, 0, 1.]), np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3)
    out = []
    for k in range(K):
        fr = frac(k)
        m, rc, J = props(fr)
        for j in range(4):
            if P["rel"][i][j] == k and P["vsep"][i] > 0:
                imp = R @ np.array([0, 0, P["vsep"][i] * P["mp"][i][j]])
                Jw = R @ J @ R.T
                dw = np.linalg.solve(Jw, np.cross(R @ (nom[j] - rc), imp))
                vO = vO + imp / m - np.cross(dw, R @ rc)
                wW = wW + dw
        c, V, h = pO + R @ rc, vO + np.cross(wW, R @ rc), R @ J @ R.T @ wW
        kT = P["kT"][i] * (1 - P["blk"][i] * np.array([fr[0] + fr[1], fr[1] + fr[2], fr[2] + fr[3], fr[3] + fr[0]]))
        xc, x0, Ji = np.sqrt(np.maximum(U[k], 0)), x.copy(), np.linalg.inv(J)

        def f(t, y):
            V_, q_, h_ = y[3:6], y[6:10] / np.linalg.norm(y[6:10]), y[10:13]
            R_ = Rot.from_quat(q_).as_matrix()
            w_ = R_ @ Ji @ R_.T @ h_
            T = kT * (xc + (x0 - xc) * np.exp(-t / P["tau"][i])) ** 2
            vO_ = V_ - np.cross(w_, R_ @ rc)
            F = R_ @ np.array([0, 0, T.sum()]) + P["wind"][i] - P["cd"][i] * vO_
            tau = R_ @ np.array([(my * T).sum(), -(mx * T).sum(), (yw * T).sum()]) - np.cross(R_ @ rc, F)
            qx, qy, qz, qw = q_
            wx, wy, wz = w_
            dq = 0.5 * np.array([wx * qw + wy * qz - wz * qy, wy * qw + wz * qx - wx * qz, wz * qw + wx * qy - wy * qx,
                                 -wx * qx - wy * qy - wz * qz])
            return np.concatenate([V_, F / m + g, dq, tau])

        y = solve_ivp(f, (0, dt), np.concatenate([c, V, q, h]), method="DOP853", rtol=1e-9, atol=1e-11).y[:, -1]
        q = y[6:10] / np.linalg.norm(y[6:10])
        R = Rot.from_quat(q).as_matrix()
        wW = np.linalg.solve(R @ J @ R.T, y[10:13])
        pO, vO = y[0:3] - R @ rc, y[3:6] - np.cross(wW, R @ rc)
        x = xc + (x0 - xc) * np.exp(-dt / P["tau"][i])
        out.append(np.concatenate([pO, vO, R.T @ wW, R[:, 2]]))
    return np.array(out)


def test_physics_matches_independent_ode():
    s = ReleaseSim(2, Plant(nsub=16))
    s.set_gains(G0)
    s.set_controller(ADRC)
    s.reset(3, Dist(t1_lo=0.6, t1_hi=0.8, ti_lo=0.6, ti_hi=0.8, wind_hi=1.0, com_xy=0.02, **NONIDEAL), sid=np.arange(2))
    log = s.run(3.0, nlog=2).cpu().numpy().astype(float)
    P0 = s.P.numpy()
    P = {k: np.array(P0[k], dtype=float) for k in P0.dtype.names}
    c = {n: j for j, n in enumerate(sim.LOG_COLS)}
    for i in range(2):
        K = 560
        r = _ode_replay(P, log[i, :, c["u0"]:c["u0"] + 4], i, K, 0.005)
        L = log[i, :K]
        assert np.abs(r[:, 0:3] - L[:, 0:3]).max() < 3e-3                         # m
        assert np.abs(r[:, 3:6] - L[:, c["vx"]:c["vx"] + 3]).max() < 6e-3         # m/s
        assert np.abs(r[:, 6:9] - L[:, 6:9]).max() < 2e-3                         # rad/s


def test_allocation_roundtrip_and_limits():
    @wp.kernel
    def k(W: wp.array(dtype=wp.vec4), cfg: sim.Cfg, T: wp.array(dtype=wp.vec4), R: wp.array(dtype=wp.vec4)):
        i = wp.tid()
        w = W[i]
        t = sim.allocate(w[0], wp.vec3(w[1], w[2], w[3]), cfg)
        T[i] = t
        R[i] = sim.wrench_of(t, cfg)

    rng = np.random.default_rng(0)
    n = 4096
    W = np.stack([rng.uniform(0, 45, n), rng.uniform(-4, 4, n), rng.uniform(-4, 4, n), rng.uniform(-.4, .4, n)], 1).astype(np.float32)
    easy = np.arange(n) < n // 2                                               # 前一半取在执行能力以内，应当原样实现
    W[easy] = np.stack([rng.uniform(14, 26, n // 2), rng.uniform(-.4, .4, n // 2), rng.uniform(-.4, .4, n // 2), rng.uniform(-.03, .03, n // 2)], 1)
    w, T, R = (wp.array(a, dtype=wp.vec4, device="cuda:0") for a in (W, 0 * W, 0 * W))
    wp.launch(k, dim=n, inputs=[w, Plant().cfg(), T, R], device="cuda:0")
    T, R = T.numpy(), R.numpy()
    assert T.min() > -1e-4 and T.max() < 10 + 1e-3
    assert np.abs(R[easy] - W[easy]).max() < 2e-3


def test_same_scenario_same_flight():
    s = ReleaseSim(64)
    s.set_gains(G0)
    s.set_controller(ADRC)
    s.reset(11, Dist(), sid=np.tile(np.arange(32), 2))
    s.run(5.0)
    p = s.S.numpy()["p"]
    assert np.array_equal(p[:32], p[32:]) and np.unique(p[:32, 0]).size > 20


def test_no_crash_and_no_static_error_for_observers():
    plant, dist = scenario("A", (0.1, 0.1))
    names = ["PID", "ADRC", "INDI"]
    s = make_batch(names, load_gains("A"), 512, plant)
    s.reset(5, dist, sid=s.default_sid)
    s.run(episode_seconds(dist))
    ev = s.events()
    assert ev["crashed"].mean() < 0.005
    assert ev["pre_p"][512:].mean() < 0.02


def test_online_identification_tracks_motor_lag():
    """悬停 2.4 s（首次释放之前）后，在线辨识的滞后应与真值强相关，且中位误差不大。"""
    plant, dist = scenario("B", (0.05, 0.05))
    s = make_batch(["ADRC"], load_gains("B"), 1024, plant)
    s.reset(5, dist, sid=s.default_sid)
    P = s.P.numpy()
    s.run(2.4)
    ok = s.S.numpy()["alive"] == 1
    true = np.log((P["tau"] + plant.dt * P["xd"]) / plant.tau0)[ok]
    est = s.X.numpy()["lag"][ok]
    assert ok.mean() > 0.99
    assert np.corrcoef(true, est)[0, 1] > 0.85
    assert np.median(np.abs(true - est)) < 0.25


def test_online_identification_is_unbiased_after_release():
    """投放后惯量变小，控制效能的估计要跟上，不能系统性偏低（闭环里直接拿角加速度除以力矩会低估四五成）。"""
    plant, dist = scenario("B", (0.05, 0.05))
    n = 1024
    s = make_batch(["ADRC+ID"], load_gains("B"), n, plant)
    s.reset(6, dist, sid=s.default_sid)
    P, k = s.P.numpy(), 0
    r = np.array(plant.mounts)
    lev = (r ** 2).sum(1) + r[:, 2] ** 2                         # x、y 两轴的力臂平方之和
    first = np.sort(P["rel"], 1)[:, 0]
    err = []
    while k < first.max() + 200:
        s.step(20)
        k += 20
        ix = np.abs(k - first - 200) <= 10                       # 首次投放 1 s 之后
        if ix.any():
            on = (k < P["rel"]) * P["mp"]
            true = P["kT"].mean(1) * plant.I0[0] / (0.5 * (P["Ib"][:, 0] + P["Ib"][:, 1] + on @ lev))
            err.append((s.X.numpy()["eff"] / true - 1.0)[ix])
    err = np.concatenate(err)
    assert len(err) > 0.4 * n
    assert abs(err.mean()) < 0.15
    assert np.median(np.abs(err)) < 0.25


def _turn_heading(s, deg):
    """把整批飞机的机头（连同估计值）一起转过 deg 度。"""
    q = np.array([0.0, 0.0, np.sin(np.radians(deg / 2)), np.cos(np.radians(deg / 2))], np.float32)
    S, X = s.S.numpy().copy(), s.X.numpy().copy()
    S["q"], X["qm"] = q, q
    s.S, s.X = wp.array(S, dtype=sim.EnvState, device=s.device), wp.array(X, dtype=sim.Est, device=s.device)


def _still_upright(s):
    S = s.S.numpy()
    zb = 1.0 - 2.0 * (S["q"][:, 0] ** 2 + S["q"][:, 1] ** 2)
    assert (S["alive"] == 1).all()
    assert np.degrees(np.arccos(np.clip(zb, -1, 1))).max() < 10.0
    assert np.linalg.norm(S["p"], axis=1).max() < 0.15


def test_large_heading_error_does_not_break_balance():
    """偏航力矩不够时航向会被推走。航向偏了 170°，滚转 / 俯仰也必须照常稳住（倾角和航向的误差要拆开算）。"""
    plant, dist = scenario("B", (0.05, 0.05))
    G = load_gains("B")
    s = make_batch(["PID", "ADRC", "INDI"], G, 128, plant)
    s.reset(8, dist, sid=s.default_sid)
    _turn_heading(s, 170)
    s.run(2.4)                                                   # 首次投放之前
    _still_upright(s)
    s = ReleaseSim(128, plant)                                   # MPC 在自己的内核里另算一遍姿态，单独查
    s.set_controller(METHODS["MPC+ID"]["ctype"], METHODS["MPC+ID"].get("ff", FF_EXT))
    s.set_gains({k: G["MPC+ID"].get(k, v) for k, v in DEFAULT.items()})
    s.reset(8, dist, sid=np.arange(128))
    _turn_heading(s, 170)
    law = MpcLaw(s)
    for _ in range(480):
        law.apply(None)
        s.step(1)
    _still_upright(s)


def test_constant_network_bias_gives_no_static_error():
    """学习模块输出常值偏差时，ESO 应把它吃掉：位置静差与无偏差时相同。"""
    plant, dist = scenario("A", (0.1, 0.1))
    g = load_gains("A")["ADRC"]
    err = []
    for bias in (0.0, 1.0):
        s = ReleaseSim(256, plant)
        s.set_gains(g)
        s.set_controller(ADRC, FF_EXT)
        for a, v in ((s.ffa, 0.5), (s.esa, 0.5), (s.ffw, 4.0), (s.esw, 4.0)):
            wp.to_torch(a)[:] = bias * v
        s.reset(5, dist, sid=np.arange(256))
        s.run(episode_seconds(dist))
        err.append(s.events()["pre_p"].mean())
    assert err[1] < err[0] + 0.002


@pytest.mark.skipif(not os.path.isfile(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_B.pt")), reason="无权重")
def test_learned_eso_beats_adrc():
    plant, dist = scenario("B", (0.1, 0.1))
    net, ex = nneso.load(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_B.pt"))
    rig = nneso.Rig(256, ex["gains"], plant, dist)
    a = nneso.rollout(net, rig, dist, seed=77)
    s = make_batch(["ADRC"], load_gains("B"), 256, plant)
    s.reset(77, dist, sid=s.default_sid)
    s.run(episode_seconds(dist))
    b = s.events()
    assert a["crashed"].mean() < 0.01
    assert a["peak_tilt"].mean() < 0.7 * b["peak_tilt"].mean()


@pytest.mark.skipif(not os.path.isfile(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_B.pt")), reason="无权重")
def test_supervisor_catches_hits_and_stays_quiet_otherwise():
    """网络没练过的大晃动（满载时突然被撞）要由普通 ADRC 兜住；正常投放时监督器不该出手。"""
    def hit(s):
        S = s.S.numpy().copy()
        S["w"][:, :2] += np.random.default_rng(5).uniform(-6.0, 6.0, (len(S), 2)).astype(np.float32)
        s.S = wp.array(S, dtype=sim.EnvState, device=s.device)

    plant, dist = scenario("B", (0.06, 0.06))
    net, ex = nneso.load(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_B.pt"))
    crash = {}
    for guard in (False, True):
        rig = nneso.rig_for(net, ex, 512, plant, dist, guard=guard)
        rig.sim.edit = hit
        crash[guard] = nneso.rollout(net, rig, dist, seed=11)["crashed"].mean()
    assert crash[False] > 0.10                                   # 没有监督器时确实会摔，否则这个测试没有意义
    assert crash[True] < 0.05
    rig = nneso.rig_for(net, ex, 512, plant, dist)
    nneso.rollout(net, rig, dist, seed=11)
    assert rig.n_guard <= 5


# ---------------------------------------------------------------- 航线、在线 GP、预演层
@wp.kernel
def _ref(P: wp.array(dtype=sim.EnvParam), k: wp.array(dtype=float), cfg: sim.Cfg, o: wp.array2d(dtype=float)):
    i = wp.tid()
    r = sim.reference(P[i], k[i], cfg)
    zb = wp.normalize(r.a + wp.vec3(0.0, 0.0, 9.81))
    for c in range(3):
        o[i, c] = r.p[c]
        o[i, 3 + c] = r.v[c]
        o[i, 6 + c] = r.a[c]
        o[i, 9 + c] = zb[c]
        o[i, 12 + c] = r.w[c]


@pytest.mark.parametrize("trB", [0.0, 0.5])
def test_route_reference_is_consistent(trB):
    """参考航线：速度、加速度是位置的导数；期望角速度的大小等于推力方向的转动快慢。"""
    plant, dist = scenario("T", (0.05, 0.05), trB=trB)
    s = ReleaseSim(64, plant)
    s.reset(1, dist, sid=np.arange(64))

    def at(k):
        o = wp.zeros((64, 15), dtype=float, device=s.device)
        wp.launch(_ref, dim=64, device=s.device, inputs=[s.P, wp.full(64, float(k), dtype=float, device=s.device), s.cfg, o])
        return o.numpy().astype(float)
    h = 4
    for k in (100, 700, 1500):
        a, b, m = at(k - h), at(k + h), at(k)
        d = (b - a) / (2 * h * plant.dt)
        assert np.abs(d[:, 0:3] - m[:, 3:6]).max() < 5e-3
        assert np.abs(d[:, 3:6] - m[:, 6:9]).max() < 1e-2
        w = np.cross(m[:, 9:12], d[:, 9:12])                                  # 世界系：ω⊥ = z × ż
        assert np.abs(np.linalg.norm(w, axis=1) - np.linalg.norm(m[:, 12:14], axis=1)).max() < 1e-2


def test_route_with_zero_amplitude_equals_hover():
    plant, hover = scenario("B", (0.05, 0.05))
    names = ["ADRC", "INDI"]
    p = []
    for over in ({}, dict(TRACK, trAx_lo=1e-9, trAx_hi=1e-9, trAy_lo=1e-9, trAy_hi=1e-9, cd_lo=hover.cd_lo, cd_hi=hover.cd_hi, km_hi=0.0)):
        s = make_batch(names, load_gains("B"), 64, plant)
        s.reset(5, scenario("B", (0.05, 0.05), **over)[1], sid=s.default_sid)
        s.run(6.0)
        p.append(s.S.numpy()["p"])
    assert np.abs(p[0] - p[1]).max() < 1e-3


def test_online_gp_reduces_route_error():
    """同一套增益，只多一个在线 GP：航线误差应明显下降，不增加坠毁；悬停时 GP 不起作用。"""
    plant, dist = scenario("T", (0.06, 0.06))
    g = load_gains("T")["ADRC+ID"]
    s0, s1 = (fly(n, g, 256, dist, plant, 7) for n in ("ADRC+ID", "ADRC+ID+GP"))
    assert s0.X.numpy()["gpt"].max() == 0 and s1.X.numpy()["gpt"].mean() > 0.2       # 把握程度只在接了 GP 时上升
    a, b = s0.events(), s1.events()
    assert b["rms_p"].mean() < 0.85 * a["rms_p"].mean()
    assert b["crashed"].mean() <= a["crashed"].mean() + 0.004
    plant, dist = scenario("B", (0.06, 0.06))
    g = load_gains("B")["ADRC+ID"]
    a, b = (fly(n, g, 64, dist, plant, 7).events() for n in ("ADRC+ID", "ADRC+ID+GP"))
    assert np.allclose(a["peak_tilt"], b["peak_tilt"])


def test_vertical_bandwidth_defaults_to_horizontal():
    """wo_z / fc_z 不给（0）时，与给成和水平相同的值完全等价。"""
    plant, dist = scenario("B", (0.05, 0.05))
    G = load_gains("B")
    for m, h, v in (("ADRC", "wo_v", "wo_z"), ("INDI", "fc_lin", "fc_z")):
        p = []
        for z in (0.0, G[m][h]):
            s = make_batch([m], {m: dict(G[m], **{v: z})}, 64, plant)
            s.reset(5, dist, sid=s.default_sid)
            s.run(4.0)
            p.append(s.S.numpy()["p"])
        assert np.abs(p[0] - p[1]).max() < 1e-5


def test_mpc_flies_and_batch_guard():
    plant, dist = scenario("B", (0.06, 0.06))
    G = load_gains("B")
    ev = fly("MPC+FUSE+ID", G["MPC+FUSE+ID@60"], 512, dist, plant, 7).events()
    assert ev["crashed"].mean() < 0.01 and ev["peak_tilt"].mean() < 1.5
    with pytest.raises(ValueError):
        make_batch(["MPC+ID"], {"MPC+ID": G["MPC+ID"]}, 4, plant)


# ---------------------------------------------------------------- 载荷账本：起飞后自己称重、不靠指令认出掉落、惯量当拍换
@wp.kernel
def _rigid(m: wp.array(dtype=wp.vec4), x: wp.array(dtype=wp.vec4), y: wp.array(dtype=wp.vec4), cfg: sim.Cfg, o: wp.array2d(dtype=float)):
    i = wp.tid()
    b = sim.rigid_sum(m[i], x[i], y[i], cfg)
    o[i, 0] = b.m
    for c in range(3):
        o[i, 1 + c] = b.rc[c]
        o[i, 4 + c] = b.I[c, c]


def test_inertia_feedforward_matches_parallel_axis():
    """账本换惯量用的平行轴公式，和逐个质点按定义求和的结果一致。"""
    plant = Plant()
    rng = np.random.default_rng(0)
    m, R = rng.uniform(0, 0.6, (64, 4)), np.array(plant.mounts)
    x, y = R[:, 0] + rng.uniform(-0.03, 0.03, (64, 4)), R[:, 1] + rng.uniform(-0.03, 0.03, (64, 4))
    s = ReleaseSim(64, plant)
    a = lambda v: wp.array(v.astype(np.float32), dtype=wp.vec4, device=s.device)
    o = wp.zeros((64, 7), dtype=float, device=s.device)
    wp.launch(_rigid, dim=64, device=s.device, inputs=[a(m), a(x), a(y), s.cfg, o])
    o, m0, I0 = o.numpy(), s.cfg.m0, np.array([s.cfg.I0[c] for c in range(3)])
    for i in range(64):
        p = np.vstack([[0, 0, 0], np.stack([x[i], y[i], R[:, 2]], 1)])
        w = np.concatenate([[m0], m[i]])
        c = (w[:, None] * p).sum(0) / w.sum()
        d = p - c
        I = I0 + np.array([(w * (d[:, 1] ** 2 + d[:, 2] ** 2)).sum(), (w * (d[:, 0] ** 2 + d[:, 2] ** 2)).sum(), (w * (d[:, 0] ** 2 + d[:, 1] ** 2)).sum()])
        np.testing.assert_allclose(o[i], np.concatenate([[w.sum()], c, I]), rtol=2e-4, atol=2e-6)


def _takeoff(n, name, seconds=None, warn=True, gains=None):
    plant, dist = scenario("U", (0.06, 0.06))
    m = METHODS[name]
    s = ReleaseSim(n, plant)
    s.set_controller(m["ctype"], m["ff"])
    s.set_gains({k: (gains or load_gains("U")[name + "@60"]).get(k, v) for k, v in DEFAULT.items()})
    s.reset(77, dist, sid=np.arange(n))
    P = s.P.numpy()
    P["mrel"] = 1.0
    if not warn:
        P["warn"][:] = 1e9
    s.P.assign(P)
    s.run(seconds or episode_seconds(dist))
    return s


def test_ledger_weighs_unknown_payload_after_takeoff():
    """没见过的飞机挂着没见过的重物起飞，第一条指令发出前（3.4 s）单个质量的误差比先验至少小四成，误报掉落不超过 1%。"""
    s = _takeoff(1024, "ADRC+FUSE+LED", 3.4)
    X, P = s.X.numpy(), s.P.numpy()
    kt = P["kT"].mean(1)                                             # 推力系数偏差和质量分不开，控制器要的也是折算后的质量
    m, M = P["mp"] / kt[:, None], (P["mb"] + P["mp"].sum(1)) / kt
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    assert s.S.numpy()["alive"].all() and (P["warn"].min() * s.plant.dt > 3.4) and (X["trg"] > 0).any(1).mean() < 0.01
    assert rms(X["th"] - m) < 0.6 * rms(m - s.cfg.mu_mean)
    assert rms(X["Lx"][:, 0] + s.cfg.m0 + X["th"].sum(1) - M) < 0.6 * rms(M - s.cfg.m0 - 4 * s.cfg.mu_mean)


def test_drop_is_identified_without_command():
    """收不到指令也能认出哪一个掉了；倾角比原来的最强经典组合至少小三成；还没掉就被记成掉了的不超过 4%。"""
    s, old = _takeoff(512, "ADRC+FUSE+LED", warn=False), _takeoff(512, "ADRC+FUSE+ID", warn=False)
    X, P = s.X.numpy(), s.P.numpy()
    d = (X["trg"] - P["rel"]) * s.plant.dt
    heavy = P["mp"] > 0.15
    assert ((X["trg"] > 0) & (d > -0.03) & (d < 0.2))[heavy].mean() > 0.9
    assert ((X["trg"] > 0) & (d < -0.03)).mean() < 0.04
    a, b = s.events(), old.events()
    assert a["crashed"].mean() < 0.01 and a["peak_tilt"].mean() < 0.7 * b["peak_tilt"].mean()


def test_release_detector_fix_removes_missed_releases():
    """释放检测的残差扣掉已施加的补偿以后，第 2～4 个载荷不再漏检（det_fix=0 只为复现旧成绩而保留）。"""
    plant, dist = scenario("B", (0.06, 0.06))
    miss = []
    for fix in (0.0, 1.0):
        s = make_batch(["ADRC+FUSE+ID"], {"ADRC+FUSE+ID": dict(load_gains("B")["ADRC+FUSE+ID@60"], det_fix=fix)}, 512, plant)
        s.reset(5, dist, sid=s.default_sid)
        s.run(episode_seconds(dist))
        X, P = s.X.numpy(), s.P.numpy()
        last = np.take_along_axis(np.where(P["mp"] > 0.15, X["trg"] == 0, False), np.argsort(P["rel"], 1), 1)[:, 1:]
        miss.append(last.mean())
    assert miss[1] < 0.01 and miss[1] < miss[0]


@pytest.mark.skipif(not os.path.isfile(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_U_led.pt")), reason="无权重")
def test_network_with_ledger_still_identifies_drops():
    """网络接管控制以后，账本照样要认得准：曾经漏传检测门限，全部载荷一开始就被判成掉了，而倾角成绩看不出来。"""
    plant, dist = scenario("U", (0.06, 0.06))
    net, ex = nneso.load(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_U_led.pt"))
    rig = nneso.rig_for(net, ex, 512, plant, dist, nowarn=1.0)
    ev = nneso.rollout(net, rig, dist, seed=77)
    X, P = rig.sim.X.numpy(), rig.sim.P.numpy()
    d = (X["trg"] - P["rel"]) * plant.dt
    assert ((X["trg"] > 0) & (d < -0.03)).mean() < 0.05
    assert ((X["trg"] > 0) & (d > -0.03) & (d < 0.2))[P["mp"] > 0.15].mean() > 0.9
    assert ev["crashed"].mean() < 0.01 and ev["peak_tilt"].mean() < 1.3


# ---------------------------------------------------------------- 软链：独立推导（绷紧时的约束方程组）+ 高精度积分复算
def _chain_replay(P, S0, U, i, K, dt):
    """母机质心 6 个加速度、四个子机 12 个加速度、四条链的拉力一起解线性方程组；和 sim.py 的“逐条求冲量”相互独立。"""
    from scipy.integrate import solve_ivp
    from scipy.spatial.transform import Rotation as Rot
    g, arm, cy = np.array([0, 0, -9.81]), 0.159, 0.01
    mnt = np.array([[0.2, 0, -0.1], [0, -0.2, -0.1], [-0.2, 0, -0.1], [0, 0.2, -0.1]]) + np.stack([P[f"dr{j}"][i] for j in range(4)])
    mx, my, yw = np.array([1, -1, -1, 1.]) * arm, np.array([-1, -1, 1, 1.]) * arm, np.array([-1, 1, -1, 1.]) * cy
    mb, cb, J, mp = P["mb"][i], P["cb"][i], np.diag(P["Ib"][i]), P["mp"][i]
    q, R = S0["q"][i].astype(float), Rot.from_quat(S0["q"][i]).as_matrix()
    w = R @ S0["w"][i]
    y = np.concatenate([S0["p"][i] + R @ cb, S0["v"][i] + np.cross(w, R @ cb), q, w, S0["lp"][i].ravel(), S0["lv"][i].ravel()]).astype(float)
    x, out, sk = S0["x"][i].astype(float), [], lambda a: np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    for k in range(K):
        on = [j for j in range(4) if k < P["rel"][i][j]]
        fr = np.array([float(j in on) for j in range(4)])
        kT = P["kT"][i] * (1 - P["blk"][i] * np.array([fr[0] + fr[1], fr[1] + fr[2], fr[2] + fr[3], fr[3] + fr[0]]))
        xc, x0 = np.sqrt(np.maximum(U[k], 0)), x.copy()

        def f(t, y):
            V, q_, w_ = y[3:6], y[6:10] / np.linalg.norm(y[6:10]), y[10:13]
            lp, lv = y[13:25].reshape(4, 3), y[25:37].reshape(4, 3)
            R_ = Rot.from_quat(q_).as_matrix()
            Jw = R_ @ J @ R_.T
            T = kT * (xc + (x0 - xc) * np.exp(-t / P["tau"][i])) ** 2
            F = R_ @ np.array([0, 0, T.sum()]) + P["wind"][i] - P["cd"][i] * (V - np.cross(w_, R_ @ cb))
            tau = R_ @ np.array([(my * T).sum(), -(mx * T).sum(), (yw * T).sum()]) - np.cross(R_ @ cb, F)
            n = 6 + 4 * len(on)                                      # 未知数：a(3) α(3)，每个子机 a(3) + 拉力(1)
            A, b = np.zeros((n, n)), np.zeros(n)
            A[:3, :3], b[:3] = mb * np.eye(3), F + mb * g
            A[3:6, 3:6], b[3:6] = Jw, tau - np.cross(w_, Jw @ w_)
            for c, j in enumerate(on):
                r = R_ @ (mnt[j] - cb)
                d = lp[j] - (y[0:3] + r)
                L = np.linalg.norm(d)
                u, vr = d / L, lv[j] - V - np.cross(w_, r)
                s = 6 + 4 * c
                A[:3, s + 3], A[3:6, s + 3] = -u, -np.cross(r, u)
                A[s:s + 3, s:s + 3], A[s:s + 3, s + 3], b[s:s + 3] = mp[j] * np.eye(3), u, mp[j] * (g - P["cpl"][i] * lv[j])
                A[s + 3, s:s + 3], A[s + 3, :3], A[s + 3, 3:6] = u, -u, u @ sk(r)
                b[s + 3] = u @ np.cross(w_, np.cross(w_, r)) - (vr @ vr - (u @ vr) ** 2) / L
            z = np.linalg.solve(A, b)
            la = np.tile(g, (4, 1)).astype(float)
            for c, j in enumerate(on):
                la[j] = z[6 + 4 * c:9 + 4 * c]
            qx, qy, qz, qw = q_
            wx, wy, wz = w_
            dq = 0.5 * np.array([wx * qw + wy * qz - wz * qy, wy * qw + wz * qx - wx * qz, wz * qw + wx * qy - wy * qx, -wx * qx - wy * qy - wz * qz])
            return np.concatenate([V, z[:3], dq, z[3:6], lv.ravel(), la.ravel()])

        y = solve_ivp(f, (0, dt), y, method="DOP853", rtol=1e-8, atol=1e-10).y[:, -1]
        y[6:10] /= np.linalg.norm(y[6:10])
        x = xc + (x0 - xc) * np.exp(-dt / P["tau"][i])
        R = Rot.from_quat(y[6:10]).as_matrix()
        out.append(np.concatenate([y[0:3] - R @ cb, R.T @ y[10:13], R[:, 2], y[13:25]]))
    return np.array(out), on


def _calm(n, plant):
    """不会把子机越带越晃的控制器（按刚性挂载调的普通 ADRC 会，晃过头链子就松了，独立复算假定链子始终绷紧）。"""
    m, s = METHODS["ADRC+FUSE+ID"], ReleaseSim(n, plant)
    s.set_gains(load_gains("U")["ADRC+FUSE+ID@60"])
    s.set_controller(m["ctype"], m["ff"])
    return s


def test_chain_physics_matches_independent_ode():
    """四个子机带着最多 12° 的初始摆角晃，中途掉两个，两边各飞 1.5 s。
    误差全部来自步长：步长减半误差就减半，所以这里用 0.31 ms 的细步长来核对方程（平时用 1.25 ms，角速度差 0.003 rad/s，位置差 0.4 mm）。"""
    plant, dist = scenario("B", (0.03, 0.03), rope=True, buf_hi=0.0, sw0=0.2, mass_lo=0.1, wind_hi=1.0, t1_lo=0.6, t1_hi=0.7, ti_lo=0.4, ti_hi=0.5)
    s = _calm(3, replace(plant, nsub=16))
    s.reset(3, dist, sid=np.arange(3))
    P0, S0, rec, K = s.P.numpy(), s.S.numpy().copy(), [], 300
    log = wp.zeros((3, K, len(sim.LOG_COLS)), dtype=float, device=s.device)
    for k in range(K):
        s.step(1, log, k)
        rec.append(s.S.numpy()["lp"].copy())
    P = {k: np.array(P0[k], dtype=float) for k in P0.dtype.names}
    L, rec, c = log.numpy().astype(float), np.array(rec), {n: j for j, n in enumerate(sim.LOG_COLS)}
    for i in range(3):
        r, on = _chain_replay(P, S0, L[i, :, c["u0"]:c["u0"] + 4], i, K, 0.005)
        assert np.abs(r[:, 0:3] - L[i, :, 0:3]).max() < 1e-3                      # 母机位置 m
        assert np.abs(r[:, 3:6] - L[i, :, 6:9]).max() < 1e-2                      # 角速度 rad/s（峰值 1.4）
        assert np.abs(r[:, 9:].reshape(K, 4, 3)[:, on] - rec[:, i][:, on]).max() < 1e-3      # 还挂着的子机位置 m


def test_chain_only_pulls_and_never_stretches():
    """从地面起飞：链子先松后绷，全程不被拉长；子机没离地前，母机感觉不到它的重量。"""
    plant, dist = scenario("C", (0.06, 0.06), t1_lo=60.0, t1_hi=60.0)
    s = _calm(256, plant)
    s.reset(5, dist, sid=np.arange(256))
    P, R = s.P.numpy(), np.array(plant.mounts)
    slack, over = np.zeros((256, 4), bool), 0.0
    for k in range(700):
        s.step(1)
        S = s.S.numpy()
        q = S["q"]
        for j in range(4):
            r = np.broadcast_to(R[j] + P[f"dr{j}"], (256, 3))
            t = 2 * np.cross(q[:, :3], r)
            d = np.linalg.norm(S["lp"][:, j] - S["p"] - (r + q[:, 3:4] * t + np.cross(q[:, :3], t)), axis=1) - P["lc"][:, j]
            over = max(over, d.max())
            slack[:, j] |= d < -1e-3
    assert over < 2e-3 and slack.mean() > 0.9
    assert (S["lp"][:, :, 2] > P["flz"] + 0.5).all()                              # 最后都被提起来了


def test_short_chain_result_does_not_depend_on_step():
    """短链晃得快，积分方法稍有偏差就会凭空加能量（曾经让 3 cm 的链子坠毁 23%）。步长缩到 1/4，摆角应当不变。"""
    out = []
    for nsub in (4, 16):
        plant, dist = scenario("B", (0.03, 0.03), rope=True, buf_hi=0.0, sw0=0.2, lc_lo=0.03, lc_hi=0.03, cpl_lo=0.1, cpl_hi=0.1, t1_lo=60.0, t1_hi=60.0)
        s = _calm(256, replace(plant, nsub=nsub))
        s.reset(9, dist, sid=np.arange(256))
        s.run(6.0)
        S, P = s.S.numpy(), s.P.numpy()
        assert S["alive"].all()
        v = np.linalg.norm(S["lv"] - S["v"][:, None], axis=2)[P["mp"] > 0.05]
        out.append(np.sqrt((v ** 2).mean()))
    assert abs(out[0] / out[1] - 1) < 0.15, out


@pytest.mark.skipif(not os.path.isfile(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_C_led.pt")), reason="无权重")
def test_chain_network_flies_and_rigid_adrc_shakes_itself():
    """软链场景：按软链训练的网络从起飞到投完不坠毁、认得出掉落；按刚性挂载调的 ADRC 会把子机越带越晃，倾角大几倍。"""
    plant, dist = scenario("C", (0.06, 0.06))
    net, ex = nneso.load(os.path.join(os.path.dirname(nneso.__file__), "weights", "pleso_C_led.pt"))
    rig = nneso.rig_for(net, ex, 256, plant, dist)
    ev = nneso.rollout(net, rig, dist, seed=11)
    P, X = rig.sim.P.numpy(), rig.sim.X.numpy()
    d = (X["trg"] - P["rel"]) * plant.dt
    assert not ev["crashed"].any() and ev["peak_tilt"].mean() < 1.4
    assert ((X["trg"] > 0) & (d > -0.03) & (d < 0.2))[P["mp"] > 0.15].mean() > 0.85
    bad = fly("ADRC", load_gains("U")["ADRC"], 256, dist, plant, 11).events()
    assert bad["peak_tilt"].mean() > 3 * ev["peak_tilt"].mean()


@pytest.mark.parametrize("name", ["ADRC+FUSE+ID@60", "ADRC+FUSE+LED@60"])
def test_isaac_control_step_equals_own_sim(name):
    """交叉验证的前提：同一个状态，Isaac 那条控制路径算出来的电机指令必须和自带仿真逐位相同（漏掉账本换惯量那一步就过不了）。"""
    from payload_release.isaac import k_control
    n = 128
    plant, dist = scenario("C", (0.06, 0.06))
    s = _takeoff_with(n, name, plant, dist, 9.0)                # 飞到有几架正要投、有几架已经投过
    keep = [wp.clone(a) for a in (s.S, s.X, s.M)]
    z = lambda t: wp.zeros(n, dtype=t, device=s.device)
    app, X1 = z(wp.vec4), keep[1]
    wp.launch(k_control, dim=n, device=s.device,
              inputs=[s.P, *keep, s.G, s.ctype, s.ffsrc, s.ffa, s.ffw, s.esa, s.esw, s.cfg, app, z(wp.vec4), z(wp.vec4), z(wp.vec3), z(wp.vec3),
                      z(float), z(float), z(wp.vec3), z(wp.mat33)])
    s.step(1)
    assert np.array_equal(keep[0].numpy()["cmd"], s.S.numpy()["cmd"])
    assert np.array_equal(X1.numpy()["lJ"], s.X.numpy()["lJ"])
    assert (s.X.numpy()["lJ"][:, 0] > 0).any() == ("LED" in name)


def _takeoff_with(n, name, plant, dist, seconds):
    s, m = ReleaseSim(n, plant), METHODS[name.split("@")[0]]
    s.set_controller(m["ctype"], m.get("ff", FF_EXT))
    s.set_gains({k: load_gains("C")[name].get(k, v) for k, v in DEFAULT.items()})
    s.reset(7, dist, sid=np.arange(n))
    s.run(seconds)
    return s
