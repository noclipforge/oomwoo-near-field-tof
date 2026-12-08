# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit tests on synthetic ToF clouds.  No Gazebo / ROS needed.  Fixed seeds."""
import math

import numpy as np
import pytest

from oomwoo_near_field.core import NearFieldDetector, Params, make_mount
from oomwoo_near_field import synth
from oomwoo_near_field.synth import Box, Cylinder, scan

MOUNT = make_mount(synth.MOUNT)
FRONT = 0.1745          # sensor x == robot front surface


def det(**kw):
    return NearFieldDetector(Params(**kw), MOUNT)


def run(d, objects, xs, seed=0, pitch=0.0, roll=0.0, y=0.0, dt=1 / 15., t0=0.0,
        base_z=synth.BASE_Z):
    """Drive along +x through positions xs; return list of Results."""
    rng = np.random.default_rng(seed)
    out = []
    for i, x in enumerate(xs):
        pts, _ = scan(x, y, 0.0, objects, pitch=math.radians(pitch),
                      roll=math.radians(roll), rng=rng, base_z=base_z)
        out.append(d.process(pts, (x, y, 0.0), t0 + i * dt))
    return out


def clearance_x(obj_front_x, robot_x):
    return obj_front_x - (robot_x + FRONT)


# ----------------------------------------------------------------- floor ----
def test_floor_fit_flat():
    d = det()
    r = run(d, [], [0.0] * 5)[-1]
    assert r.floor['ok']
    assert abs(r.floor['pitch_deg']) < 1.5 and abs(r.floor['roll_deg']) < 1.5
    assert abs(r.floor['height'] - 0.013) < 0.004


@pytest.mark.parametrize('pitch', [-2.0, -1.0, 1.0, 2.0])
def test_floor_fit_tracks_pitch(pitch):
    d = det()
    rs = run(d, [], [0.0] * 12, pitch=pitch)
    est = np.mean([r.floor['pitch_deg'] for r in rs[4:]])
    # measured: mean error <= 0.07 deg, worst single frame 0.18 deg (5 mm range noise)
    assert abs(est - pitch) < 0.2, est


# ------------------------------------------------------- false positives ----
@pytest.mark.parametrize('pitch,roll', [(0, 0), (1, 0), (-1, 0), (2, 0), (-2, 0), (0, 1.5), (1, -1)])
def test_no_false_positive_clear_floor(pitch, roll):
    d = det()
    rs = run(d, [], np.linspace(0, 3, 200), seed=1, pitch=pitch, roll=roll)
    nobs = sum(len(r.cells) for r in rs)
    nlive = sum(len(r.obstacle_live) for r in rs)
    assert nobs == 0, f'{nobs} confirmed cells on clear floor'
    assert nlive == 0, f'{nlive} live points on clear floor'


# Per-ray height error of the -4.3 deg row measured on flat floor in gz-sim:
# +-3.7 mm, fixed pattern (rendering quantisation).
SIM_ROW3_BIAS_MM = [0.2, 3.1, -0.7, -3.1, 0.8, 3.7, -3.7, -2.8,
                    -2.7, -3.7, 3.6, 0.8, -3.1, -0.7, 3.1, 0.2]


def _patterned(x, objs, rng):
    pts, _ = scan(x, 0.0, 0.0, objs, rng=rng)
    bias = np.array(SIM_ROW3_BIAS_MM) * 1e-3
    r3 = pts[48:64]
    rr = np.linalg.norm(r3, axis=1)
    pts[48:64] = r3 * ((rr - bias / math.sin(math.radians(4.286))) / rr)[:, None]
    return pts


def test_no_fp_with_sim_grazing_row_pattern():
    d = det()
    rng = np.random.default_rng(12)
    n_cells = n_live = 0
    for x in np.linspace(0, 3, 150):
        res = d.process(_patterned(x, [], rng), (x, 0.0, 0.0), x)
        n_cells += len(res.cells); n_live += len(res.obstacle_live)
    assert n_cells == 0 and n_live == 0, (n_cells, n_live)


@pytest.mark.parametrize('clear', [0.1, 0.2, 0.3, 0.45, 0.6])
def test_rug_with_sim_pattern_not_detected(clear):
    """3 mm rug + the sim's +-3.7 mm per-ray pattern must stay below the threshold."""
    rug = Box(clear + FRONT + 0.3, 0.0, 0.0, 0.6, 0.8, 0.003)
    d = det()
    rng = np.random.default_rng(13)
    n = 0
    for i in range(30):
        res = d.process(_patterned(0.0, [rug], rng), (0.0, 0.0, 0.0), i / 15.)
        n += len(res.cells)
    assert n == 0


def test_thin_rug_not_detected():
    rug = Box(1.0, 0.0, 0.0, 0.8, 0.6, 0.003)
    d = det()
    rs = run(d, [rug], np.linspace(0, 1.2, 100), seed=2)
    assert sum(len(r.cells) for r in rs) == 0


# ------------------------------------------------------------ detections ----
OBJECTS = {
    'shoe': Box(0.0, 0.0, math.pi / 2, 0.28, 0.10, 0.06),   # long axis across approach
    'sock': Box(0.0, 0.0, math.pi / 2, 0.20, 0.08, 0.03),
    'bar': Box(0.0, 0.0, math.pi / 2, 0.50, 0.03, 0.02),
}


def place(obj, ox):
    import copy
    o = copy.copy(obj)
    o.x = ox
    return o


@pytest.mark.parametrize('name,stand_off', [('shoe', 0.30), ('shoe', 0.12), ('sock', 0.30),
                                             ('sock', 0.12), ('bar', 0.40), ('bar', 0.10)])
def test_static_detection(name, stand_off):
    obj = OBJECTS[name]
    front_x = 1.0
    o = place(obj, front_x + obj.sy / 2)
    d = det()
    rs = run(d, [o], [front_x - FRONT - stand_off] * 6, seed=3)
    n = rs[-1].nearest
    assert n is not None, f'{name} @ {stand_off} m not detected'
    assert abs(n['clearance_m'] - stand_off) < 0.05, n


def test_cable_first_row_detection():
    cab = Cylinder(1.0, 0.0, math.pi / 2, 0.005, 0.5)
    d = det()
    # robot front 0.46 m before the cable (sensor 4.6 cm above floor): -4.3 deg row only
    rs = run(d, [cab], [1.0 - 0.005 - 0.46 - FRONT] * 6, seed=4)
    assert rs[-1].nearest is not None
    assert rs[-1].nearest['est_height_m'] < 0.012


def test_cable_blind_band_persistence():
    """Approach a 1 cm cable from 0.7 m: it is invisible between ~0.16 and 0.38 m (sensor 46 mm up)
    but the memory must keep it reported throughout."""
    cab = Cylinder(1.0, 0.0, math.pi / 2, 0.005, 0.5)
    v, f = 0.15, 15.0
    xs = np.arange(1.0 - 0.7 - FRONT, 1.0 - FRONT - 0.07, v / f)
    d = det()
    rs = run(d, [cab], xs, seed=5)
    first = next((i for i, r in enumerate(rs) if r.nearest), None)
    assert first is not None
    for i in range(first, len(rs)):
        assert rs[i].nearest is not None, f'lost cable at step {i} x={xs[i]:.3f}'
    # reported distance tracks the true one
    last = rs[-1].nearest
    true = 1.0 - (xs[-1] + FRONT)
    assert abs(last['clearance_m'] - true) < 0.04, (last, true)


def test_without_memory_cable_has_gap():
    cab = Cylinder(1.0, 0.0, math.pi / 2, 0.005, 0.5)
    xs = np.arange(1.0 - 0.7 - FRONT, 1.0 - FRONT - 0.07, 0.15 / 15)
    d = det(use_memory=False)
    rs = run(d, [cab], xs, seed=5)
    seen = [r.nearest is not None for r in rs]
    assert any(seen) and not all(seen[seen.index(True):]), 'expected a blind gap'


def test_memory_cleared_by_floor_hits():
    sock = place(OBJECTS['sock'], 1.0)
    d = det()
    run(d, [sock], [0.6] * 6, seed=6)
    assert d.cells, 'memory should hold the sock'
    n0 = len(d.cells)
    rs = run(d, [], [0.6] * 12, seed=7, t0=1.0)   # sock removed from the scene
    assert len(d.cells) < n0                       # floor hits erode some cells ...
    rs = run(d, [], [0.6] * 3, seed=7, t0=6.0)     # ... the rest expire by TTL
    assert rs[-1].nearest is None


def test_memory_expires():
    sock = place(OBJECTS['sock'], 1.0)
    d = det(ttl=1.0)
    run(d, [sock], [0.6] * 4, seed=8)
    pts = np.full((128, 3), np.inf)               # sensor blinded
    r = d.process(pts, (0.6, 0.0, 0.0), 5.0)
    assert r.nearest is None


def test_no_floor_fit_does_not_crash():
    d = det()
    r = d.process(np.full((128, 3), np.inf), (0, 0, 0), 0.0)
    assert not r.floor['ok'] and r.nearest is None


def test_odom_jump_resets_memory():
    sock = place(OBJECTS['sock'], 1.0)
    d = det()
    run(d, [sock], [0.6] * 4, seed=9)
    assert d.cells
    r = d.process(np.full((128, 3), np.inf), (5.0, 5.0, 0.0), 0.5)
    assert not d.cells and r.nearest is None


def test_bearing_sign():
    sock = Box(0.9, 0.2, math.pi / 2, 0.20, 0.08, 0.03)   # to the LEFT (+y)
    d = det()
    rs = run(d, [sock], [0.45] * 6, seed=10)
    n = rs[-1].nearest
    assert n is not None and n['bearing_deg'] > 0 and n['y'] > 0


def test_determinism():
    sock = place(OBJECTS['sock'], 1.0)
    a = run(det(), [sock], [0.5] * 5, seed=11)[-1].cells
    b = run(det(), [sock], [0.5] * 5, seed=11)[-1].cells
    assert np.array_equal(a, b)


# ------------------------------------------------ attitude / step / rug-edge ----
from oomwoo_near_field.core_ref import ReferenceDetector  # noqa: E402


def run_att(d, objects, xs, pitches, seed=0, use_att=True, t0=0.0, dt=1 / 15.):
    """pitches[i] = nose-up degrees of frame i (also fed to the core as REP-103 pitch)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, (x, p) in enumerate(zip(xs, pitches)):
        pts, _ = scan(x, 0.0, 0.0, objects, pitch=math.radians(p), rng=rng)
        att = (-math.radians(p), 0.0) if use_att else None
        out.append(d.process(pts, (x, 0.0, 0.0), t0 + i * dt, att))
    return out


@pytest.mark.parametrize('pitch', [-3.0, -2.0, 2.0, 3.0])
def test_attitude_input_sets_slope_and_no_fp(pitch):
    d = det()
    rs = run_att(d, [], np.linspace(0, 2, 60), [pitch] * 60, seed=20)
    assert all(r.floor['ok'] and r.floor.get('source') == 'imu' for r in rs)
    assert abs(rs[-1].floor['pitch_deg'] - pitch) < 0.01
    assert sum(len(r.cells) + len(r.obstacle_live) for r in rs) == 0


def test_pitch_step_no_fp_without_imu():
    """Robot rocks 0 -> 4 deg -> 1.2 deg within a few frames (climbing a 3 mm rug edge):
    the cloud-only fit must not turn the floor into obstacles."""
    prof = [0, 0, 0, 0, 0, 1.6, 3.0, 4.1, 3.2, 1.3, 1.2, 1.2, 1.2, 1.2, 0.0, 0.0, 0.0, 0.0] * 3
    for seed in range(6):
        d = det()
        rs = run_att(d, [], np.zeros(len(prof)), prof, seed=seed, use_att=False)
        assert sum(len(r.cells) for r in rs) == 0, seed


def test_rug_edge_crossing_no_fp_with_and_without_imu():
    """3 mm plate, robot front wheels climbing at the edge (pitch transient)."""
    rug = Box(0.4, 0.0, 0.0, 0.6, 0.8, 0.003)
    xs = np.linspace(-0.2, 0.6, 40)
    prof = [0.0 if x < 0.0 else (3.0 if x < 0.1 else 1.2 if x < 0.3 else 0.0) for x in xs]
    for use_att in (True, False):
        for seed in range(4):
            d = det()
            rs = run_att(d, [rug], xs, prof, seed=seed, use_att=use_att)
            assert sum(len(r.cells) for r in rs) == 0, (use_att, seed)


def test_unstable_fit_only_passes_tall_points():
    """After a fit jump (stability gate) low evidence (< h_unstable) is ignored but a
    60 mm shoe is still reported immediately."""
    shoe = Box(0.45 + 0.07, 0.0, math.pi / 2, 0.28, 0.10, 0.06)
    d = det()
    run_att(d, [], [0.0] * 5, [0.0] * 5, use_att=False)            # settled
    jump = run_att(d, [shoe], [0.0] * 3, [3.0, 3.0, 3.0], use_att=False, t0=0.5)
    assert any(r.floor.get('unstable') for r in jump)
    assert jump[-1].nearest is not None and jump[-1].nearest['est_height_m'] >= 0.025
    # a 12 mm bar is below h_unstable while unstable
    bar = Box(0.5, 0.0, math.pi / 2, 0.5, 0.03, 0.012)
    d2 = det()
    run_att(d2, [], [0.0] * 5, [0.0] * 5, use_att=False)
    r = run_att(d2, [bar], [0.0] * 2, [3.0, 3.0], use_att=False, t0=0.5)
    assert r[-1].floor.get('unstable') and r[-1].nearest is None


def test_height_threshold_boundary():
    """9 mm slab is not an obstacle (h_obs 10 mm, 8 mm short-gate needs shortening);
    a 12 mm bar seen by the steep rows at 0.15 m is."""
    d = det()
    thin = Box(0.5, 0.0, math.pi / 2, 0.5, 0.03, 0.005)
    rs = run(d, [thin], [0.0] * 8, seed=21)
    assert rs[-1].nearest is None
    d = det()
    bar = Box(0.18 + FRONT + 0.015, 0.0, math.pi / 2, 0.5, 0.03, 0.025)
    rs = run(d, [bar], [0.0] * 8, seed=22)
    assert rs[-1].nearest is not None


def test_reference_detector_fails_where_fit_succeeds():
    """The yardstick (fixed floor, no fit) false-alarms under 2 deg nose-down; the core does not."""
    ref = ReferenceDetector(Params(), MOUNT)
    rng = np.random.default_rng(30)
    n_ref = n_core = 0
    d = det()
    for i, x in enumerate(np.linspace(0, 2, 40)):
        pts, _ = scan(x, 0.0, 0.0, [], pitch=math.radians(-2.0), rng=rng)
        n_ref += len(ref.process(pts, (x, 0, 0), i / 15.).obstacle_live)
        n_core += len(d.process(pts, (x, 0, 0), i / 15.).cells)
    assert n_ref > 0 and n_core == 0


# ------------------------------------------------------------ sensor health ----
def _drive_health(frames_fn, n=45, step=0.01):
    d = det(health=True)
    out = []
    for i in range(n):
        pts = frames_fn(i)
        out.append(d.process(pts, (i * step, 0.0, 0.0), i / 15.0))
    return out


def _blocked_cloud(frac_cols):
    def fn(i):
        pts, _ = scan(i * 0.01, 0.0, 0.0, [], rng=np.random.default_rng(i))
        pts = pts.reshape(8, 16, 3).copy()
        k = int(round(16 * frac_cols))
        d = pts[:, :k, :]
        d[:] = d / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-9) * 0.035   # constant 3.5 cm
        return pts.reshape(-1, 3)
    return fn


def test_blocked_window_flagged_and_not_reported_as_obstacle():
    rs = _drive_health(_blocked_cloud(0.6))
    assert rs[3].health['status'] == 'ok'                    # not yet: hold time + motion
    last = rs[-1]
    assert last.health['status'] == 'degraded' and last.health['reason'] == 'blocked_window'
    assert last.nearest is None and len(last.cells) == 0   # flagged, not a phantom obstacle


def test_small_blocked_patch_not_flagged():
    rs = _drive_health(_blocked_cloud(0.125))              # 2 of 16 columns = 12%
    assert all(r.health['status'] == 'ok' for r in rs)


def test_health_ok_on_clear_floor_and_real_obstacles():
    rs = _drive_health(lambda i: scan(i * 0.01, 0, 0, [], rng=np.random.default_rng(i))[0])
    assert all(r.health['status'] == 'ok' for r in rs)
    wall = Box(0.9, 0.0, 0.0, 0.05, 2.0, 0.3)             # tall wall, robot drives up to 3 cm of it
    d = det(health=True)
    st = []
    for i, x in enumerate(np.linspace(0.3, 0.9 - 0.025 - FRONT - 0.03, 60)):
        pts, _ = scan(x, 0.0, 0.0, [wall], rng=np.random.default_rng(i))
        st.append(d.process(pts, (x, 0.0, 0.0), i / 15.0).health['status'])
    assert set(st) == {'ok'}


def test_dropout_flag_needs_hold_time():
    d = det(health=True)
    dead = np.full((128, 3), np.inf)
    st = [d.process(dead, (0, 0, 0), i / 15.0).health for i in range(40)]
    assert st[10]['status'] == 'ok' and st[-1]['status'] == 'degraded' and st[-1]['reason'] == 'no_returns'
    live, _ = scan(0, 0, 0, [], rng=np.random.default_rng(1))
    assert d.process(live, (0, 0, 0), 3.0).health['status'] == 'ok'


def test_health_disabled_changes_nothing():
    pts, _ = scan(0.0, 0.0, 0.0, [Box(0.5, 0, 0, 0.1, 0.3, 0.05)], rng=np.random.default_rng(2))
    a = det(health=True).process(pts, (0, 0, 0), 0.0)
    b = det(health=False).process(pts, (0, 0, 0), 0.0)
    assert np.array_equal(a.cells, b.cells) and b.health is None


# ------------------------------------------- slope adaptation / roughness ----
from oomwoo_near_field.degrade import CONDITIONS, Degrader  # noqa: E402


def _slope_run(**kw):
    """Robot pitched 1 deg nose-up ON a 1 deg slope: the cloud is flat in the robot frame but the
    IMU reports 1 deg.  Returns (frames with live low points in the last second, nearest at end)."""
    d = det(**kw)
    rng = np.random.default_rng(40)
    live_late = 0
    res = None
    sock = Box(1.6, 0.0, math.pi / 2, 0.20, 0.08, 0.03)
    for i in range(60):
        x = i * 0.01
        pts, _ = scan(x, 0.0, 0.0, [sock], rng=rng)
        res = d.process(pts, (x, 0.0, 0.0), i / 15.0, (-math.radians(1.0), 0.0))
        if i >= 45 and len(res.obstacle_live):
            live_late += 1
    return live_late, res


def test_imu_alone_false_alarms_on_a_slope_and_adaptation_fixes_it():
    off, _ = _slope_run(att_adapt=False)
    on, res = _slope_run(att_adapt=True)
    assert off > 3, 'expected the IMU-only plane to produce false points on a slope'
    assert on == 0 and res.floor['ok']


def test_slope_adaptation_keeps_detecting_real_obstacles():
    d = det(att_adapt=True)
    rng = np.random.default_rng(41)
    sock = Box(0.5 + FRONT + 0.04, 0.0, math.pi / 2, 0.20, 0.08, 0.03)
    for i in range(30):
        pts, _ = scan(0.0, 0.0, 0.0, [sock], rng=rng)
        r = d.process(pts, (0.0, 0.0, 0.0), i / 15., (0.0, 0.0))
    assert r.nearest is not None and abs(r.nearest['clearance_m'] - 0.5) < 0.06


def _pile_run(**kw):
    d = det(**kw)
    dg = Degrader(CONDITIONS['pile_thick'], 5)
    rng = np.random.default_rng(42)
    n = 0
    for i in range(120):
        x = i * 0.015
        pts, _ = scan(x, 0.0, 0.0, [], rng=rng)
        r = d.process(dg(pts), (x, 0.0, 0.0), i / 15., (0.0, 0.0))
        n += len(r.cells)
    return n


def test_thick_pile_false_cells_without_and_with_roughness_adaptation():
    assert _pile_run(rough_adapt=False) > 0
    assert _pile_run(rough_adapt=True) <= 3   # sigma0 2.5 mm: thick pile (3 mm) mostly suppressed


def test_roughness_adaptation_is_inert_on_a_normal_floor():
    a = run(det(rough_adapt=True), [Box(1.0, 0, math.pi / 2, 0.2, 0.08, 0.03)], [0.55] * 5, seed=3)[-1].cells
    b = run(det(rough_adapt=False), [Box(1.0, 0, math.pi / 2, 0.2, 0.08, 0.03)], [0.55] * 5, seed=3)[-1].cells
    assert np.array_equal(a, b)


def test_wide_low_bar_is_not_mistaken_for_a_slope():
    """A 50 cm wide 20 mm bar in the grazing row must not trigger slope adaptation / unstable marking."""
    bar = Box(0.5 + FRONT + 0.015, 0.0, math.pi / 2, 0.5, 0.03, 0.02)
    d = det()
    rng = np.random.default_rng(50)
    unstable = 0
    for i in range(40):
        pts, _ = scan(0.0, 0.0, 0.0, [bar], rng=rng)
        r = d.process(pts, (0.0, 0.0, 0.0), i / 15., (0.0, 0.0))
        unstable += bool(r.floor.get('unstable'))
    assert unstable == 0 and not d._off.any() and r.nearest is not None


def test_roll_mismatch_of_the_imu_is_learned():
    """IMU says 2 deg roll while the floor is level in the robot frame (mount error)."""
    d = det()
    rng = np.random.default_rng(60)
    late = 0
    for i in range(80):
        pts, _ = scan(0.0, 0.0, 0.0, [], rng=rng)
        r = d.process(pts, (0.0, 0.0, 0.0), i / 15., (0.0, math.radians(2.0)))
        if i >= 40:
            late += len(r.obstacle_live) + len(r.cells)
    assert late == 0, late


# ------------------------------- safety rails: roughness cap, bounded cloud plane, one estimator ----
def _noisy_floor_run(sigma, n=60, seed=70, att=(0.0, 0.0), **kw):
    """Clear floor with radial range noise `sigma` [m] on every ray; returns (detector, last Result)."""
    d = det(**kw)
    rng = np.random.default_rng(seed)
    r = None
    for i in range(n):
        pts, _ = scan(0.0, 0.0, 0.0, [], rng=rng)
        u = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        pts = pts + u * rng.normal(0.0, sigma, (len(pts), 1))
        r = d.process(pts, (0.0, 0.0, 0.0), i / 15., att)
    return d, r


def test_roughness_raise_is_capped_at_10mm():
    _, r = _noisy_floor_run(0.008)
    assert 0.0 < r.floor['thr_raise_mm'] <= 10.0 + 1e-9
    _, r = _noisy_floor_run(0.008, rough_k=80.0)        # a steep gain (or a worse floor) would exceed 10 mm ...
    assert 0.0 < r.floor['thr_raise_mm'] <= 10.0 + 1e-9
    _, r_unc = _noisy_floor_run(0.008, rough_k=80.0, rough_max=1.0)
    assert r_unc.floor['thr_raise_mm'] > 10.0           # ... without the cap
    _, r4 = _noisy_floor_run(0.008, rough_k=80.0, rough_max=0.004)
    assert r4.floor['thr_raise_mm'] <= 4.0 + 1e-9        # the cap is a parameter, not a constant
    assert Params().rough_max == 0.010


def test_cloud_theta_is_none_outside_the_fit_bounds():
    d = det()
    rng = np.random.default_rng(71)

    def theta(pitch_deg):
        pts, _ = scan(0.0, 0.0, 0.0, [], rng=rng, pitch=math.radians(pitch_deg))
        pb = pts @ d.T[:3, :3].T + d.T[:3, 3]
        horiz = np.hypot(pts[:, 0], pts[:, 1])
        el = np.degrees(np.arctan2(pts[:, 2], horiz))
        return d._cloud_theta(pb, el, np.linalg.norm(pts, axis=1))
    ok = theta(2.0)
    assert ok is not None and abs(ok[1]) < Params().max_fit_slope
    assert theta(12.0) is None        # tan(12 deg) = 0.21 > max_fit_slope 0.12: never learn a slope from that plane


def test_no_imu_path_adapts_to_rough_floor_like_the_imu_path():
    """The same MAD estimator feeds the roughness EMA with and without IMU attitude."""
    d_imu, _ = _noisy_floor_run(0.012, att=(0.0, 0.0))
    d_no, _ = _noisy_floor_run(0.012, att=None)
    c_imu, _ = _noisy_floor_run(0.0, att=(0.0, 0.0))
    c_no, _ = _noisy_floor_run(0.0, att=None)
    print(d_imu._sig_f, d_no._sig_f, c_imu._sig_f, c_no._sig_f)
    for noisy, clean in ((d_imu, c_imu), (d_no, c_no)):
        assert noisy._sig_f > Params().rough_sigma0 > clean._sig_f
    assert abs(d_imu._sig_f - d_no._sig_f) < 0.002


def test_no_imu_thick_pile_false_cells_suppressed_by_roughness_adaptation():
    def pile(att, **kw):
        d = det(**kw)
        dg = Degrader(CONDITIONS['pile_thick'], 5)
        rng = np.random.default_rng(42)
        n = 0
        for i in range(120):
            x = i * 0.015
            pts, _ = scan(x, 0.0, 0.0, [], rng=rng)
            n += len(d.process(dg(pts), (x, 0.0, 0.0), i / 15., att).cells)
        return n
    off, on = pile(None, rough_adapt=False), pile(None, rough_adapt=True)
    assert off > 0 and on < off


def test_roughness_estimate_survives_imu_dropout():
    """_sig_f is shared by both fit paths: alternating IMU / no IMU must neither reset nor corrupt it."""
    d = det()
    rng = np.random.default_rng(72)
    seen = []
    for i in range(80):
        pts, _ = scan(0.0, 0.0, 0.0, [], rng=rng)
        u = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        pts = pts + u * rng.normal(0.0, 0.012, (len(pts), 1))
        d.process(pts, (0.0, 0.0, 0.0), i / 15., (0.0, 0.0) if (i // 10) % 2 == 0 else None)
        seen.append(d._sig_f)
    assert all(np.isfinite(seen)) and min(seen[30:]) > Params().rough_sigma0 and max(seen) < 0.02
