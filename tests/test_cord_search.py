"""oomwoo_near_field.cord_search: host-only synthetic tests (no ROS, no Gazebo).  Fixed seeds."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, '..', 'oomwoo_near_field', 'oomwoo_near_field')
sys.path.insert(0, PKG)
import cord_search as cs  # noqa: E402

HS = 0.046
EL = np.radians([-30.0, -21.4, -12.9, -4.3]); AZ = np.radians(-60 + 8 * np.arange(16))
D = HS / np.tan(-EL)                                           # floor distance of each row's central ray [m]
ZXY = np.stack([0.17 + D[:, None] * np.cos(AZ)[None, :], D[:, None] * np.sin(AZ)[None, :]], -1)   # (4,16,2) base frame
DT = 0.066; V = 0.2


def seg_dist(px, py, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L2 = float(d @ d)
    t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / L2, 0, 1)
    return np.hypot(px - (a[0] + t * d[0]), py - (a[1] + t * d[1]))


def drive(det, polylines=(), hc=0.008, width=0.02, sigma=0.0005, offsets=None, n=110, seed=0, ramp=None, off_one=None, x0=-0.17):
    rng = np.random.default_rng(seed)
    off = rng.normal(0, 0.0029, (4, 16)) if offsets is None else offsets
    if off_one is not None:
        off = off.copy(); off[off_one] += 0.02
    hits = []
    for i in range(n):
        x = x0 + V * DT * i; t = i * DT
        wx = x + ZXY[..., 0]; wy = ZXY[..., 1]
        h = off + rng.normal(0, sigma, (4, 16))
        for pl in polylines:
            for a, b in zip(pl[:-1], pl[1:]):
                h = h + np.where(seg_dist(wx, wy, a, b) < width / 2, hc, 0.0)
        if ramp is not None:
            h = h + ramp(t)
        hits.append(det.update(t, (x, 0.0, 0.0), ZXY, h))
    return hits


def peak(det, **kw):
    mx = 0.0
    det.cfg.threshold = None
    orig = det.update
    scores = []

    def upd(*a, **k):
        r = orig(*a, **k); scores.append(det.last_score); return r
    det.update = upd
    drive(det, **kw)
    return float(np.nanmax(scores)) if scores else 0.0


def test_import_does_not_load_ros():
    code = ('import sys; sys.path.insert(0, %r); import cord_search; '
            'assert "rclpy" not in sys.modules and "rospy" not in sys.modules and "cv2" not in sys.modules; print("ok")' % PKG)
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert out.stdout.strip() == 'ok', out.stderr


def test_calibration_then_ready():
    det = cs.CordSearch()
    drive(det, n=10)
    assert det.state == 'calibrating'
    drive(det, n=40)
    assert det.state == 'ready'


def test_empty_floor_scores_low_and_never_alarms():
    peaks = []
    for s in range(6):
        det = cs.CordSearch(); peaks.append(peak(det, seed=s, n=75))
    assert max(peaks) < 9.0, peaks
    det = cs.CordSearch(cs.CordSearchConfig(threshold=12.0))
    assert not any(drive(det, seed=3, n=75))


def test_straight_ridge_gives_hit_with_position_and_bearing():
    # cord across the path on the LEFT half only (y from 0.05 to 0.50), 0.95 m ahead of the start
    cord = [[(1.0, 0.05), (1.0, 0.5)]]
    det = cs.CordSearch(cs.CordSearchConfig(threshold=14.0))
    hits = [h for hs in drive(det, polylines=cord, n=75) for h in hs]
    assert hits, 'no hit on an 8 mm ridge on a quiet floor'
    h = max(hits, key=lambda q: q.score)            # best-scoring hit of the approach (the very first alarm can rest on 3 points)
    assert abs(h.x - 1.0) < 0.15 and 0.0 < h.y < 0.6
    assert h.bearing_rad > 0.0                      # left of the heading
    assert h.range_m > 0.1 and h.score >= 14.0
    assert 0.002 < h.height_m < 0.012               # uncalibrated height, but the right order
    # mirror image: right half -> negative bearing
    det = cs.CordSearch(cs.CordSearchConfig(threshold=14.0))
    hr = [h for hs in drive(det, polylines=[[(1.0, -0.5), (1.0, -0.05)]], n=75) for h in hs]
    assert hr and max(hr, key=lambda q: q.score).bearing_rad < 0.0


def test_v_shaped_cord_scores_above_best_single_line():
    v = [[(1.0, -0.3), (0.9, 0.0), (1.0, 0.3)]]
    s_line = peak(cs.CordSearch(cs.CordSearchConfig(chain_max_segments=1)), polylines=v, n=80, hc=0.004)
    s_chain = peak(cs.CordSearch(cs.CordSearchConfig(chain_max_segments=3)), polylines=v, n=80, hc=0.004)
    assert s_chain > s_line, (s_line, s_chain)
    cs_ = cs.CordSearch(cs.CordSearchConfig(chain_max_segments=3)); peak(cs_, polylines=v, n=80, hc=0.004)
    assert cs_.last_hit is None or cs_.last_hit.n_segments >= 1


def test_large_static_offset_on_one_zone_does_not_fire():
    base = []
    for s in range(4):
        base.append(peak(cs.CordSearch(), seed=s, n=75))
    withoff = [peak(cs.CordSearch(), seed=s, n=75, off_one=(3, 7)) for s in range(4)]       # +20 mm on a grazing-row zone
    assert max(withoff) < max(9.0, 1.3 * max(base)), (base, withoff)


def test_drift_guard_trips_on_ramp_and_recovers():
    cfg = cs.CordSearchConfig(threshold=14.0)
    det = cs.CordSearch(cfg); states = []
    orig = det.update

    def upd(*a, **k):
        r = orig(*a, **k); states.append(det.state); return r
    det.update = upd
    # ~5 mm/s (sd) zone-specific ramp for 2 s in the middle of the run -- a cord is also present
    rate = np.random.default_rng(9).normal(0, 1.0, (4, 16))        # zone-specific (not common-mode: row medians remove that)
    ramp = lambda t: 0.005 * rate * np.clip(t - 3.0, 0.0, 2.0)
    drive(det, polylines=[[(1.0, 0.05), (1.0, 0.5)]], n=110, ramp=ramp)
    assert 'drift_hold' in states
    assert det.drift_rate >= 0.0
    # slow quiet floor never trips
    det2 = cs.CordSearch(cfg); st2 = []
    o2 = det2.update

    def upd2(*a, **k):
        r = o2(*a, **k); st2.append(det2.state); return r
    det2.update = upd2
    drive(det2, n=110, seed=5)
    assert 'drift_hold' not in st2


def test_calibrate_threshold_known_quantile():
    rng = np.random.default_rng(0)
    x = rng.random(40000)
    f = cs.calibrate_threshold(x, 0.01)
    assert f.method == 'empirical' and f.reliable and abs(f.threshold - 0.99) < 0.01
    # exponential tail: P(X > t) = exp(-t); 1e-3 -> 6.9.  small sample -> extrapolated and flagged
    e = np.random.default_rng(1).exponential(size=2000)
    g = cs.calibrate_threshold(e, 1e-3)
    assert g.method == 'extrapolated' and not g.reliable and 5.0 < g.threshold < 9.0
    with pytest.raises(ValueError):
        cs.calibrate_threshold([1.0] * 5, 0.01)
    assert cs.fa_per_metre(0.01, 0.8) == pytest.approx(0.0125)


def test_zone_points_from_ranges_flat_floor_is_zero_height():
    el = np.radians([[-10.0] * 16] * 2); az = np.radians(np.linspace(-30, 30, 16))[None, :].repeat(2, 0)
    dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    rng_ = HS / -dirs[..., 2]
    xy, h = cs.zone_points_from_ranges(rng_, dirs, (0.17, 0.0, HS), (0.0, 0.0, 0.0))
    assert xy.shape == (2, 16, 2) and np.allclose(h, 0.0, atol=1e-9)


# ------------------------------------------------------------------ round 2: level-aware classification
def _profile(shape, n=900, sigma=0.0005, seed=0, side_cut=None):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.15, 0.15, n)
    if side_cut == 'right':
        q = q[q < 0.03]
    if shape == 'floor':
        r = np.zeros_like(q)
    elif shape == 'cord':
        r = np.where(np.abs(q) < 0.007, 0.006, 0.0)
    elif shape == 'bar':
        r = np.where(np.abs(q) < 0.03, 0.006, 0.0)
    elif shape == 'step':
        r = np.where(q > 0.01, 0.004, 0.0)
    return q, r + rng.normal(0, sigma, len(q))


@pytest.mark.parametrize('shape,expect', [('cord', 'cord'), ('bar', 'bar'), ('step', 'step')])
def test_profile_classes(shape, expect):
    q, r = _profile(shape)
    assert cs.classify_profile(q, r, cs.CordSearchConfig())['kind'] == expect


def test_profile_unseen_far_side_is_unknown_not_a_guess():
    for shape in ('cord', 'step', 'bar'):
        q, r = _profile(shape, side_cut='right')
        res = cs.classify_profile(q, r, cs.CordSearchConfig())
        assert res['kind'] == 'unknown' and 'unseen' in res['why']


def test_profile_floor_and_noise_are_unknown():
    q, r = _profile('floor')
    assert cs.classify_profile(q, r, cs.CordSearchConfig())['kind'] == 'unknown'
    q, r = _profile('cord', sigma=0.01)               # signal buried in noise
    assert cs.classify_profile(q, r, cs.CordSearchConfig())['kind'] == 'unknown'


def test_profile_ignores_global_level_offset_and_uses_no_extent():
    q, r = _profile('cord', seed=3)
    a = cs.classify_profile(q, r + 0.002, cs.CordSearchConfig())['kind']
    b = cs.classify_profile(q, r, cs.CordSearchConfig())['kind']
    assert a == b == 'cord'


def test_hit_is_classified_and_long_cord_is_never_called_step_or_bar():
    det = cs.CordSearch(cs.CordSearchConfig(threshold=14.0))
    hits = [h for hs in drive(det, polylines=[[(1.0, -6.0), (1.0, 6.0)]], n=90) for h in hs]     # both ends far outside the field of view
    assert hits and all(h.kind in ('cord', 'unknown', 'step', 'bar') for h in hits)
    assert not any(h.kind in ('step', 'bar') for h in hits[-2:])


# ------------------------------------------------------------------ round 4: opt-in offset calibration, row_fit
def _cal_cfg(**kw):
    return cs.CordSearchConfig(offset_cal=True, **kw)


def test_offset_cal_default_off_and_startup_sets_offsets():
    assert cs.CordSearchConfig().offset_cal is False and cs.CordSearchConfig().row_fit == 'median'
    det = cs.CordSearch(_cal_cfg()); drive(det, n=40, seed=2)
    assert det.state == 'ready' and det._cal_off is not None and det._cal_off.shape == (64,)


def test_offset_cal_contaminated_startup_is_slowly_corrected_not_frozen_in():
    # a 6 mm bump sits under zone (3,7) during the whole (stationary) startup; then it is gone and the robot drives on
    det = cs.CordSearch(_cal_cfg(calib_frames=30)); rng = np.random.default_rng(1); z = 3 * 16 + 7
    for i in range(30):
        h = rng.normal(0, 0.0005, (4, 16)); h[3, 7] += 0.006
        det.update(i * DT, (-0.17, 0.0, 0.0), ZXY, h)
    c0 = float(det._cal_off[z])
    assert c0 > 0.004                                                       # the contaminated startup is in the offset
    for i in range(30, 30 + 200):
        det.update(i * DT, (-0.17 + V * DT * (i - 30), 0.0, 0.0), ZXY, rng.normal(0, 0.0005, (4, 16)))
    assert det._cal_off[z] < c0 - 0.0015                                    # and it decays while moving over clean floor (clipped innovations: slowly)


def test_offset_cal_frozen_while_stationary_or_candidate_active():
    det = cs.CordSearch(_cal_cfg(calib_frames=10)); rng = np.random.default_rng(0); off = rng.normal(0, 0.0029, (4, 16))
    for i in range(20): det.update(i * DT, (-0.17 + V * DT * i, 0.0, 0.0), ZXY, off + rng.normal(0, 0.0005, (4, 16)))
    x_last = -0.17 + V * DT * 19; before = det._cal_off.copy()
    for i in range(20, 60): det.update(i * DT, (x_last, 0.0, 0.0), ZXY, off + 0.003 + rng.normal(0, 0.0005, (4, 16)))      # stationary: no refit
    assert np.allclose(det._cal_off, before)
    det._freeze_until = 1e9
    for i in range(60, 100): det.update(i * DT, (x_last + V * DT * (i - 59), 0.0, 0.0), ZXY, off + 0.003)                  # moving but frozen
    assert np.allclose(det._cal_off, before)


def test_row_fit_linear_removes_roll_like_trend_that_median_leaves():
    def tilt(t):
        return 0.004 * math.sin(2 * math.pi * t / 3.0) * (np.arange(16) - 7.5)[None, :] / 7.5
    pm = max(peak(cs.CordSearch(cs.CordSearchConfig(row_fit='median')), ramp=tilt, seed=s, n=75) for s in range(3))
    pl = max(peak(cs.CordSearch(cs.CordSearchConfig(row_fit='linear')), ramp=tilt, seed=s, n=75) for s in range(3))
    assert pl < pm
