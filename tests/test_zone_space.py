# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""zone_space.py: per-zone heights vs a stored table, noise-aware threshold, timestamp persistence, two-target rule, attitude model,
cold start, bounded slow offset, world-frame latch."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402

H = 67.0
COL = np.arange(64) % 8


def _table():
    """level table: ring depths 134 / 186 / 275 mm in cols 0-2 (bench values), NaN above."""
    t = np.full(64, np.nan)
    for c, d in enumerate((134.0, 186.0, 275.0)):
        t[COL == c] = d
    return t


def _frame(depth0, nt=1, depth1=np.nan, status0=5, status1=5):
    D = np.stack([np.asarray(depth0, float), np.full(64, depth1, float) if np.isscalar(depth1) else depth1], 1)
    S = np.stack([np.full(64, status0, float), np.full(64, status1, float)], 1)
    return D, S, np.full(64, nt, float)


def _raised(table, zone, h_mm):
    d = np.where(np.isfinite(table), table, 2000.0)
    d = d.copy()
    d[zone] = table[zone] * (1 - h_mm / H)
    return d


def _det(**kw):
    sp = dict(cold_s=0.0)
    sp.update(kw)
    return zs.ZoneSpaceDetector(_table(), sp)


def test_parse_spec():
    assert zs.parse_spec('') is None and zs.parse_spec('off') is None
    assert zs.parse_spec('on') == zs.DEFAULTS
    assert zs.parse_spec('n=4,T0=12')['n'] == 4.0
    for bad in ('x=1', 'n=0', 'n=1.5', 'mode2=3', 'gap=0', 'T0=0', 'offset_max=-1', 'n2=nan'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)


def test_flat_floor_never_hot():
    det = _det()
    t = _table()
    for i in range(30):
        D, S, NT = _frame(np.where(np.isfinite(t), t, 2000.0))
        r = det.process(i / 15, D, S, NT)
        assert not r.hot.any() and not r.stop
    assert np.nanmax(np.abs(r.height_mm)) < 1e-9


def test_persistence_n_frames_and_threshold():
    det = _det()
    t = _table()
    z = 1 * 8 + 1                                         # ring 1, sigma ~1 mm -> threshold T0 = 10
    out = []
    for i in range(5):
        D, S, NT = _frame(_raised(t, z, 12.0))
        out.append(det.process(i / 15, D, S, NT).stop)
    assert out == [False, False, True, True, True]
    det.reset()
    for i in range(6):                                    # 9 mm: below T0
        D, S, NT = _frame(_raised(t, z, 9.0))
        assert not det.process(i / 15, D, S, NT).stop


def test_far_ring_threshold_follows_noise():
    det = _det()
    t = _table()
    t2 = t.copy(); t2[COL == 2] = 310.0                   # far ring at 310 mm: sigma ~4.9 -> threshold ~14.6 mm
    det = zs.ZoneSpaceDetector(t2, dict(cold_s=0.0))
    z = 3 * 8 + 2
    for i in range(6):
        D, S, NT = _frame(_raised(t2, z, 13.0))
        assert not det.process(i / 15, D, S, NT).stop
    for i in range(6, 9):
        D, S, NT = _frame(_raised(t2, z, 16.0))
        r = det.process(i / 15, D, S, NT)
    assert r.stop


def test_gap_and_rewind_restart_run():
    det = _det()
    t = _table()
    z = 9
    D, S, NT = _frame(_raised(t, z, 15.0))
    det.process(0.0, D, S, NT); det.process(0.066, D, S, NT)
    assert not det.process(0.5, D, S, NT).stop            # gap 0.43 s > 0.3 s: run restarts at 1
    det.process(0.566, D, S, NT)
    assert det.process(0.633, D, S, NT).stop
    assert not det.process(0.600, D, S, NT).stop          # clock went back: restart


def test_two_target_run_needs_n2_and_flag_sticks():
    det = _det()                                          # mode2 persist, n2 = 6
    t = _table()
    z = 3 * 8 + 2
    res = []
    for i in range(7):
        d0 = _raised(t, z, 20.0)
        if i == 0:                                        # first frame two-target with the floor behind, then nt = 1 (stale slot 1)
            D, S, NT = _frame(d0, nt=2, depth1=t[z] + 30)
        else:
            D, S, NT = _frame(d0, nt=1, depth1=t[z] + 30)
        res.append(det.process(i / 15, D, S, NT).stop)
    assert res == [False] * 5 + [True, True]
    det = _det(mode2=2.0)
    D, S, NT = _frame(_raised(t, z, 20.0), nt=2, depth1=t[z] + 30)
    assert not any(det.process(i / 15, D, S, NT).stop for i in range(6))
    det = _det()                                          # slot 1 well IN FRONT of the floor: not the crosstalk signature
    D, S, NT = _frame(_raised(t, z, 20.0), nt=2, depth1=t[z] - 60)
    assert [det.process(i / 15, D, S, NT).stop for i in range(3)] == [False, False, True]


def test_status_filter_and_floor_zones_only():
    t = _table()
    z = 10
    det = _det(st12=0.0)
    D, S, NT = _frame(_raised(t, z, 20.0), status0=12)
    assert not any(det.process(i / 15, D, S, NT).stop for i in range(5))
    det = _det()
    assert [det.process(i / 15, D, S, NT).stop for i in range(3)] == [False, False, True]
    det = _det()
    d = np.where(np.isfinite(t), t, 2000.0); d[3 * 8 + 4] = 50.0     # an upper zone (col 4) close: ignored
    D, S, NT = _frame(d)
    assert not any(det.process(i / 15, D, S, NT).stop for i in range(5))


def test_attitude_model_and_cold_start():
    t = _table()
    pitch, roll = math.radians(1.5), math.radians(-1.0)
    seen = zs.expected_depth(t, H, pitch, roll)            # what the sensor reads on flat floor at this attitude
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.5))
    for i in range(12):
        D, S, NT = _frame(np.where(np.isfinite(seen), seen, 2000.0))
        r = det.process(i / 15, D, S, NT, attitude=(pitch, roll))
    assert r.cold == 'ok' and not r.stop and np.nanmax(np.abs(r.height_mm)) < 1e-6
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.5))       # same floor, attitude unknown -> table mismatch -> refuse to drive
    for i in range(12):
        r = det.process(i / 15, D, S, NT)
    assert r.cold == 'refused' and r.stop
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.5))       # bad IMU value: frame is 'unknown' -> stop, no crash
    r = det.process(0.0, D, S, NT, attitude=(float('nan'), 0.0))
    assert r.state == 'unknown' and r.stop


def test_slow_offset_only_while_moving_and_bounded():
    t = _table()
    d = t * (1 - 2.0 / H)                                 # whole floor 2 mm higher than the table (carpet pile)
    D, S, NT = _frame(np.where(np.isfinite(t), d, 2000.0))
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.0, offset_max=3.0, offset_a=0.2))
    for i in range(50):
        r = det.process(i / 15, D, S, NT, moving=False)
    assert np.allclose(r.offset_mm, 0.0)
    for i in range(50, 120):
        r = det.process(i / 15, D, S, NT, moving=True)
    assert np.allclose(r.offset_mm, 2.0, atol=0.05)
    d = t * (1 - 8.0 / H)
    D, S, NT = _frame(np.where(np.isfinite(t), d, 2000.0))
    for i in range(120, 250):
        r = det.process(i / 15, D, S, NT, moving=True)
    assert np.all(np.abs(r.offset_mm) <= 3.0 + 1e-9)


def test_latch_holds_through_blind_range_and_releases():
    t = _table()
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.0))
    z = 3 * 8 + 1                                         # straight ahead, ring 1 (~0.19 m from the sensor)
    D, S, NT = _frame(_raised(t, z, 20.0))
    for i in range(3):
        r = det.process(i / 15, D, S, NT, pose=(0.0, 0.0, 0.0))
    assert r.stop and r.nearest_x_m == pytest.approx(0.1745 + D[z, 0] / 1000, abs=1e-6)
    Df, Sf, NTf = _frame(np.where(np.isfinite(t), t, 2000.0))       # object now under the sensor (blind): floor everywhere
    r = det.process(0.25, Df, Sf, NTf, pose=(0.10, 0.0, 0.0))
    assert r.stop and r.latched and not r.confirmed.any()
    r = det.process(0.35, Df, Sf, NTf, pose=(0.10, 0.0, math.pi / 2))  # turned 90 deg: object out of the corridor
    assert not r.stop
    det2 = zs.ZoneSpaceDetector(t, dict(cold_s=0.0))      # no pose and latch_nopose_s 0: no latch
    for i in range(3):
        det2.process(i / 15, D, S, NT)
    assert not det2.process(0.25, Df, Sf, NTf).stop


def _floor(t):
    return _frame(np.where(np.isfinite(t), t, 2000.0))


def test_warming_is_an_interlock_and_refusal_clears():
    t = _table()
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.5))
    D, S, NT = _floor(t)
    r = det.process(0.0, D, S, NT)
    assert r.state == 'warming' and r.stop and not r.evidence
    for i in range(1, 10):
        r = det.process(i / 15, D, S, NT)
    assert r.state == 'ok' and not r.stop
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.5))       # a crosswise sock covers ring 1 at power-on -> refused ...
    d = np.where(np.isfinite(t), t, 2000.0).copy(); d[COL == 1] *= (1 - 15 / H)
    Ds, Ss, NTs = _frame(d)
    for i in range(10):
        r = det.process(i / 15, Ds, Ss, NTs)
    assert r.state == 'refused' and r.stop
    for i in range(10, 30):                               # ... and clears once the floor agrees again for cold_s
        r = det.process(i / 15, D, S, NT)
    assert r.state == 'ok' and not r.stop


def test_bad_inputs_are_unknown():
    t = _table()
    det = _det()
    D, S, NT = _frame(_raised(t, 9, 20.0))
    det.process(0.0, D, S, NT); det.process(0.066, D, S, NT)
    r = det.process(float('nan'), D, S, NT)               # NaN time: unknown, and the run restarts
    assert r.state == 'unknown' and r.stop and not r.evidence
    assert not det.process(0.133, D, S, NT).evidence
    det = _det()                                          # stale slot 0 with nt = 0 is not a return
    D0, S0, _ = _frame(_raised(t, 9, 20.0))
    NT0 = np.ones(64); NT0[9] = 0
    assert not any(det.process(i / 15, D0, S0, NT0).evidence for i in range(5))
    det = _det()                                          # all floor returns lost: unknown after blind_s
    Dn, Sn, NTn = _frame(np.full(64, np.nan), status0=255)
    r = [det.process(i / 15, Dn, Sn, NTn) for i in range(8)]
    assert r[0].state == 'ok' and r[-1].state == 'unknown' and r[-1].stop


def test_confirmation_is_not_revoked_by_a_late_second_target():
    t = _table()
    det = _det()
    z = 3 * 8 + 2
    out = []
    for i in range(7):
        D, S, NT = _frame(_raised(t, z, 20.0), nt=2 if i == 3 else 1, depth1=t[z] + 30)
        out.append(det.process(i / 15, D, S, NT).evidence)
    assert out == [False, False, True, True, True, True, True]


def test_skipped_frame_id_restarts_run():
    t = _table()
    det = _det()
    D, S, NT = _frame(_raised(t, 9, 20.0))
    det.process(0.0, D, S, NT, frame=10); det.process(0.067, D, S, NT, frame=11)
    assert not det.process(0.201, D, S, NT, frame=13).evidence      # frame 12 missing
    det.process(0.268, D, S, NT, frame=14)
    assert det.process(0.335, D, S, NT, frame=15).evidence


def test_latch_survives_pose_loss_and_turning_over_the_object():
    t = _table()
    z = 3 * 8 + 1
    D, S, NT = _frame(_raised(t, z, 20.0))
    Df, Sf, NTf = _floor(t)
    det = zs.ZoneSpaceDetector(t, dict(cold_s=0.0))
    for i in range(3):
        det.process(i / 15, D, S, NT, pose=(0.0, 0.0, 0.0))
    assert det.process(0.25, Df, Sf, NTf, pose=None).stop             # pose fault: hold
    assert det.process(0.30, Df, Sf, NTf, pose=(0.0, 0.0, 0.0)).stop  # pose back: still held
    x_obj = 0.1745 + D[z, 0] / 1000
    r = det.process(0.4, Df, Sf, NTf, pose=(x_obj - 0.10, 0.0, math.pi))   # 100 mm from base_link, turned 180 deg: under the robot
    assert r.stop and r.latched
    r = det.process(0.5, Df, Sf, NTf, pose=(x_obj - 0.40, 0.0, math.pi))   # drove 0.4 m away: released
    assert not r.stop


def test_attitude_model_against_exact_geometry():
    """Independent check: exact ray/plane intersection for a pitched and rolled sensor vs the small-angle inverse-depth model."""
    az, el = zs.zone_dirs()
    tilt0 = math.radians(-20.0)                           # the floor rings look down; exact level table from geometry
    uz = np.tan(el + tilt0) / np.cos(az)
    t = np.where(COL <= 2, -H / uz, np.nan)
    for p_deg, r_deg in ((2.0, 0.0), (0.0, 2.0), (-1.5, 1.0)):
        p, r = math.radians(p_deg), math.radians(r_deg)
        up = np.array([math.sin(p) * math.cos(r), math.sin(r), math.cos(p) * math.cos(r)])  # world up in the sensor frame
        n_u = up[0] + up[1] * np.tan(az) + up[2] * uz
        exact = np.where(COL <= 2, -H / n_u, np.nan)
        model = zs.expected_depth(t, H, p, r)
        h_err = H * (1 - exact / model)
        assert np.nanmax(np.abs(h_err)) < 0.3, (p_deg, r_deg, np.nanmax(np.abs(h_err)))


def test_cold_start_tolerance_is_tighter_on_the_blind_side():
    t = _table()
    for dh, want in ((3.0, 'ok'), (-3.0, 'refused'), (-1.5, 'ok'), (5.0, 'refused')):
        d = np.where(np.isfinite(t), t * (1 - dh / H), 2000.0)
        D, S, NT = _frame(d)
        det = zs.ZoneSpaceDetector(t, dict(cold_s=0.5))
        for i in range(10):
            r = det.process(i / 15, D, S, NT)
        assert r.state == want, (dh, r.state)


def test_pivot_lever_arm():
    t = _table()
    p = math.radians(1.0)
    seen = zs.expected_depth(t, H, p, 0.0, 1000 * 0.1745 * math.sin(p))   # nose up 1 deg about an axle 0.1745 m behind the sensor
    D, S, NT = _frame(np.where(np.isfinite(seen), seen, 2000.0))
    r0 = zs.ZoneSpaceDetector(t, dict(cold_s=0.0)).process(0.0, D, S, NT, attitude=(p, 0.0))
    r1 = zs.ZoneSpaceDetector(t, dict(cold_s=0.0, pivot_x=0.1745)).process(0.0, D, S, NT, attitude=(p, 0.0))
    assert np.nanmax(np.abs(r1.height_mm)) < 1e-6 and np.nanmin(r0.height_mm) < -2.5


# ---------------------------------------------------------------------------------------------------------------- round 35 options
def _tilted(pitch_deg, roll_deg=0.0, gain_far=1.0):
    """floor depths for a tilted sensor: the plane model, far ring responding with gain_far (as on the bench)."""
    t = _table()
    g = np.where(COL == 2, gain_far, 1.0)
    az = zs.zone_dirs()[0]
    inv = 1 / t - g * (math.sin(math.radians(pitch_deg)) / H + math.sin(math.radians(roll_deg)) * np.tan(az) / H)
    return np.where(np.isfinite(t), 1 / inv, 2000.0)


def test_r35_profile_and_defaults_unchanged():
    on = zs.parse_spec('on')
    assert on['far_gain'] == 1.0 and on['gauge'] == 0.0 and on['sig_gate'] == 0.0 and on['caution_T'] == 0.0 and on['fast_T'] == 0.0
    r = zs.parse_spec('r35')
    for k_, v in zs.PROFILES['r35'].items():
        assert r[k_] == v
    assert zs.parse_spec('r35,fast_T=0')['fast_T'] == 0.0 and zs.parse_spec('r35,fast_T=0')['gauge'] == 1.0
    assert zs.parse_spec('on,n=4')['n'] == 4.0
    for bad in ('gauge=2', 'far_gain=-1', 'caution_w=0', 'caution_w=9', 'caution_nf=2.5', 'xstop=2', 'gauge_a=0'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)


def test_far_gain_scales_only_far_ring_tilt():
    t = _table()
    g = np.where(COL == 2, 0.7, 1.0)
    p = math.radians(1.0)
    full = zs.expected_depth(t, H, p, 0.0)
    part = zs.expected_depth(t, H, p, 0.0, gain=g)
    assert np.allclose(full[COL == 0], part[COL == 0]) and np.allclose(full[COL == 1], part[COL == 1])
    lvl = zs.expected_depth(t, H)
    assert np.allclose((1 / part - 1 / lvl)[COL == 2], 0.7 * (1 / full - 1 / lvl)[COL == 2])


def test_gauge_learns_tilt_without_imu():
    D0 = _tilted(1.5, 0.5, gain_far=0.7)
    det_off = _det()
    det_on = _det(gauge=1.0, far_gain=0.7)
    for i in range(40):
        D, S, NT = _frame(D0)
        r_off = det_off.process(i / 15, D, S, NT)
        r_on = det_on.process(i / 15, D, S, NT)
    pd, rd = r_on.gauge_deg
    assert abs(pd - 1.5) < 0.05 and abs(rd - 0.5) < 0.05
    assert np.nanmax(np.abs(r_on.height_mm)) < 0.3 and not r_on.stop
    assert np.nanmin(r_off.height_mm) < -3.0                   # the table alone would be 3+ mm off


def test_gauge_freezes_while_something_is_raised():
    t = _table()
    det = _det(gauge=1.0)
    lvl = np.where(np.isfinite(t), t, 2000.0)
    for i in range(20):
        det.process(i / 15, *_frame(lvl))
    g0 = det.gauge_deg()
    # a crosswise strip 7 mm high fills the mid ring: never learned as tilt
    d = lvl.copy(); d[COL == 1] = t[COL == 1] * (1 - 7.0 / H)
    for i in range(20, 60):
        r = det.process(i / 15, *_frame(d))
    assert det.gauge_deg() == g0 and r.evidence is False and np.nanmedian(r.height_mm[COL == 1]) > 6.5
    # after the first fit, an object in the far ring alone also freezes it
    d = lvl.copy(); d[2] = t[2] * (1 - 8.0 / H)
    for i in range(60, 80):
        det.process(i / 15, *_frame(d))
    assert det.gauge_deg() == g0


def test_gauge_first_fit_ignores_a_raised_far_ring_and_rejects_large_tilt():
    det = _det(gauge=1.0)
    D0 = _tilted(-1.5)                                         # floor nearer: the far ring reads ~+6 mm against the table
    r = det.process(0.0, *_frame(D0))
    assert np.nanmax(r.height_mm[COL == 2]) >= 6.0
    for i in range(1, 30):
        r = det.process(i / 15, *_frame(D0))
    assert abs(det.gauge_deg()[0] + 1.5) < 0.05
    big = _det(gauge=1.0, gauge_max=3.0)
    for i in range(10):
        big.process(i / 15, *_frame(_tilted(4.0)))
    assert big.gauge_deg() is None


def test_gauge_imu_bias_cancels_and_imu_changes_are_used_when_enabled():
    D0 = _tilted(1.0)
    det = _det(gauge=1.0, imu_delta=1.0)
    bias = math.radians(2.0)                                   # IMU off by 2 deg: harmless, only changes are used
    for i in range(40):
        r = det.process(i / 15, *_frame(D0), attitude=(math.radians(1.0) + bias, 0.0))
    assert np.nanmax(np.abs(r.height_mm)) < 0.3
    # sudden nose-down 1 deg with a raised zone (gauge frozen): the IMU change keeps the floor at ~0 mm
    D1 = _tilted(0.0)
    D1[0] = _table()[0] * (1 - 12.0 / H)
    r = det.process(40 / 15, *_frame(D1), attitude=(bias, 0.0))
    fl = np.isfinite(_table()) & (np.arange(64) != 0)
    assert np.nanmax(np.abs(r.height_mm[fl])) < 0.5


def test_imu_cross_check_flags_disagreement():
    D0 = _tilted(0.0)
    det = _det(gauge=1.0, xtol=1.0, xtol_s=0.5)
    det2 = _det(gauge=1.0, xtol=1.0, xtol_s=0.5, xstop=1.0)
    for i in range(10):                                        # agree at first
        r = det.process(i / 15, *_frame(D0), attitude=(0.0, 0.0)); det2.process(i / 15, *_frame(D0), attitude=(0.0, 0.0))
    assert not r.att_fault
    for i in range(10, 40):                                    # IMU jumps +-2 deg frame to frame while the floor stays still
        a = (math.radians(2.0 if i % 2 else -2.0), 0.0)
        r = det.process(i / 15, *_frame(D0), attitude=a); r2 = det2.process(i / 15, *_frame(D0), attitude=a)
    assert r.att_fault and r.state == 'ok' and not r.stop      # report-only by default ...
    assert np.nanmax(np.abs(r.height_mm)) < 0.5                # ... and the bad IMU changes are not used
    assert r2.att_fault and r2.state == 'unknown' and r2.stop
    for i in range(40, 80):                                    # IMU steady again (new offset): it agrees and the fault clears
        a = (math.radians(1.0), 0.0)
        r = det.process(i / 15, *_frame(D0), attitude=a); r2 = det2.process(i / 15, *_frame(D0), attitude=a)
    assert not r.att_fault and not r2.stop


def test_sigma_gate_only_far_ring():
    t = _table()
    det = _det(sig_gate=11.0)
    d = _raised(t, 2, 15.0)                                    # a far-ring zone ...
    d[1] = t[1] * (1 - 15.0 / H)                               # a mid-ring zone too
    sg = np.full(64, 20.0)
    for i in range(5):
        D, S, NT = _frame(d)
        r = det.process(i / 15, D, S, NT, sigma=sg)
    assert not np.isfinite(r.height_mm[2]) and r.confirmed[1] and not r.confirmed[2]
    r = _det(sig_gate=11.0)
    for i in range(5):
        D, S, NT = _frame(d)
        rr = r.process(i / 15, D, S, NT, sigma=np.full(64, 5.0))
    assert rr.confirmed[2]


def test_caution_is_a_slow_down_not_a_stop():
    t = _table()
    det = _det(caution_T=6.0)
    d = np.where(np.isfinite(t), t, 2000.0).copy()
    for z in (1 + 8 * 2, 1 + 8 * 3, 1 + 8 * 4):                 # 3 neighbouring mid-ring zones at 7 mm (below the 10 mm stop)
        d[z] = t[z] * (1 - 7.0 / H)
    out = []
    for i in range(8):
        out.append(det.process(i / 15, *_frame(d)))
    assert [o.caution for o in out] == [False] * 4 + [True] * 4
    assert not any(o.stop for o in out) and all(o.slow == o.caution for o in out)
    one = _det(caution_T=6.0)
    d1 = np.where(np.isfinite(t), t, 2000.0).copy(); d1[1 + 8 * 3] = t[1 + 8 * 3] * (1 - 7.0 / H)
    for i in range(8):
        r = one.process(i / 15, *_frame(d1))
    assert not r.caution                                       # one zone alone averages to ~2.3 mm


def test_fast_confirm_needs_two_neighbouring_single_target_zones():
    t = _table()
    lvl = np.where(np.isfinite(t), t, 2000.0)
    pair = lvl.copy()
    for z in (1 + 8 * 3, 1 + 8 * 4):
        pair[z] = t[z] * (1 - 16.0 / H)
    r = _det(fast_T=14.0).process(0.0, *_frame(pair))
    assert r.evidence and r.fast and r.confirmed[1 + 8 * 3] and r.confirmed[1 + 8 * 4]
    apart = lvl.copy()
    for z in (1 + 8 * 1, 1 + 8 * 4):
        apart[z] = t[z] * (1 - 16.0 / H)
    assert not _det(fast_T=14.0).process(0.0, *_frame(apart)).evidence
    low = lvl.copy()
    for z in (1 + 8 * 3, 1 + 8 * 4):
        low[z] = t[z] * (1 - 12.0 / H)
    assert not _det(fast_T=14.0).process(0.0, *_frame(low)).evidence
    D, S, NT = _frame(pair, nt=2, depth1=400.0)                 # floor behind both: crosstalk signature, no fast confirm
    assert not _det(fast_T=14.0).process(0.0, D, S, NT).evidence
    assert not _det().process(0.0, *_frame(pair)).evidence      # off by default: needs n frames


def test_gauge_does_not_learn_a_slowly_rising_object():
    """near+mid ramp 0 -> 11 mm over 600 frames, far ring unchanged.  Without the far-ring check all of it was
    learned as tilt (no stop, no caution).  With it at most ~2 mm is absorbed: 11 mm still slows, 13 mm stops."""
    t = _table()
    lvl = np.where(np.isfinite(t), t, 2000.0)
    for top, want_stop in ((11.0, False), (13.0, True)):
        det = _det(gauge=1.0, caution_T=6.0)
        for i in range(30):
            det.process(i / 15, *_frame(lvl))
        for k in range(750):
            d = lvl.copy(); m = COL <= 1
            d[m] = t[m] * (1 - top * min(1.0, k / 600) / H)
            r = det.process((30 + k) / 15, *_frame(d))
        assert r.caution and r.evidence == want_stop
        assert np.nanmedian(r.height_mm[COL <= 1]) > top - 2.0
    old = _det(gauge=1.0, caution_T=6.0, gauge_far_tol=1000.0, gauge_far_min=0.0)   # the earlier rule, for contrast
    for i in range(30):
        old.process(i / 15, *_frame(lvl))
    for k in range(750):
        d = lvl.copy(); m = COL <= 1
        d[m] = t[m] * (1 - 11.0 * min(1.0, k / 600) / H)
        r = old.process((30 + k) / 15, *_frame(d))
    assert not r.caution and not r.evidence


def test_gauge_fit_uses_the_height_adjusted_reference():
    t = _table()
    det = _det(gauge=1.0)
    d = np.where(np.isfinite(t), zs.expected_depth(t, H, dH=3.0), 2000.0)   # exact floor 3 mm higher, dH passed in
    for i in range(40):
        r = det.process(i / 15, *_frame(d), dH=3.0)
    assert abs(det.gauge_deg()[0]) < 0.05 and np.nanmax(np.abs(r.height_mm)) < 0.3


def test_fast_confirm_respects_the_runs_two_target_history():
    t = _table()
    pair = np.where(np.isfinite(t), t, 2000.0).copy()
    for z in (1 + 8 * 3, 1 + 8 * 4):
        pair[z] = t[z] * (1 - 16.0 / H)
    det = _det(fast_T=14.0)
    D, S, NT = _frame(pair, nt=2, depth1=400.0)
    assert not det.process(0.0, D, S, NT).evidence
    assert not det.process(1 / 15, *_frame(pair)).evidence     # slot 1 stale now, but this run showed crosstalk: wait for n2


def test_caution_accepts_exactly_two_thirds_valid():
    t = _table()
    det = _det(caution_T=6.0, caution_w=3.0, caution_nf=5.0)
    zones = (1 + 8 * 2, 1 + 8 * 3, 1 + 8 * 4)
    for i in range(5):
        d = np.where(np.isfinite(t), t, 2000.0).copy()
        for z in zones:
            d[z] = t[z] * (1 - 7.0 / H)
        D, S, NT = _frame(d)
        if i >= 3:                                             # 10 of the 15 readings valid
            S[list(zones)[:3 if i == 3 else 2], 0] = 0
        r = det.process(i / 15, D, S, NT)
    assert r.caution and abs(r.caution_mm - 7.0) < 0.1


def test_blind_ring_is_a_slow_down():
    t = _table()
    det = _det(ring_min=3.0)
    lvl = np.where(np.isfinite(t), t, 2000.0)
    out = []
    for i in range(10):
        D, S, NT = _frame(lvl)
        S[COL == 2, 0] = 0                                     # the far ring returns nothing usable
        out.append(det.process(i / 15, D, S, NT))
    assert not out[0].caution and out[-1].caution and out[-1].ring_blind and not out[-1].stop


def test_spec_on_latches_after_a_late_two_target_frame():  # 'on' must match round 34
    t = _table()
    det = _det()
    z = 3 * 8 + 1
    for i in range(3):                                               # confirmed on frame 3, no pose yet
        r = det.process(i / 15, *_frame(_raised(t, z, 20.0)))
    assert r.stop
    r = det.process(3 / 15, *_frame(_raised(t, z, 20.0), nt=2, depth1=t[z] + 30), pose=(0.0, 0.0, 0.0))   # late 2nd target + pose
    assert r.stop and r.latched
    r = det.process(4 / 15, *_floor(t), pose=(0.02, 0.0, 0.0))
    assert r.stop and r.latched


def test_one_big_tilt_fit_does_not_leave_the_unknown_timer_running():
    t = _table()
    det = _det(**dict(zs.PROFILES['r35']))
    for i in range(10):
        det.process(i / 15, *_floor(t))
    assert det.gauge_deg() is not None
    det.process(10 / 15, *_frame(_tilted(4.0)))                     # one +4 deg frame
    d = _raised(t, 3 * 8 + 1, 7.0)                                   # then level floor that gives no gauge update (7 mm item)
    states = [det.process((11 + i) / 15, *_frame(d)).state for i in range(20)]
    assert 'unknown' not in states
    held = _det(**dict(zs.PROFILES['r35']))                          # a held out-of-range tilt still goes unknown
    for i in range(10):
        held.process(i / 15, *_floor(t))
    states = [held.process((10 + i) / 15, *_frame(_tilted(4.0))).state for i in range(10)]
    assert states[-1] == 'unknown'
    obj = _det(**dict(zs.PROFILES['r35']))                           # with a 12 mm object in view (no quiet frame): a slow-down
    for i in range(10):
        obj.process(i / 15, *_floor(t))
    d = _tilted(4.0); d[3 * 8 + 1] *= 1 - 12.0 / H
    rs = [obj.process((10 + i) / 15, *_frame(d)) for i in range(10)]
    assert rs[-1].tilt_caution and rs[-1].slow and rs[-1].state != 'unknown'


def test_rug_edge_along_one_side_is_not_a_tilt_stop():           # an 8 mm raise in rows 6-7 fits as ~3.5 deg roll
    t = _table()
    det = _det(**dict(zs.PROFILES['r35']))
    for i in range(10):
        det.process(i / 15, *_floor(t))
    d = np.where(np.isfinite(t), t, 2000.0).copy()
    for z in range(48, 64):
        if COL[z] <= 2:
            d[z] = t[z] * (1 - 8.0 / H)
    rs = [det.process((10 + i) / 15, *_frame(d)) for i in range(150)]
    assert not any(r.state == 'unknown' for r in rs) and not any(r.evidence for r in rs)


def test_sigma_gated_hold_is_time_limited():
    t = _table()
    z = 3 * 8 + 2                                                    # far ring
    d = _raised(t, z, 20.0)

    def run(**kw):
        det = _det(sig_gate=11.0, **kw)
        stops = 0
        for i in range(150):                                         # gated every frame except one 20 mm spike per second
            sg = np.full(64, 5.0)
            if i % 15:
                sg[z] = 20.0
            r = det.process(i / 15, *_frame(d), sigma=sg)
            stops += r.stop
        return stops
    assert run(gate_hold_s=0.3) == 0
    assert run() > 0                                                 # unlimited hold (gate_hold_s 0) is the old behaviour
    det = _det(sig_gate=11.0, gate_hold_s=0.3, gate_conf_hold_s=1.0)  # a confirmed object whose zone then reads only gated
    for i in range(3):
        det.process(i / 15, *_frame(d), sigma=np.full(64, 5.0))
    sg = np.full(64, 5.0); sg[z] = 20.0
    rs = [det.process((3 + i) / 15, *_frame(d), sigma=sg) for i in range(30)]
    assert all(r.stop for r in rs[:15]) and not rs[-1].stop      # held for gate_conf_hold_s (1 s), not for good
    det2 = _det(sig_gate=11.0, gate_hold_s=0.3, gate_conf_hold_s=1.0)
    for i in range(3):
        det2.process(i / 15, *_frame(d), sigma=np.full(64, 5.0))
    det2.process(3 / 15, *_frame(d), sigma=sg)
    r = det2.process(4 / 15, *_floor(t), sigma=np.full(64, 5.0))  # an ungated floor reading clears it at once
    assert not r.evidence
    det = _det(sig_gate=11.0, gate_hold_s=0.3)                       # a short gap is still held: 20 mm object, every other frame gated
    out = []
    for i in range(8):
        sg = np.full(64, 5.0); sg[z] = 20.0 if i % 2 else 5.0
        out.append(det.process(i / 15, *_frame(d), sigma=sg).evidence)
    assert out[-1]


def test_held_tilt_unknown_is_not_downgraded_by_a_raised_reading():
    t = _table()
    det = _det(**dict(zs.PROFILES['r35']))
    for i in range(10):
        det.process(i / 15, *_floor(t))
    for i in range(10):
        r = det.process((10 + i) / 15, *_frame(_tilted(4.0)))
    assert r.state == 'unknown'
    d = _tilted(4.0); d[3 * 8 + 1] = _table()[3 * 8 + 1] * (1 - 7.0 / H)   # one mid zone now reads 7 mm against the table
    states = [det.process((20 + i) / 15, *_frame(d)).state for i in range(15)]
    assert all(st == 'unknown' for st in states)


def test_gated_readings_add_no_latch_points():                    # no latch trail while turning away
    t = _table()
    z = 3 * 8 + 2
    det = _det(**dict(zs.PROFILES['r35']))
    d = _raised(t, z, 20.0)
    for i in range(4):
        r = det.process(i / 15, *_frame(d), sigma=np.full(64, 5.0), pose=(0.0, 0.0, 0.0))
    assert r.stop and r.latched
    n0 = len(det.latch)
    sg = np.full(64, 5.0); sg[z] = 20.0
    for i in range(5):
        det.process((4 + i) / 15, *_floor(t), sigma=sg, pose=(0.0, 0.0, 0.3 * (i + 1)))
    assert len(det.latch) <= n0


def test_one_big_frame_then_a_rug_edge_is_not_a_lasting_stop():
    t = _table()
    det = _det(**dict(zs.PROFILES['r35']))
    for i in range(10):
        det.process(i / 15, *_floor(t))
    det.process(10 / 15, *_frame(_tilted(4.0)))                     # a brief pitch while climbing onto a rug
    d = np.where(np.isfinite(t), t, 2000.0).copy()
    for z in range(48, 64):
        if COL[z] <= 2:
            d[z] = t[z] * (1 - 8.0 / H)                              # then the 8 mm edge along one side, level floor
    rs = [det.process((11 + i) / 15, *_frame(d)) for i in range(150)]
    assert sum(r.state == 'unknown' for r in rs) <= 5 and not any(r.evidence for r in rs)


def test_gate_hold_settings_do_not_interact():                  # the confirmed hold must not cut unconfirmed runs
    t = _table()
    z = 3 * 8 + 2
    d = _raised(t, z, 20.0)
    det = _det(sig_gate=11.0, gate_hold_s=0.0, gate_conf_hold_s=1.0)   # unconfirmed hold without limit
    ev = []
    for i in range(21):                                              # 2 ungated, 18 gated, 1 ungated
        sg = np.full(64, 5.0)
        if 2 <= i < 20:
            sg[z] = 20.0
        ev.append(det.process(i / 15, *_frame(d), sigma=sg).evidence)
    assert ev[-1]


def test_frame_gap_does_not_clear_a_qualified_tilt_unknown():
    t = _table()
    det = _det(**dict(zs.PROFILES['r35']))
    for i in range(10):
        det.process(i / 15, *_floor(t))
    for i in range(15):
        r = det.process((10 + i) / 15, *_frame(_tilted(4.0)))
    assert r.state == 'unknown'
    d = _tilted(4.0); d[3 * 8 + 1] = t[3 * 8 + 1] * (1 - 7.0 / H)
    t0 = 25 / 15 + 0.4                                               # a 0.4 s gap (runs restart), then a raised reading
    rs = [det.process(t0 + i / 15, *_frame(d)) for i in range(30)]
    assert all(r.stop for r in rs)
    back = [det.process(0.5 + i / 15, *_floor(t)) for i in range(20)]   # clock rewind onto level floor: no lasting 'unknown'
    assert back[-1].state != 'unknown'


# ---------------------------------------------------------------------------------------------------------------- round 36 options
class _Cal:
    """minimal stand-in for selfcal.Calib (the detector only reads these attributes)."""
    def __init__(self, table=None, noise_sd=None, sig_q90=None, health='normal', fold_deg=(0.0, 0.0)):
        self.table = _table() if table is None else table
        self.noise_sd, self.sig_q90, self.health, self.fold_deg = noise_sd, sig_q90, health, fold_deg


def _r36(calib=None, **kw):
    sp = dict(zs.parse_spec('r36'), cold_s=0.0)
    sp.update(kw)
    return zs.ZoneSpaceDetector(None if calib is not None else _table(), sp, calib=calib)


def test_r36_profile_is_r35_plus_new_keys_and_new_keys_default_off():
    on, r35, r36 = zs.parse_spec('on'), zs.parse_spec('r35'), zs.parse_spec('r36')
    for k_ in ('sig_extrap', 'meas_noise', 'sig_rel', 'speed', 'fold', 'hshift_mm'):
        assert on[k_] == 0.0 and r35[k_] == 0.0 and r36[k_] > 0
    for k_, v in zs.PROFILES['r35'].items():
        assert r36[k_] == v
    for bad in ('speed=2', 'sig_rel=-1', 'spd_mid=0.6', 'fold_max=0', 'see_mm=0'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    r = _det().process(0.0, *_frame(np.where(np.isfinite(_table()), _table(), 2000.0)))
    assert r.speed_scale is None and r.fold_deg is None and r.needs_service is None   # new outputs only with r36 / a calib


def test_sigma_model_extrapolates_only_when_asked():
    assert zs.sigma_h(400.0) == zs.sigma_h(320.0) == 5.5
    assert abs(zs.sigma_h(400.0, extrap=True) - (5.5 + 80 * 1.3 / 20)) < 1e-9 and zs.sigma_h(250.0, extrap=True) == 2.2


def test_measured_noise_only_raises_the_threshold():
    t = _table()
    lvl = np.where(np.isfinite(t), t, 2000.0)
    z = 3 * 8 + 1                                              # mid ring: model threshold 10 mm (T0)
    d = _raised(t, z, 11.0)
    quiet = np.full(64, 0.5)
    noisy = quiet.copy()
    noisy[z] = 4.0                                             # 3 * 4.0 = 12 mm > 11 mm
    for nsd, want in ((quiet, True), (noisy, False)):
        det = _r36(_Cal(noise_sd=nsd), gauge=0.0)
        for i in range(5):
            det.process(i / 15, *_frame(lvl))
        for i in range(5, 12):
            r = det.process(i / 15, *_frame(d))
        assert bool(r.confirmed[z]) is want


def test_per_zone_sigma_gate_follows_the_calibration():
    t = _table()
    lvl = np.where(np.isfinite(t), t, 2000.0)
    sig = np.where(COL == 2, 20.0, 2.0)                        # far ring reads sigma 20 mm (measured on bench data)
    D, S, NT = _frame(lvl)
    r35 = zs.ZoneSpaceDetector(t, dict(zs.parse_spec('r35'), cold_s=0.0))
    q = np.where(COL == 2, 18.0, 2.0)                          # calibrated q90: 1.5 * 18 = 27 > 20 -> not gated
    r36 = _r36(_Cal(sig_q90=q))
    a = r35.process(0.0, D, S, NT, sigma=sig)
    b = r36.process(0.0, D, S, NT, sigma=sig)
    assert np.isnan(a.height_mm[COL == 2]).all() and np.isfinite(b.height_mm[COL == 2]).all()
    b2 = _r36(_Cal(sig_q90=np.full(64, 5.0))).process(0.0, D, S, NT, sigma=sig)   # q90 5 -> gate max(11, 7.5) = 11: gated
    assert np.isnan(b2.height_mm[COL == 2]).all()


def test_coverage_speed_scale_and_unknown():
    t = _table()
    lvl = np.where(np.isfinite(t), t, 2000.0)

    def run(kill_cols, health='normal', n=10):
        det = _r36(_Cal(health=health))
        for i in range(n):
            D, S, NT = _frame(lvl)
            for c in kill_cols:
                S[COL == c, 0] = 0
            r = det.process(i / 15, D, S, NT)
        return r
    r = run(())
    assert r.speed_scale == 1.0 and r.state == 'ok' and abs(r.lookahead_mm - 275.0) < 1e-6
    r = run((2,))
    # coverage the calibration had is lost: reported as caution (Result.slow must not miss it), not a stop
    assert r.speed_scale == 0.5 and r.state == 'ok' and r.caution and r.slow and not r.stop and r.ring_blind and r.lookahead_mm == 186.0
    r = run((1,))
    assert r.speed_scale == 0.3 and r.state == 'ok' and r.caution
    r = run((0, 1))
    assert r.state == 'unknown' and r.stop
    r = run((), health='degraded')                             # design rule: a tilted ('degraded') mount is never capped
    assert r.speed_scale == 1.0 and r.state == 'ok' and r.needs_service is False and not r.caution
    r = run((), health='service')
    assert r.state == 'unknown' and r.stop and r.needs_service is True
    # a far ring whose noise threshold cannot see see_mm (pointed up, beyond the knots) counts as not covering
    far = t.copy()
    far[COL == 2] = 400.0
    det = _r36(_Cal(table=far))
    for i in range(10):
        r = det.process(i / 15, *_frame(np.where(np.isfinite(far), far, 2000.0)))
    assert r.speed_scale == 1.0 and r.state == 'ok' and not r.stop and not r.caution and r.lookahead_ring == 1   # never could
    # see: only a shorter look-ahead, no (advisory) speed cap from the mount angle (design rule)


def _drive(det, D0, i0, i1, v=0.2, pose_on=True, raise_zone=None, fps=10.0):
    r = None
    for i in range(i0, i1):
        d = D0.copy()
        if raise_zone is not None:
            d[raise_zone] = D0[raise_zone] * (1 - 7.0 / H)
        r = det.process(i / fps, *_frame(d), pose=(v * i / fps, 0.0, 0.0) if pose_on else None)
    return r


def test_fold_in_moves_the_gauge_into_the_table_bounded_and_continuous():
    D0 = _tilted(2.5, -1.0, gain_far=0.7)
    det = _r36()
    r = _drive(det, D0, 0, 60)                                 # the gauge settles at 2.5 / -1 deg; no fold yet
    assert det.fold_n == 0 and abs(r.gauge_deg[0] - 2.5) < 0.2
    h0 = r.height_mm.copy()
    folds = []
    first = None
    for i in range(60, 600):
        r = _drive(det, D0, i, i + 1)
        if det.fold_n > len(folds):
            folds.append(i)
            if first is None:
                first = det.fold_state()[1]
            assert np.nanmax(np.abs(r.height_mm - h0)) < 0.1   # heights continuous across a fold
    assert det.fold_n >= 3
    assert abs(first[0] - 1.0) < 1e-9 and abs(first[1] + 1.0) < 0.05   # one fold moves at most fold_max (1 deg) per axis
    tab, tot, nf = det.fold_state()
    assert abs(tot[0] - 2.5) < 0.2 and abs(tot[1] + 1.0) < 0.2 and abs(r.gauge_deg[0]) < 0.2
    assert np.diff(folds).min() >= 30                          # >= fold_s apart (and 2 m at 0.2 m/s = 100 frames)
    assert not r.recal_suggest and not r.stop


def test_fold_in_blocked_without_odometry_or_while_something_is_raised():
    D0 = _tilted(2.0, gain_far=0.7)
    det = _r36()
    _drive(det, D0, 0, 400, pose_on=False)
    assert det.fold_n == 0
    det = _r36()
    r = _drive(det, D0, 0, 400, raise_zone=3 * 8 + 1)          # a 7 mm raise in one zone: gauge frozen, caution -> no fold
    assert det.fold_n == 0
    det = _r36()
    _drive(det, D0, 0, 400, v=0.0)                             # standing still: no forward metres
    assert det.fold_n == 0


def test_fold_in_blocked_while_a_zone_is_hot():
    D0 = _tilted(2.0, gain_far=0.7)
    det = _r36()
    _drive(det, D0, 0, 60)
    for i in range(60, 400):
        d = D0.copy()
        d[3 * 8 + 1] = D0[3 * 8 + 1] * (1 - 14.0 / H)
        det.process(i / 10, *_frame(d), pose=(0.02 * i, 0.0, 0.0))
    assert det.fold_n == 0


def test_recal_suggest_after_large_total_fold_and_recal_needed_on_a_knock():
    det = _r36(_Cal(fold_deg=(3.6, 0.0)))                      # 3.6 deg already folded since the calibration (persisted)
    D0 = _tilted(1.0, gain_far=0.7)
    r = _drive(det, D0, 0, 400)
    assert det.fold_n >= 1 and r.recal_suggest and r.fold_deg[0] > 4.0 and r.state == 'ok'
    det = _r36(_Cal())
    r = _drive(det, _tilted(0.0), 0, 20)
    assert r.recal_needed is False
    r = _drive(det, _tilted(4.5), 20, 40)                      # a knock beyond gauge_max: 'unknown' (r35) plus recal_needed
    assert r.state == 'unknown' and r.recal_needed is True


def test_cold_start_uses_the_gauge_corrected_floor_and_a_refusal_asks_for_recalibration():
    # r35's sliding-window median already checks the gauge-corrected floor: a stored table 2 deg off passes after 1 s
    det = _r36(_Cal(), cold_s=1.0)
    st = [det.process(i / 10, *_frame(_tilted(-2.0, gain_far=0.7))) for i in range(40)]
    assert 'refused' not in [r.state for r in st] and st[-1].state == 'ok' and st[-1].recal_needed is False
    # 2.5 deg nose down: the mid ring reads > 6 mm, the gauge cannot start, the start is refused -> recal_needed (report only)
    det = _r36(_Cal(), cold_s=1.0)
    st = [det.process(i / 10, *_frame(_tilted(-2.5, gain_far=0.7))) for i in range(40)]
    assert st[-1].state == 'refused' and st[-1].stop and st[-1].recal_needed is True


def test_even_height_sag_asks_for_recalibration():
    t = _table()
    sag = np.where(np.isfinite(t), t * (67.0 - 6.0) / 67.0, 2000.0)   # sensor 6 mm lower: every ring reads ~6 mm raised
    det = _r36(_Cal())
    for i in range(20):
        r = det.process(i / 10, *_frame(np.where(np.isfinite(t), t, 2000.0)))
    assert r.recal_needed is False
    for i in range(20, 40):
        r = det.process(i / 10, *_frame(sag))
    assert r.recal_needed is True
    strip = np.where(np.isfinite(t), t, 2000.0)
    strip[COL == 1] = t[COL == 1] * (1 - 7.0 / H)                      # a crosswise strip in the mid ring only: not a sag
    det = _r36(_Cal())
    for i in range(40):
        r = det.process(i / 10, *_frame(strip))
    assert r.recal_needed is False


# ------------------------------------------------- fixes of r36
def _lvl():
    t = _table()
    return np.where(np.isfinite(t), t, 2000.0)


def test_r36_rewind_resets_coverage_and_height_timers():
    det = _r36(_Cal())
    for i in range(30):                                            # far ring silent at board time 1000 s
        D, S, NT = _frame(_lvl()); S[COL == 2, 0] = 0
        r = det.process(1000.0 + i / 15, D, S, NT)
    assert r.cov_lack[2]
    for i in range(30):                                            # board restart: clock back to 0, far ring still silent
        D, S, NT = _frame(_lvl()); S[COL == 2, 0] = 0
        r = det.process(i / 15, D, S, NT)
    assert r.cov_lack[2] and r.lookahead_mm == 186.0
    t = _table()
    sag = np.where(np.isfinite(t), t * 61.0 / 67.0, 2000.0)
    det = _r36(_Cal())
    for i in range(30):
        r = det.process(1000.0 + i / 10, *_frame(sag))
    assert r.recal_needed
    for i in range(10):
        r = det.process(i / 10, *_frame(sag))
    assert r.recal_needed


def test_r36_mount_rising_is_reported_not_silent():  # (floor reads LOWER than the table)
    t = _table()
    det = _r36(_Cal())
    for i in range(40):
        det.process(i / 10, *_frame(_lvl()))
    up = np.where(np.isfinite(t), t * 74.0 / 67.0, 2000.0)          # the sensor rose 7 mm
    obj = up.copy(); obj[25] = up[25] * (1 - 12.0 / 74.0)           # a 12 mm object now reads ~5 mm
    for i in range(40, 70):
        r = det.process(i / 10, *_frame(obj))
    assert r.recal_needed and r.caution and r.slow and r.mount_moved and r.confidence == 'mount_moved'


def test_r36_sudden_knock_with_a_frozen_gauge_asks_for_recalibration():
    det = _r36(_Cal())
    for i in range(40):
        det.process(i / 10, *_frame(_tilted(0.0)))
    for i in range(40, 140):
        r = det.process(i / 10, *_frame(_tilted(-4.0, gain_far=0.7)))
    assert r.stop and r.recal_needed and r.mount_moved and r.confidence == 'mount_moved'
    det = _r36(_Cal())                                             # a local 12 mm object for 10 s is not a mount move
    d = _lvl()
    for z in (25, 26, 33, 34):
        d[z] = _table()[z] * (1 - 12.0 / H)
    for i in range(40):
        det.process(i / 10, *_frame(_lvl()))
    for i in range(40, 140):
        r = det.process(i / 10, *_frame(d))
    assert r.stop and not r.recal_needed and not r.mount_moved


def test_r36_lost_coverage_is_caution_but_a_ring_that_never_covered_is_not():  # design rule
    det = _r36(_Cal())
    for i in range(10):
        det.process(i / 15, *_frame(_lvl()))
    for i in range(10, 60):
        D, S, NT = _frame(_lvl()); S[COL == 1, 0] = 0
        r = det.process(i / 15, D, S, NT)
    assert r.cov_lack[1] and r.caution and r.slow and not r.stop
    far = _table(); far[COL == 2] = 400.0                          # pointed up: the far ring never sees 12 mm
    det = _r36(_Cal(table=far))
    for i in range(30):
        r = det.process(i / 15, *_frame(np.where(np.isfinite(far), far, 2000.0)))
    assert not r.caution and not r.slow and not r.stop and r.lookahead_ring == 1 and r.lookahead_mm == 186.0
    assert r.confidence == 'calibrated'


def test_r36_reports_lookahead_holes_by_position_and_confidence():   # design rule
    det = _r36(_Cal(health='degraded'))                            # a 'degraded' (e.g. tilted) mount is not capped
    for i in range(10):
        r = det.process(i / 15, *_frame(_lvl()))
    assert r.speed_scale == 1.0 and r.confidence == 'calibrated' and int(r.cov_see.sum()) == 24 and r.cov_holes == ()
    assert r.lookahead_ring == 2 and r.lookahead_mm == 275.0 and 200.0 < r.lookahead_floor_mm < 300.0
    assert tuple(r.cov_rings) == (8, 8, 8) and tuple(r.cov_lanes) == (3,) * 8
    lane3 = [3 * 8 + 0, 3 * 8 + 1, 3 * 8 + 2]
    for i in range(10, 20):
        D, S, NT = _frame(_lvl()); S[lane3, 0] = 0
        r = det.process(i / 15, D, S, NT)
    assert {h[0] for h in r.cov_holes} == set(lane3) and all(h[3] == 'no_return' for h in r.cov_holes)
    assert [(h[1], h[2]) for h in sorted(r.cov_holes)] == [(0, 3), (1, 3), (2, 3)]   # (ring, lane) of each hole
    assert r.cov_lanes[3] == 0 and r.caution and not r.stop          # a central lane without near+mid coverage: caution


def test_r36_window_obstruction_is_reported():                     # bench data: wire/tape on the window
    det = _r36(_Cal())
    for i in range(20):
        r = det.process(i / 10, *_frame(_lvl()))
    assert r.window_obstructed is False
    for i in range(20, 40):
        D, S, NT = _frame(_lvl()); D[0, 0] = 14.0                  # zone 0 returns a target 14 mm from the window
        r = det.process(i / 10, D, S, NT)
    assert r.window_obstructed is True and r.window_zones == (0,)
    on = zs.ZoneSpaceDetector(_table(), dict(cold_s=0.0)).process(0.0, *_frame(_lvl()))
    assert on.window_obstructed is None                             # 'on' / 'r35' unchanged
