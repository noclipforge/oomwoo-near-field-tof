# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 38: the reporting contract (zone_space option contract, profile 'r38' = r37 + it).  Synthetic frames on a
level table, per (lane, ring) heights -> depths (as test_matsock.py).  hazard CLEAR / RAISED / OBSTACLE, floor_class, health (FAULT),
level, distances; legacy stop / evidence keep the r37 meaning."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402

H = 67.0
COL = np.arange(64) % 8
DT = 0.1


def _table():
    t = np.full(64, np.nan)
    for c, d in enumerate((134.0, 186.0, 275.0)):
        t[COL == c] = d
    return t


def _depths(h83):
    t = _table()
    d = np.where(np.isfinite(t), t, 2000.0).copy()
    for z in range(64):
        if z % 8 < 3:
            d[z] = t[z] * (1.0 - h83[z // 8, z % 8] / H) if np.isfinite(h83[z // 8, z % 8]) else np.nan
    return d


class _Cal:          # minimal calibration stand-in (health 'ok' unless given)
    def __init__(self, health='ok'):
        self.table = _table(); self.H = H; self.noise_sd = None; self.sig_q90 = None; self.health = health; self.fold_deg = None


def _det(spec='r38', calib=True, health='ok', **kw):
    sp = dict(zs.parse_spec(spec), cold_s=0.0)
    sp.update(kw)
    return zs.ZoneSpaceDetector(None if calib else _table(), sp, calib=_Cal(health) if calib else None)


class Feed:
    def __init__(self, det, v=None):
        self.det, self.t, self.out, self.x, self.v = det, 0.0, [], 0.0, v

    def __call__(self, h83, n=1, pose='auto'):
        for _ in range(n):
            self.t += DT
            if self.v is not None:
                self.x += self.v * DT
            p = (self.x, 0.0, 0.0) if (pose == 'auto' and self.v is not None) else (None if pose == 'auto' else pose)
            h83 = np.asarray(h83, float)
            D = np.stack([_depths(h83), np.full(64, np.nan)], 1)
            S = np.stack([np.where(np.isfinite(_depths(h83)), 5.0, 255.0), np.full(64, np.nan)], 1)
            self.out.append(self.det.process(self.t, D, S, np.ones(64), pose=p))
        return self.out[-1]


def _lvl(near, mid, far):
    return np.tile(np.array([near, mid, far], float), (8, 1))


def _first(out, key, val):
    return next((i for i, r in enumerate(out) if getattr(r, key) == val), None)


def test_profile_and_options():
    assert zs.PROFILES['r38'] == dict(zs.PROFILES['r37'], contract=1.0)
    assert zs.parse_spec('r37')['contract'] == 0.0 and zs.parse_spec('r38')['hz_travel_mm'] == 80.0
    for bad in ('r38,contract=2', 'r36,contract=1', 'r38,hz_single_n=0', 'r38,hz_travel_mm=0', 'r38,hz_az_sign=0.5'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    r = Feed(_det('r37'))(_lvl(0, 0, 0), 3)
    assert r.hazard is None and r.level is None                      # option off: no r38 fields
    assert abs(zs.planner_margin_mm(0.05, 0.5, 0.5, 25.0) - 52.5) < 1e-9


def test_flat_floor_is_clear_and_ok():
    f = Feed(_det())
    for _ in range(20):
        r = f(_lvl(0, 0, 0))
        assert r.hazard == 'CLEAR' and r.level == 'CLEAR' and r.health == 'ok' and r.floor_class == 'floor'
        assert r.raised_dist_mm is None and r.obstacle_dist_mm is None


def test_plateau_that_ends_is_a_block_and_one_that_continues_is_a_mat():
    """uniform 20 mm near + mid: the far ring reading the floor (the block ends) refuses the plateau -> backstop OBSTACLE;
    the far ring at the same level (the mat continues) -> MAT, never OBSTACLE."""
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3)
    f(_lvl(20, 20, 0), 25)
    st = [r.hazard for r in f.out[3:]]
    assert 'OBSTACLE' in st and all(r.floor_class != 'mat' for r in f.out) and f.det.ms_n_acc == 0 and f.det.hz_n_rej > 0
    i = _first(f.out, 'hazard', 'OBSTACLE')
    assert f.out[i].hazard_why == 'time' and abs((i - 3 + 1) * DT - 1.6) < 0.15     # D / creep = 80 mm / 0.05 m/s
    g = Feed(_det())
    g(_lvl(0, 0, 0), 3)
    g(_lvl(20, 20, 20), 25)
    assert all(r.hazard != 'OBSTACLE' for r in g.out) and g.out[-1].floor_class == 'mat' and g.out[-1].level == 'MAT'
    assert abs(g.out[-1].floor_level_mm - 20.0) < 0.5


def test_r37_learns_the_block_plateau_r38_does_not():
    f = Feed(_det('r37', calib=False))
    f(_lvl(0, 0, 0), 3); f(_lvl(20, 20, 0), 25)
    assert f.det.ms_n_acc == 1


def test_single_lane_sock_is_an_obstacle_in_five_frames():
    h = _lvl(0, 0, 0); h[3, 0] = 15.0
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3)
    f(h, 8)
    i = _first(f.out, 'hazard', 'OBSTACLE')
    assert i == 3 + 4 and f.out[i].hazard_why == 'single'
    assert f.out[i].obstacle_dist_mm is not None and f.out[i].obstacle_dist_mm > 0


def test_flicker_lane_keeps_the_episode_and_reaches_the_backstop():
    """probe: one lane (no floor beyond: near and mid raised) alternating 9 frames at 15 mm and 1 at 7 mm.  r37's timer
    restarts on every dip; r38's episode survives gaps <= 0.5 s -> OBSTACLE at D / creep."""
    up = _lvl(0, 0, 0); up[3, :2] = 15.0
    dn = _lvl(0, 0, 0); dn[3, :2] = 7.0
    for spec, want in (('r37', False), ('r38', True)):
        f = Feed(_det(spec, calib=spec == 'r38'))
        f(_lvl(0, 0, 0), 3)
        for _ in range(4):
            f(up, 9); f(dn, 1)
        if spec == 'r37':
            assert not any(r.floor_state == 'obstacle' for r in f.out)
        else:
            i = _first(f.out, 'hazard', 'OBSTACLE')
            assert i is not None and f.out[i].hazard_why == 'time' and (i - 3) * DT <= 1.7


def test_dropout_while_raised_is_an_obstacle():
    h = _lvl(0, 0, 0); h[3, :2] = 15.0
    lost = _lvl(np.nan, np.nan, 0)
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3); f(h, 3); r = f(lost)
    assert r.hazard == 'RAISED' and r.floor_class == 'unknown'           # one frame without returns: not yet
    f(h, 2); f(lost, 3); r = f(lost)
    assert r.hazard == 'OBSTACLE' and r.hazard_why == 'coverage'          # lost for blind_s (0.3 s)


def test_one_frame_spike_and_gap_is_no_obstacle():
    """sim replay at 0.3 m/s: a one-frame 8 mm spike opened an episode whose 0.5 s gap carried 150 mm of travel -> the backstop
    must fire only on a frame that shows the raise, after >= ms_nobs raised frames."""
    sp = _lvl(0, 0, 0); sp[3, 1] = 9.0
    f = Feed(_det(), v=0.3)
    f(_lvl(0, 0, 0), 3)
    for _ in range(10):                                                    # a spike every 0.8 s (each gap > 0.5 s)
        f(sp, 1); f(_lvl(0, 0, 0), 7)
    assert not any(r.hazard == 'OBSTACLE' for r in f.out)


def test_plateau_cannot_learn_a_crosswise_sock_at_slow_speed():
    """a crosswise sock filling the near + mid rings evenly (10-11 mm) while the far ring sees the floor beyond it, held
    for many frames (1/3 speed): never MAT; the backstop reports OBSTACLE."""
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3)
    rng = np.random.default_rng(0)
    for _ in range(40):
        f(_lvl(10, 11.5, 0) + rng.normal(0, 0.5, (8, 3)))
    assert f.det.ms_n_acc == 0 and all(r.floor_class != 'mat' for r in f.out)
    assert any(r.hazard == 'OBSTACLE' for r in f.out)


def test_partly_mounted_mat_rebaselines_and_a_sock_shows():
    """accept a 12 mm mat, then nose-up on its edge: near and mid read 16 / 9 mm below the level (not one flat plateau, so the r37
    step-back does not apply) for 5 frames -> the level moves down; a sock 12 mm above the carpet in one lane then reads raised
    (against the stale level it reads 0 mm)."""
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3); f(_lvl(12, 12, 12), 8)
    assert f.out[-1].floor_class == 'mat'
    f(_lvl(-4, 3, 8), 6)
    assert f.det.hz_n_rb == 1 and f.out[-1].floor_level_mm < 2.0 and f.det.ms_n_acc == 1
    h = _lvl(-4, 3, 8); h[3, 0] = 12.0
    r = f(h, 2)
    assert r.hazard in ('RAISED', 'OBSTACLE')
    g = Feed(_det('r37', calib=False))                              # r37: the stale level hides it
    g(_lvl(0, 0, 0), 3); g(_lvl(12, 12, 12), 8); g(_lvl(-4, 3, 8), 6)
    assert g(h, 2).floor_state != 'raised'


def test_obstacle_latch_holds_while_still_and_releases_after_reversing():
    h = _lvl(0, 0, 0); h[3, 0] = 15.0
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3, pose=(0.0, 0.0, 0.0))
    f(h, 6, pose=(0.0, 0.0, 0.0))
    assert f.out[-1].hazard == 'OBSTACLE'
    f(_lvl(0, 0, 0), 30, pose=(0.0, 0.0, 0.0))                       # the sock is in the blind range now, robot still
    assert all(r.hazard == 'OBSTACLE' for r in f.out[-30:]) and f.out[-1].hazard_why == 'latched'
    assert f.out[-1].obstacle_dist_mm is not None
    r = f(_lvl(0, 0, 0), 1, pose=(-0.5, 0.0, 0.0))                     # backed away 0.5 m
    assert r.hazard == 'CLEAR'


def test_no_pose_hold_while_raised():
    h = _lvl(0, 0, 0); h[3, 0] = 15.0
    weak = _lvl(0, 0, 0); weak[3, :2] = 12.0                             # still raised, no single-lane signature
    f = Feed(_det())
    f(_lvl(0, 0, 0), 3); f(h, 6)
    assert f.out[-1].hazard == 'OBSTACLE'
    f(weak, 30)
    assert all(r.hazard == 'OBSTACLE' for r in f.out[-30:])
    f(_lvl(0, 0, 0), 40)                                                  # gap 0.5 s + hold 2 s, then released
    assert f.out[-1].hazard == 'CLEAR' and f.out[-40].hazard == 'OBSTACLE'


def test_travel_backstop_counts_odometry_and_not_standing_still():
    up = _lvl(0, 0, 0); up[3, :2] = 15.0                                   # raised, no floor beyond: only the backstop
    f = Feed(_det(), v=0.05)
    f(_lvl(0, 0, 0), 3); f(up, 25)
    i = _first(f.out, 'hazard', 'OBSTACLE')
    assert f.out[i].hazard_why == 'travel' and f.out[i].backstop_mm >= 80.0 and f.out[i - 1].backstop_mm < 80.0
    g = Feed(_det())
    g(_lvl(0, 0, 0), 3, pose=(0.0, 0.0, 0.0)); g(up, 40, pose=(0.0, 0.0, 0.0))
    assert all(r.hazard == 'RAISED' for r in g.out[3:]) and g.out[-1].resolve_mm == 80.0


def test_fault_routing():
    f = Feed(_det(calib=False))
    assert f(_lvl(0, 0, 0), 2).health == 'uncalibrated' and f.out[-1].level == 'FAULT' and f.out[-1].hazard == 'CLEAR'
    g = Feed(_det(health='service'))
    assert g(_lvl(0, 0, 0), 2).health == 'needs_service' and g.out[-1].level == 'FAULT'
    d = zs.ZoneSpaceDetector(None, dict(zs.parse_spec('r38'), cold_s=1.0), calib=_Cal())
    k = Feed(d)
    k(_lvl(0, 0, 0), 2)
    assert k.out[0].health == 'warming' and k.out[0].level == 'FAULT'
    k2 = Feed(zs.ZoneSpaceDetector(None, dict(zs.parse_spec('r38'), cold_s=1.0), calib=_Cal()))
    k2(_lvl(9, 9, 9), 15)
    assert k2.out[-1].health == 'refused' and k2.out[-1].level == 'FAULT'
    h = _lvl(0, 0, 0); h[3, 0] = 15.0
    k3 = Feed(_det(calib=False))
    k3(_lvl(0, 0, 0), 2); k3(h, 6)
    assert k3.out[-1].level == 'OBSTACLE'                                   # OBSTACLE outranks FAULT


def test_combine_precedence_and_stale():
    f = Feed(_det()); a = f(_lvl(0, 0, 0), 3)
    g = Feed(_det()); h = _lvl(0, 0, 0); h[3, :2] = 15.0; g(_lvl(0, 0, 0), 3); b = g(h)
    c = zs.combine([a, b], now=b.report_t)
    assert c['level'] == 'RAISED' and c['hazard'] == 'RAISED' and c['raised_dist_mm'] == b.raised_dist_mm
    assert zs.combine([a, None])['level'] == 'FAULT'
    assert zs.combine([a, b], now=a.report_t + 1.0)['level'] == 'FAULT' and 'stale' in zs.combine([a, b], now=a.report_t + 1.0)['health']
    m = Feed(_det()); m(_lvl(0, 0, 0), 3); mm = m(_lvl(20, 20, 20), 10)
    assert zs.combine([a, mm])['level'] == 'MAT'


def test_far_only_and_capped_far_zones_raise_raised():
    t = _table(); t[COL == 2] = 340.0                                       # every far zone beyond the 320 mm cap
    sp = dict(zs.parse_spec('r38'), cold_s=0.0)
    det = zs.ZoneSpaceDetector(None, sp, calib=type('C', (), dict(table=t, H=H, noise_sd=None, sig_q90=None, health='ok', fold_deg=None))())
    assert len(det.hz_capped.nonzero()[0]) == 8 and det.hz_look is not None
    hfar = _lvl(0, 0, 0); hfar[3, 2] = 30.0
    out = []
    for i in range(10):
        d = np.where(np.isfinite(t), t, 2000.0).copy()
        for z in range(64):
            if z % 8 < 3:
                d[z] = t[z] * (1.0 - hfar[z // 8, z % 8] / H)
        out.append(det.process(0.1 * (i + 1), np.stack([d, np.full(64, np.nan)], 1), np.stack([np.full(64, 5.0), np.full(64, np.nan)], 1), np.ones(64)))
    assert out[-1].evidence and out[-1].hazard == 'RAISED' and out[-1].far_only and out[-1].hazard_why == 'far'
    assert out[-1].floor_state == 'clear'                                   # r37: capped zones never fed 'raised'
    assert len(out[-1].capped_zones) == 8


def test_distance_geometry():
    """footprint near edge of a level sensor at 65 mm: centre ray depression a; near edge H / tan(a + 3.75 deg); yaw shrinks it."""
    az, el = zs.zone_dirs()
    slant = np.sqrt(1.0 + np.tan(az) ** 2 + np.tan(el) ** 2)
    t = _table()
    fp0, c0 = zs.zone_ground_fwd(t, 65.0, slant, az, 0.0)
    z = 3 * 8                                                               # lane 3 near zone, az -3.75 deg
    G = math.sqrt((t[z] * slant[z]) ** 2 - 65.0 ** 2)
    want = 65.0 / math.tan(math.atan2(65.0, G) + math.radians(3.75))
    assert abs(fp0[z] - want) < 1e-6 and c0[z] == 1.0
    fp1, c1 = zs.zone_ground_fwd(t, 65.0, slant, az, math.radians(-26.0))
    assert fp1[0] > fp1[7 * 8]                       # A (yawed right): lane 0 faces inward (bench data), lane 7 outward
    assert np.allclose(fp1 * c0, fp0 * c1, equal_nan=True) and np.all(c1 <= 1.0)


def test_legacy_stop_evidence_match_r37_when_no_guard_fires():
    h = _lvl(0, 0, 0); h[3, 0] = 15.0
    a = Feed(_det('r37', calib=True)); b = Feed(_det('r38', calib=True))
    for f in (a, b):
        f(_lvl(0, 0, 0), 3); f(h, 10); f(_lvl(12, 12, 12), 10)
    assert [r.stop for r in a.out] == [r.stop for r in b.out] and [r.evidence for r in a.out] == [r.evidence for r in b.out]
    assert [r.floor_state for r in a.out] == [r.floor_state for r in b.out]
