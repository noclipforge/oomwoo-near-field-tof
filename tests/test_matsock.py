# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 37: the mat-vs-sock rule (zone_space option matsock, profile 'r37' = r36 + the rule).  Synthetic frames on a level table:
per (lane, ring) heights -> depths.  The rule REPORTS floor_state clear / raised / mat / obstacle; r36 evidence the accepted plateau
does not explain stays evidence (a sock on a mat)."""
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
    """h83: (8 lanes, 3 rings) heights above the calibrated floor, mm -> slot-0 depths (64,)."""
    t = _table()
    d = np.where(np.isfinite(t), t, 2000.0).copy()
    for z in range(64):
        if z % 8 < 3:
            d[z] = t[z] * (1.0 - h83[z // 8, z % 8] / H)
    return d


def _det(spec='r37', **kw):
    sp = dict(zs.parse_spec(spec), cold_s=0.0)
    sp.update(kw)
    return zs.ZoneSpaceDetector(_table(), sp)


class Feed:
    def __init__(self, det):
        self.det, self.t, self.out = det, 0.0, []

    def __call__(self, h83, n=1, pose=None):
        for _ in range(n):
            self.t += DT
            D = np.stack([_depths(np.asarray(h83, float)), np.full(64, np.nan)], 1)
            S = np.stack([np.full(64, 5.0), np.full(64, np.nan)], 1)
            r = self.det.process(self.t, D, S, np.ones(64), pose=pose)
            self.out.append(r)
        return self.out[-1]


def _lvl(near, mid, far):
    return np.tile(np.array([near, mid, far], float), (8, 1))


def test_profile_and_options():
    assert zs.PROFILES['r37'] == dict(zs.PROFILES['r36'], matsock=1.0)
    assert zs.parse_spec('r36')['matsock'] == 0.0 and zs.parse_spec('r37')['matsock'] == 1.0
    for bad in ('r37,matsock=2', 'r37,ms_nplat=0', 'r37,ms_nobs=1.5', 'r37,ms_lvl_max=4', 'r37,ms_flat=0', 'r37,ms_trim=3'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    f = Feed(_det('r36'))
    r = f(_lvl(0, 0, 0), 5)
    assert r.floor_state is None and r.plateau_mm is None          # option off: no r37 fields


def test_flat_floor_is_clear():
    f = Feed(_det())
    for _ in range(30):
        r = f(_lvl(0, 0, 0))
        assert r.floor_state == 'clear' and not r.evidence and not r.stop


def test_bare_mat_is_raised_then_accepted_as_floor():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 10)
    r = f(_lvl(0, 0, 12), 5)                 # edge in the far ring only: r36 evidence -> raised, never mat
    assert r.floor_state == 'raised' and r.evidence
    r = f(_lvl(0, 12, 12), 3)
    assert r.floor_state in ('raised', 'obstacle')
    seen = [f(_lvl(12, 12, 12)).floor_state for _ in range(10)]
    assert 'mat' in seen and 'obstacle' not in seen
    r = f(_lvl(12, 12, 12), 5)
    assert r.floor_state == 'mat' and not r.evidence and abs(r.plateau_mm[0] - 12) < 0.5 and abs(r.plateau_mm[1] - 12) < 0.5
    assert r.mat_explained.any() and r.r36_evidence           # r36 alone still sees it; r37 says the plateau explains it


def test_far_ring_never_decides_mat():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    states = [f(_lvl(0, 0, 12)).floor_state for _ in range(40)]
    assert 'mat' not in states and states[-1] == 'raised'


def test_sock_on_mat_stays_evidence():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    f(_lvl(12, 12, 12), 12)
    assert f.out[-1].floor_state == 'mat'
    h = _lvl(12, 12, 12); h[3:5, 1] = 26.0; h[3:5, 2] = 26.0      # a sock across lanes 3-4 on the mat (mid + far rings)
    r = f(h, 4)
    assert r.evidence and r.stop and r.floor_state == 'raised' and set(r.floor_lanes) >= {3, 4}
    h[3:5, 0] = 26.0; h[3:5, 1] = 12.0                             # the sock reaches the near ring: mat beyond it -> obstacle
    r = f(h, 4)
    assert r.floor_state == 'obstacle' and r.floor_why == 'beyond' and r.stop


def test_plateau_cannot_learn_a_sock():
    """counterexample: the trimmed spread lets ONE outlying lane through the flatness test.  With one level per ring
    the sock's lane is not folded into the floor: it stays evidence after the plateau is accepted."""
    for zbase in (0.0, 1.0):
        f = Feed(_det(ms_zbase=zbase))
        f(_lvl(0, 0, 0), 5)
        h = _lvl(12, 12, 12); h[5, :2] = 30.0                     # a sock in lane 5 (near + mid) while the plateau is learned
        states = [f(h).floor_state for _ in range(20)]
        r = f.out[-1]
        assert f.det.ms_n_acc >= 1, states                           # the plateau was accepted (trimmed spread) ...
        assert r.evidence and 5 in r.floor_lanes                     # ... but lane 5 still reads 18 mm above it
        assert not r.mat_explained[5 * 8] and not r.mat_explained[5 * 8 + 1]


def test_all_lanes_flat_arm_refuses_the_plateau_with_a_sock():
    f = Feed(_det(ms_trim=0.0))
    f(_lvl(0, 0, 0), 5)
    h = _lvl(12, 12, 12); h[5, :2] = 30.0
    f(h, 20)
    assert f.det.ms_n_acc == 0 and f.out[-1].evidence


def test_floor_beyond_two_adjacent_lanes_three_frames():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    h = _lvl(0, 0, 0); h[3:5, 0] = 15.0                            # sock across lanes 3-4 in the near ring, floor in the mid ring
    st = [f(h).floor_state for _ in range(4)]
    assert st[:2] == ['raised', 'raised'] and st[2] == 'obstacle' and f.out[-1].floor_why == 'beyond'
    assert f.out[-1].evidence and f.out[-1].stop


def test_centre_seam_single_lane_falls_to_the_backstop():
    """a narrow item seen in one lane only (centre seam, lengthwise sock): no adjacent pair, so the 1.5 s backstop decides."""
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    h = _lvl(0, 0, 0); h[7, 0] = 15.0
    st = [f(h).floor_state for _ in range(20)]
    i = st.index('obstacle')
    assert all(s == 'raised' for s in st[:i]) and f.out[5 + i].floor_why == 'timeout' and 1.4 <= (i + 1) * DT <= 1.7
    f2 = Feed(_det(ms_resolve_s=0.0))                              # backstop off: stays 'raised' (r36 evidence still stops)
    f2(_lvl(0, 0, 0), 5)
    st2 = [f2(h).floor_state for _ in range(30)]
    assert 'obstacle' not in st2 and f2.out[-1].stop


def test_bunched_mat_ridge_in_the_near_ring_is_an_obstacle():
    """a ring-level 'floor beyond' test is fooled by a bunched mat.  A ridge standing in the near ring with lower mat beyond
    it IS reported as an obstacle (conservative); an evenly bunched plateau (7-13 mm, both rings) is not."""
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    f(_lvl(10, 10, 10), 10)
    assert f.out[-1].floor_state == 'mat'
    h = _lvl(10, 10, 10); h[:, 0] = 24.0                           # ridge 14 mm above the mat in the near ring
    assert f(h, 4).floor_state == 'obstacle'
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    rng = np.random.default_rng(1)
    st = []
    for _ in range(40):
        h = _lvl(10, 10, 10); h[:, :2] += rng.uniform(-3, 3, (8, 2))
        st.append(f(h).floor_state)
    assert 'obstacle' not in st and 'mat' in st


def test_negative_plateau_steps_back_off_the_mat():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    f(_lvl(12, 12, 12), 12)
    assert f.out[-1].floor_state == 'mat'
    st = [f(_lvl(0, 0, 0)).floor_state for _ in range(12)]
    assert 'obstacle' not in st and st[-1] == 'clear' and abs(f.out[-1].plateau_mm[0]) < 0.5
    r = f(_lvl(12, 0, 0), 1)                                       # a fresh near-ring raise is judged against the carpet again
    assert r.floor_state == 'raised'


def test_coverage_lost_while_raised_is_an_obstacle():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    h = _lvl(0, 0, 0); h[2, 0] = 15.0
    f(h, 2)
    assert f.out[-1].floor_state == 'raised'
    h = _lvl(0, 0, 0); h[:, 0] = np.nan                            # near ring returns nothing (status not valid)
    t = _table(); f.t += DT
    D = np.stack([_depths(np.nan_to_num(h)), np.full(64, np.nan)], 1); D[COL == 0, 0] = np.nan
    S = np.stack([np.full(64, 5.0), np.full(64, np.nan)], 1)
    r = f.det.process(f.t, D, S, np.ones(64))
    assert r.floor_state == 'obstacle' and r.floor_why == 'coverage' and r.stop


def test_latch_drops_the_mat_edge_but_keeps_a_sock():
    """once a pose is fed, mat-edge zones confirmed during 'raised' are latched; an accepted plateau that explains
    them must release them, a point standing above the plateau by its threshold must stay latched."""
    f = Feed(_det())
    pose = (0.0, 0.0, 0.0)
    f(_lvl(0, 0, 0), 5, pose)
    f(_lvl(0, 12, 12), 5, pose)                                    # mat edge in mid + far: confirmed and latched
    assert f.out[-1].latched
    f(_lvl(12, 12, 12), 12, pose)
    r = f.out[-1]
    assert r.floor_state == 'mat' and not r.latched and not r.stop
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5, pose)
    h = _lvl(0, 12, 12); h[4, 1] = 30.0                            # a sock (30 mm) in the mid ring of lane 4 at the edge
    f(h, 5, pose)
    f(_lvl(12, 12, 12), 12, pose)                                  # sock now out of view (blind range): its latch point stays
    r = f.out[-1]
    assert r.latched and r.stop and not r.evidence
    f = Feed(_det(ms_latch_drop=1.0))                              # comparison arm: drops every point of the episode
    f(_lvl(0, 0, 0), 5, pose); f(h, 5, pose); f(_lvl(12, 12, 12), 12, pose)
    assert not f.out[-1].latched


def test_rewind_resets_the_plateau():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    f(_lvl(12, 12, 12), 12)
    assert f.out[-1].floor_state == 'mat'
    f.t = 0.0
    r = f(_lvl(0, 0, 0), 3)
    assert r.plateau_mm == (0.0, 0.0) and r.floor_state == 'clear'


def test_mat_explains_the_height_shift_report():
    f = Feed(_det())
    f(_lvl(0, 0, 0), 5)
    f(_lvl(12, 12, 12), 20)
    r = f.out[-1]
    assert r.recal_needed and r.mat_explains_shift                 # r36's flag unchanged; r37 says the mat explains it
