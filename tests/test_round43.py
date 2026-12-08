# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 43: profile 'r43' = r42 + C1 bump stop, C2 tall / narrow veto, C6 top-7 spread, C7 ma_hi 20,
C8 few-far-zone rule (+ peer), C9 climb freeze; options C10 edge_clear, C3a ma_hyst, C4 exit_bump (off in r43).  Same synthetic world-fixed scene as
test_matahead42.py.  Older profiles stay bit-identical."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det, _table, R, H   # noqa: E402
from test_matahead42 import RingWorld, _drive, _whys, _creep, NB   # noqa: E402


class FarWorld(RingWorld):
    """RingWorld whose far ring reads only on the lanes far_on (the others have no return)."""
    def __init__(self, det, far_on=range(8), **kw):
        super().__init__(det, **kw)
        self.far_on = set(far_on)

    def heights(self, pose):
        h = super().heights(pose)
        for lane in range(8):
            if lane not in self.far_on:
                h[lane, 2] = np.nan
        return h


def _cand(spec, cls=RingWorld, **wkw):
    w = cls(_det(spec), **wkw)
    w.step((0.0, 0.0, 0.0), 6)
    return w.step((0.02, 0.0, 0.0), 4)


# ------------------------------------------------------------------------------------------------------------------ profile / options
def test_profile_and_options_r43():
    assert zs.PROFILES['r43'] == dict(zs.PROFILES['r42'], bump=1.0, ma_veto=1.0, ma_top=1.0, ma_hi=20.0, ma_few=1.0, climb_freeze=1.0)
    for spec in ('on', 'r35', 'r36', 'r37', 'r38', 'r40', 'r41', 'r42'):
        kw = zs.parse_spec(spec)
        assert all(kw[f] == 0.0 for f in zs.R43_OPTS)
    assert zs.parse_spec('r42')['ma_hi'] == 18.0 and zs.parse_spec('r43')['ma_hi'] == 20.0
    k = zs.parse_spec('r43')
    assert all(k[f] == 1.0 for f in ('bump', 'ma_veto', 'ma_top', 'ma_few', 'climb_freeze')) and k['edge_clear'] == 0.0 and k['ma_hyst'] == 0.0 and k['exit_bump'] == 0.0
    for bad in ('r41,bump=1', 'r40,ma_veto=1', 'r42,bump=2', 'r42,ma_few=3', 'r43,bump_n=0', 'r43,bump_n=2.5', 'r43,ma_far_min=-1', 'r43,xb_n=0',
                'r43,ma_hyst_n=0', 'r43,cf_hold_s=-1', 'r43,ma_tall_near=0', 'r43,edge_clear=2', 'r43,exit_bump=1.5'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    for ok in ('r43,edge_clear=1', 'r43,ma_hyst=1', 'r43,exit_bump=1', 'r43,ma_few=2', 'r43,bump=0', 'r42,bump=1'):
        zs.parse_spec(ok)
    r = World(_det('r42'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == zs.REPORT_VERSION_42 and r.mat_full is None and r.climb_frozen is None      # r42 reports unchanged
    r = World(_det('r43'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r43/1' and r.mat_full is False and r.mat_veto is False and r.climb_frozen is False and r.bump_on is False
    assert World(_det('r42,ma_hi=20'), []).step((0.0, 0.0, 0.0), 3).report_version == zs.REPORT_VERSION_42     # ma_hi alone is no option


# ------------------------------------------------------------------------------------------------------------------ C6 / C7
def test_c6_spread_on_the_top_7_lanes():
    lag = [12.0] * 7 + [4.5]                              # one lagging edge lane: all 8 lanes are >= 4 mm, spread 7.5 > 7
    assert _cand('r42', mid_lanes=lag, levels=(12.5, 12.0, 12.0)).mat_ahead is False
    assert _cand('r43,ma_top=0', mid_lanes=lag, levels=(12.5, 12.0, 12.0)).mat_ahead is False
    r = _cand('r43', mid_lanes=lag, levels=(12.5, 12.0, 12.0))
    assert r.mat_ahead is True and abs(r.mat_ahead_mm - 12.0) < 0.6                         # the level is the top-7 median
    spread = [12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0 + 8.0, 4.5]                         # still 8 mm apart inside the top 7: rejected
    assert _cand('r43', mid_lanes=spread, levels=(12.5, 12.0, 12.0)).mat_ahead is False
    on6 = [0, 1, 2, 4, 5, 7]
    assert _cand('r43', lanes_on=on6).mat_ahead is False                                    # 7 of 8 lanes still required


def test_c7_ceiling_20():
    lv = (19.5, 19.0, 19.0)
    assert _cand('r42', levels=lv).mat_ahead is False
    assert _cand('r43', levels=lv).mat_ahead is True
    assert _cand('r43', levels=(20.5, 20.2, 20.2)).mat_ahead is False                      # level > 20: still no


# ------------------------------------------------------------------------------------------------------------------ C2
def _lane_ok(det, ring, vals):
    H8 = np.zeros((8, 8))
    H8[:, ring] = vals
    return det._tall_veto(H8)


def test_c2_tall_narrow_veto_rules():
    d = _det('r43')
    nan = float('nan')
    ok = [10.0] * 8
    assert _lane_ok(d, 0, ok)[0] is False and _lane_ok(d, 1, ok)[0] is False
    v = ok.copy(); v[3] = v[4] = 21.5
    assert _lane_ok(d, 0, v)[0] is True and _lane_ok(d, 1, v)[0] is False                    # two neighbouring near lanes at 21.5; mid needs 23
    v = ok.copy(); v[3] = v[4] = 23.0
    assert _lane_ok(d, 1, v)[0] is True
    v = ok.copy(); v[3] = v[5] = 30.0                                                         # tall but not neighbouring, 30 over 10 = 20 lower: narrow rule
    assert _lane_ok(d, 0, v)[0] is True
    v = ok.copy(); v[3] = 22.0                                                                # one zone 22, both neighbours 12 lower
    assert _lane_ok(d, 1, v)[0] is True
    v = ok.copy(); v[3] = 22.0; v[2] = 15.0                                                   # one neighbour only 7 lower: not narrow
    assert _lane_ok(d, 1, v)[0] is False
    v = ok.copy(); v[3] = 22.0; v[2] = nan                                                    # next to a dropout: veto
    assert _lane_ok(d, 1, v)[0] is True
    v = ok.copy(); v[3] = 21.9                                                                # 21.9 < 22: nothing
    assert _lane_ok(d, 1, v)[0] is False
    v = ok.copy(); v[3] = nan; v[4] = 40.0                                                    # NaN is never raised: a single tall zone next to NaN vetoes (dropout rule)
    assert _lane_ok(d, 0, v)[0] is True
    v = [nan] * 8; v[4] = 30.0; v[5] = 30.0                                                   # two tall lanes, rest dropouts
    assert _lane_ok(d, 0, v)[0] is True
    assert _lane_ok(d, 0, [nan] * 8)[0] is False                                              # all NaN: nothing raised
    v = ok.copy(); v[0] = 22.0; v[1] = 12.0                                                   # edge lane with one neighbour
    assert _lane_ok(d, 0, v)[0] is True
    v = ok.copy(); v[7] = 22.0; v[6] = 20.0
    assert _lane_ok(d, 0, v)[0] is False


def test_c2_vetoes_the_candidate_and_the_deferral():
    lv = (25.5, 20.0, 20.0)                                       # near ring 25.5 in 8 lanes (two neighbours >= 21.5), mid 20 within the new ceiling
    assert _cand('r42,ma_hi=20', levels=lv).mat_ahead is True
    r = _cand('r43', levels=lv)
    assert r.mat_ahead is False and r.mat_veto is True
    r = _cand('r43,ma_veto=0', levels=lv)
    assert r.mat_ahead is True and r.mat_veto is False
    # in a creep the veto turns the deferral back into the margin stop
    for spec, defers in (('r42,ma_hi=20', True), ('r43', False)):
        w = RingWorld(_det(spec + NB), levels=lv)
        w.step((0.0, 0.0, 0.0), 6)
        _drive(w, 0.0, 0.45, 0.05)
        assert (('RAISED', 'mat_ahead') in _whys(w.out)) == defers, spec


# ------------------------------------------------------------------------------------------------------------------ C8
def test_c8_few_far_zones():
    lv = (15.5, 10.0, 2.0)                                       # the far ring reads 8 mm below the mid level: the far test fails (needs >= level - 3)
    assert _cand('r42', levels=lv).mat_ahead is False
    r = _cand('r43', FarWorld, levels=lv, far_on=[0, 1, 2, 3, 4, 5, 6, 7])
    assert r.mat_ahead is False and r.mat_full is False and r.mat_relaxed is False         # 8 far zones: the test applies and fails
    r = _cand('r43', FarWorld, levels=lv, far_on=[1, 2, 3])                                  # 3 valid far zones: r42 would test them
    assert r.mat_ahead is True and r.mat_relaxed is True and r.mat_full is False and r.mat_full_recent is False
    assert _cand('r42', FarWorld, levels=lv, far_on=[1, 2, 3]).mat_ahead is False
    assert _cand('r43,ma_few=0', FarWorld, levels=lv, far_on=[1, 2, 3]).mat_ahead is False
    r = _cand('r43', FarWorld, levels=lv, far_on=[])                                         # no far zone at all
    assert r.mat_ahead is True and r.mat_relaxed is True
    assert _cand('r42', FarWorld, levels=lv, far_on=[]).mat_ahead is False                    # r42 needs >= 2
    r = _cand('r43', FarWorld, levels=(15.5, 10.0, 10.0), far_on=[0, 1, 2, 3])               # 4 zones, passing test: a FULL candidate
    assert r.mat_ahead is True and r.mat_full is True and r.mat_relaxed is False and r.mat_full_recent is True
    r = _cand('r43', FarWorld, levels=(15.5, 10.0, 10.0), far_on=[0, 1, 2])                  # 3 zones, would pass: relaxed, not full
    assert r.mat_ahead is True and r.mat_relaxed is True and r.mat_full is False


def test_c8_peer_rule_for_the_deferral():
    def run(spec, peer):
        w = FarWorld(_det(spec + NB), levels=(15.5, 10.0, 10.0), far_on=[1, 2])
        w.step((0.0, 0.0, 0.0), 6, peer_full=peer)
        _drive(w, 0.0, 0.45, 0.05, peer_full=peer)
        return _whys(w.out)
    assert ('RAISED', 'mat_ahead') not in run('r43', None) and ('OBSTACLE', 'unresolved_at_margin') in run('r43', None)    # relaxed, no peer: no deferral
    assert ('RAISED', 'mat_ahead') not in run('r43', False)
    assert ('RAISED', 'mat_ahead') in run('r43', True)
    assert ('RAISED', 'mat_ahead') in run('r43,ma_few=2', None)                       # plain skip: no peer needed
    assert ('RAISED', 'mat_ahead') in run('r42', True)                                  # this scene's far ring equals the mid level: r42 defers too


def test_c8_peer_rule_on_a_failing_far_ring():
    def run(spec, peer):
        w = FarWorld(_det(spec + NB), levels=(11.5, 10.0, 2.0), far_on=[1, 2])      # 2 far zones, 8 mm below the level: the r42 far test fails
        w.step((0.0, 0.0, 0.0), 6, peer_full=peer)
        _drive(w, 0.0, 0.45, 0.05, peer_full=peer)
        return _whys(w.out)
    assert ('RAISED', 'mat_ahead') not in run('r42', True)
    assert ('RAISED', 'mat_ahead') not in run('r43', None)
    assert ('RAISED', 'mat_ahead') in run('r43', True)
    assert ('RAISED', 'mat_ahead') in run('r43,ma_few=2', None)


def test_c8_peer_not_needed_for_a_full_candidate():
    w = FarWorld(_det('r43' + NB), levels=(15.5, 10.0, 10.0), far_on=range(8))
    w.step((0.0, 0.0, 0.0), 6)
    _drive(w, 0.0, 0.45, 0.05)                                                           # no peer input at all, full candidate: defers as r42
    assert ('RAISED', 'mat_ahead') in _whys(w.out)


# ------------------------------------------------------------------------------------------------------------------ C1
def test_c1_bump_stop_floor_beyond():
    def run(spec, lv, n=8, **kw):
        w = RingWorld(_det(spec), x0=0.0, levels=lv)
        w.step((0.0, 0.0, 0.0), n, **kw)
        return w
    w = run('r43', (15.0, 15.0, 0.0))                           # near + mid 15 mm, the far ring reads floor: a block, not a mat
    seq = _whys(w.out)
    assert ('OBSTACLE', 'bump') in seq
    first = next(i for i, o in enumerate(w.out) if o.hazard_why == 'bump')
    assert first == 2 and w.out[first].bump_on is True                                       # 3 consecutive frames (0, 1, 2)
    assert all(o.hazard_why != 'bump' for o in run('r42', (15.0, 15.0, 0.0)).out)
    assert all(o.hazard_why != 'bump' for o in run('r43,bump=0', (15.0, 15.0, 0.0)).out)
    for lv in ((15.0, 15.0, 15.0), (15.5, 10.0, 10.0), (11.5, 11.5, 0.0), (30.0, 5.0, 25.0)):    # flat mat / below 12 / far not 8 lower
        assert all(o.hazard_why != 'bump' for o in run('r43', lv).out), lv
    # one lane only: not two neighbours
    w = RingWorld(_det('r43'), x0=0.0, levels=(15.0, 15.0, 0.0), lanes_on=[3])
    w.step((0.0, 0.0, 0.0), 8)
    assert all(o.hazard_why != 'bump' for o in w.out)
    w = RingWorld(_det('r43'), x0=0.0, levels=(15.0, 15.0, 0.0), lanes_on=[3, 5])
    w.step((0.0, 0.0, 0.0), 8)
    assert all(o.hazard_why != 'bump' for o in w.out)                                        # two lanes, not neighbours
    w = RingWorld(_det('r43'), x0=0.0, levels=(15.0, 15.0, 0.0), lanes_on=[3, 4])
    w.step((0.0, 0.0, 0.0), 8)
    assert any(o.hazard_why == 'bump' for o in w.out)


def test_c1_bump_is_held_half_a_second_and_not_deferrable():
    w = RingWorld(_det('r43'), x0=0.0, levels=(15.0, 15.0, 0.0))
    w.step((0.0, 0.0, 0.0), 5)
    n0 = sum(1 for o in w.out if o.hazard_why == 'bump')
    assert n0 == 3
    w.levels = (0.0, 0.0, 0.0)                                                              # the scene clears; the hold runs 0.5 s = 5 frames
    w.step((0.0, 0.0, 0.0), 12)
    bump = [i for i, o in enumerate(w.out) if o.hazard_why == 'bump']
    assert 7 <= len(bump) <= 9 and bump == list(range(bump[0], bump[-1] + 1))
    # with a mat-ahead candidate present (mid 15 mm, near 15, the far zone of the SAME lanes 8 mm lower) the bump wins over a deferral
    w = RingWorld(_det('r43' + NB), x0=0.0, levels=(15.0, 15.0, 6.0))
    w.step((0.0, 0.0, 0.0), 8)
    assert all(o.hazard_why != 'mat_ahead' for o in w.out) and any(o.hazard_why == 'bump' for o in w.out)


# ------------------------------------------------------------------------------------------------------------------ C9
def _stand_on_mat(spec, n, lv=(12.0, 12.0, 12.0), **kw):
    w = RingWorld(_det(spec), x0=-1.0, levels=lv)
    for i in range(n):
        w.step((0.0, 0.0, 0.0), 1, **(kw(i) if callable(kw) else kw))
    return w


def test_c9_climb_freeze_blocks_plateau_acceptance():
    acc = lambda w: w.out[-1].floor_class == 'mat'
    assert acc(_stand_on_mat('r42', 20))                                           # a flat 12 mm plateau is accepted when standing on it
    assert acc(_stand_on_mat('r43', 20))
    assert acc(_stand_on_mat('r42', 20, pitch_deg=-3.0))                           # r42: a climb pitch does not stop the acceptance
    w = _stand_on_mat('r43', 20, pitch_deg=-3.0)
    assert not acc(w) and w.out[-1].climb_frozen is True                           # r43: frozen while pitch < -2
    w = _stand_on_mat('r43,climb_freeze=0', 20, pitch_deg=-3.0)
    assert acc(w) and w.out[-1].climb_frozen is False
    # the freeze lasts 1.0 s after the pitch clears, then the plateau needs fresh frames
    w = RingWorld(_det('r43'), x0=-1.0, levels=(12.0, 12.0, 12.0))
    w.step((0.0, 0.0, 0.0), 10, pitch_deg=-3.0)
    seq = []
    for i in range(30):
        seq.append((w.step((0.0, 0.0, 0.0), 1, pitch_deg=-1.0).floor_class, w.out[-1].climb_frozen))
    first_free = next(i for i, k in enumerate(seq) if not k[1])
    first_mat = next(i for i, k in enumerate(seq) if k[0] == 'mat')
    assert 9 <= first_free <= 11 and first_mat > first_free + 3                    # about 1.0 s, then ms_nplat (5) fresh plateau frames
    # no pitch input at all: the freeze is inert (the wheel guard is the only input)
    w = _stand_on_mat('r43', 20)
    assert acc(w) and w.out[-1].climb_frozen is False


def test_c9_wheel_guard_alone_freezes():
    def wheels(i):
        return dict(wheels_mm=(3.0 * i, -3.0 * i))                                  # a 6 mm split per frame: slipping
    w = RingWorld(_det('r43'), x0=-1.0, levels=(12.0, 12.0, 12.0))
    for i in range(25):
        w.step((0.0, 0.0, 0.0), 1, **wheels(i))
    assert w.out[-1].climb_frozen is True and w.out[-1].floor_class != 'mat'
    w = RingWorld(_det('r43'), x0=-1.0, levels=(12.0, 12.0, 12.0))
    for i in range(25):
        w.step((0.0, 0.0, 0.0), 1, wheels_mm=(0.0, 0.0))
    assert w.out[-1].climb_frozen is False and w.out[-1].floor_class == 'mat'


# ------------------------------------------------------------------------------------------------------------------ C3a hysteresis
def test_c3a_hysteresis_option():
    def flicker(spec):
        w = RingWorld(_det(spec + NB), levels=(15.5, 10.0, 10.0))
        w.step((0.0, 0.0, 0.0), 6)
        x = 0.0
        flick = {}
        i = 0
        while x <= 0.45:
            if w.out and w.out[-1].hazard_why == 'mat_ahead' and not flick:
                flick[i] = True                                                       # one bad frame: the mid ring loses a lane's raise
                w.mid_lanes = [10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 10.0, 10.0]
            elif flick and i - min(flick) == 1:
                w.mid_lanes = None
            w.step((x, 0.0, 0.0), 1)
            x += 0.005
            i += 1
        return w
    base = flicker('r43')
    hyst = flicker('r43,ma_hyst=1')
    assert any(o.hazard_why == 'mat_ahead' for o in base.out) and any(o.hazard_why == 'mat_ahead' for o in hyst.out)
    nb = sum(1 for o in base.out if o.hazard == 'OBSTACLE'); nh = sum(1 for o in hyst.out if o.hazard == 'OBSTACLE')
    assert nh <= nb                                                                   # never more stops with the option than without


# ------------------------------------------------------------------------------------------------------------------ C4
def test_c4_exit_bump_helper():
    d = _det('r43,exit_bump=1')
    d.ms_level[:, :2] = 12.0                                                         # on a 12 mm mat
    H8 = np.zeros((8, 8)); H8[:, 0] = 0.0                                            # the floor beyond the mat's end: 12 below the level
    H8[3, 0] = 9.0
    assert d._exit_lanes(H8) is True                                                 # one lane 9 above the drop, flanks 0
    H8b = H8.copy(); H8b[2, 0] = 7.0                                                 # flank 7 > 6, width 2 run is lanes 2,3 only if both >= 8: no
    assert d._exit_lanes(H8b) is False
    H8c = H8.copy(); H8c[3, 0] = 7.5
    assert d._exit_lanes(H8c) is False                                               # 7.5 < 8
    H8d = np.full((8, 8), 12.0); H8d[3, 0] = 21.0
    assert d._exit_lanes(H8d) is False                                               # not in a drop (median at the level)
    H8e = H8.copy(); H8e[0, 0] = 9.0                                                 # edge lane (not interior)
    H8e[3, 0] = 0.0
    assert d._exit_lanes(H8e) is False
    H8f = H8.copy(); H8f[2:5, 0] = 9.0                                               # width 3 allowed
    assert d._exit_lanes(H8f) is True
    H8g = H8.copy(); H8g[1:5, 0] = 9.0                                               # width 4 not
    assert d._exit_lanes(H8g) is False
    H8h = np.zeros((8, 8)); H8h[3, 0] = 9.0; H8h[[0, 1, 5, 6, 7], 0] = 6.0   # fewer than 4 other lanes within +-4
    assert d._exit_lanes(H8h) is False


def test_c4_exit_bump_stops_after_three_frames():
    bump = [(-1.0, 1.0, 0.0, 0.03, 9.0)]                                            # a narrow 9 mm bump (lanes 2-3) in the drop off a 12 mm mat
    res = {}
    for spec in ('r43,exit_bump=1', 'r43'):
        w = RingWorld(_det(spec + NB), x0=-1.0, levels=(12.0, 12.0, 12.0))
        w.step((0.0, 0.0, 0.0), 20)                                                  # accept the 12 mm plateau
        assert w.out[-1].floor_class == 'mat'
        w.levels = (0.0, 0.0, 0.0)
        w.objs = bump
        w.step((0.0, 0.0, 0.0), 14)
        res[spec] = [o.hazard_why for o in w.out[20:] if o.hazard == 'OBSTACLE']
    assert len(res['r43,exit_bump=1']) >= 5 and set(res['r43,exit_bump=1']) == {'exit_bump'}      # 3 frames, then held 0.5 s
    assert res['r43'] == []                                                           # off in r43: the bump in the drop is not an OBSTACLE


# ------------------------------------------------------------------------------------------------------------------ C10
def test_c10_option_is_off_by_default_and_validated():
    assert zs.parse_spec('r43')['edge_clear'] == 0.0 and zs.parse_spec('r43,edge_clear=1')['edge_tol_hi'] == 7.0
    # a 12 mm plateau and a leftover 17.5 mm edge-ridge cell: r43 keeps the cell (17.5 - 12 = 5.5 > 4.5) and the region reaches the front ('mat_unconfirmed');
    # with C10 the lanes read at the plateau and the cell (<= 12 + 7) clears.  An 18.5 mm ridge (6.5 above, but the 'beyond' rule fires) is still an OBSTACLE.
    def run(spec, ridge):
        w = RingWorld(_det(spec + NB), x0=0.30, levels=(12.0, 12.0, 12.0), objs=[(0.30, 0.33, -0.10, 0.10, ridge)])
        w.step((0.0, 0.0, 0.0), 6)
        _drive(w, 0.0, 0.60, 0.05)
        return w
    w = run('r43', 17.5)
    assert ('OBSTACLE', 'mat_unconfirmed') in _whys(w.out) and len(w.out[-1].regions) == 1
    w = run('r43,edge_clear=1', 17.5)
    assert all(o.hazard != 'OBSTACLE' for o in w.out) and len(w.out[-1].regions) == 0
    w = run('r43,edge_clear=1', 18.5)
    assert any(o.hazard == 'OBSTACLE' for o in w.out)


# ------------------------------------------------------------------------------------------------------------------ r42 unchanged
def test_r43_options_off_equals_r42_on_the_scene():
    for kwargs in (dict(levels=(15.5, 10.0, 10.0)), dict(levels=(15.0, 15.0, 0.0)), dict(levels=(25.5, 20.0, 20.0))):
        a = _creep('r42', **kwargs)
        b = RingWorld(_det('r43,bump=0,ma_veto=0,ma_top=0,ma_few=0,climb_freeze=0,ma_hi=18' + NB), **kwargs)
        b.step((0.0, 0.0, 0.0), 6)
        _drive(b, 0.0, 0.45, 0.05)
        sa, sb = _whys(a.out), _whys(b.out)
        assert sa == sb, kwargs


def test_profile_r43c_is_r43_plus_c10():
    assert zs.PROFILES['r43c'] == dict(zs.PROFILES['r43'], edge_clear=1.0)
    assert zs.parse_spec('r43c')['edge_clear'] == 1.0 and zs.parse_spec('r43')['edge_clear'] == 0.0


def test_r43b_profile_is_r43_without_climb_freeze():
    assert zs.PROFILES['r43b'] == dict(zs.PROFILES['r43'], climb_freeze=0.0)
    assert zs.parse_spec('r43b')['climb_freeze'] == 0.0 and zs.parse_spec('r43')['climb_freeze'] == 1.0


def _c9det(**kw):
    d = zs.ZoneSpaceDetector.__new__(zs.ZoneSpaceDetector)
    d.kw = zs.parse_spec('r43,' + ','.join('%s=%s' % kv for kv in kw.items())) if kw else zs.parse_spec('r43')
    d.m_c9_wh = []; d.m_c9_last = None; d.m_c9_t0 = None; d.m_c9_frz = False; d.m_ph = []
    return d


def test_c9b_cap_releases_after_cf_max_s():
    d = _c9det(cf_max_s=1.0)
    d.m_in = (-5.0, None)
    assert d._c9_guard(0.0) is True
    assert d._c9_guard(0.9) is True
    assert d._c9_guard(1.2) is False          # same climb episode, past the cap
    d.m_in = (0.0, None)
    assert d._c9_guard(5.0) is False          # guard and hold over: episode ends
    d.m_in = (-5.0, None)
    assert d._c9_guard(6.0) is True           # a new episode freezes again


def test_c9c_still_releases_only_when_standing():
    d = _c9det(cf_still=1)
    d.m_in = (-5.0, None)
    d.m_ph = [(0.0, 0.0, 0.0), (0.5, 0.025, 0.0)]     # 0.05 m/s: moving
    assert d._c9_guard(0.5) is True
    d.m_ph = [(1.0, 0.1, 0.0), (1.5, 0.1, 0.0)]       # standing
    assert d._c9_guard(1.5) is False


def test_r43_c9_unchanged_by_new_defaults():
    d = _c9det()
    d.m_in = (-5.0, None)
    d.m_ph = [(1.0, 0.1, 0.0), (1.5, 0.1, 0.0)]
    assert d._c9_guard(1.5) is True and d._c9_guard(30.0) is True
    assert zs.PROFILES['r43d'] == dict(zs.PROFILES['r43'], cf_still=1.0)
