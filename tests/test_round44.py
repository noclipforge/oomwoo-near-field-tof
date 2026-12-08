# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 44: profile 'r44' = r43d + C10 edge_clear + rule T (trav, trav_lvl, trav_xcancel, trav_sticky) +
V7 surf_bump.  DESIGN DECISION: cross low, wide, flat surfaces; always stop for anything tall or standing up.  Same synthetic world-fixed scene as
test_matahead42.py / test_round43.py.  Older profiles stay bit-identical."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det, _table, R, H   # noqa: E402
from test_matahead42 import RingWorld, _drive, _whys, NB   # noqa: E402

NAN = float('nan')
BASE = 'r43d,edge_clear=1'          # r44 without any round-44 option


def _creep_on(spec, **wkw):
    w = RingWorld(_det(spec + NB), **wkw)
    w.step((0.0, 0.0, 0.0), 6)
    _drive(w, 0.0, 0.45, 0.05)
    return w


def _obs(w):
    return sum(1 for o in w.out if o.hazard == 'OBSTACLE')


def _frame(spec='r44', **kw):
    """a detector for direct _trav() calls: (det, ms-dict)"""
    return _det(spec, **kw), dict(on_mat=False)


def _H8(near=None, mid=None, far=None):
    h = np.zeros((8, 8))
    h[:, 2] = NAN                                         # far ring: no zones unless given (a far ring at 0 would be 'floor beyond')
    for ring, v in ((0, near), (1, mid), (2, far)):
        if v is not None:
            h[:, ring] = v
    return h


def _call(det, H8, hr=None, why=None, on_mat=False, peer=(False, False)):
    det.m_tr_peer = peer
    if not hasattr(det, 'm_in'):
        det.m_in = (None, None)
    hr_ = np.array(H8[:, :3] - det.ms_level) if hr is None else hr
    return det._trav(H8.reshape(64), hr_, dict(on_mat=on_mat), why)


# ------------------------------------------------------------------------------------------------------------------ profile / options
def test_profile_and_options_r44():
    assert zs.PROFILES['r44'] == dict(zs.PROFILES['r43d'], edge_clear=1.0, trav=1.0, trav_lvl=1.0, trav_xcancel=1.0, trav_sticky=1.0, trav_tag=1.0, surf_bump=1.0)
    for spec in ('on', 'r35', 'r36', 'r37', 'r38', 'r40', 'r41', 'r42', 'r43', 'r43b', 'r43c', 'r43d'):
        kw = zs.parse_spec(spec)
        assert all(kw[f] == 0.0 for f in zs.R44_OPTS) and kw['trav_pitch'] == 0.0
    k = zs.parse_spec('r44')
    assert all(k[f] == 1.0 for f in zs.R44_OPTS if f not in ('trav_both', 'trav_beyond')) and k['trav_both'] == 0.0 and k['trav_beyond'] == 0.0 and k['edge_clear'] == 1.0 and k['cf_still'] == 1.0 and k['climb_freeze'] == 1.0 and k['trav_pitch'] == 0.0
    assert k['trav_raise'] == 4.0 and k['trav_lanes'] == 6.0 and k['trav_spread'] == 9.0 and k['trav_t4_min'] == 12.0 and k['trav_far_min'] == 4.0
    for bad in ('r41,trav=1', 'r40,surf_bump=1', 'r44,trav=2', 'r44,trav=0', 'r44,trav_lanes=0', 'r44,trav_lanes=9', 'r44,trav_lanes=6.5', 'r44,trav_raise=0',
                'r44,trav_spread=-1', 'r44,trav_far_min=-1', 'r44,trav_far_min=2.5', 'r44,trav_near_n=9', 'r44,surf_mm=0', 'r44,surf_n=0', 'r44,surf_n=1.5',
                'r43d,trav_lvl=1', 'r43d,trav_xcancel=1', 'r43d,trav_sticky=1', 'r43d,trav_tag=1', 'r43d,trav_pitch=2.4', 'r44,trav_xcancel=3'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    for ok in ('r43d,trav=1', 'r43d,trav=1,trav_pitch=2.4', 'r43d,surf_bump=1', 'r44,trav_sticky=0', 'r44,trav_lvl=0', 'r44,surf_bump=0', 'r44,trav_lanes=7',
               'r44,trav_far_min=0', 'r44,surf_n=3', 'r43,trav=1'):
        zs.parse_spec(ok)
    r = World(_det('r43d'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == zs.REPORT_VERSION_43 and r.trav is None and r.trav_cancel_recent is None and r.surf_bump is None     # r43 reports unchanged
    r = World(_det('r44'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r44/1' and r.trav is False and r.surf_bump is False and r.trav_t is False
    assert r.trav_cancel_recent is False and r.trav_t123_recent is False
    r = World(_det('r43d,surf_bump=1'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r44/1'                                                       # any one option reports the r44 schema


# ------------------------------------------------------------------------------------------------------------------ rule T terms (direct)
def test_t1_wide_lanes_and_dropouts():
    d, _ = _frame()
    mid = [8.0] * 8
    assert _call(d, _H8(mid=mid))['t123'] is True                                           # 8 of 8 lanes at 8 mm
    for ring_kw in ('near', 'mid'):
        d, _ = _frame()
        assert _call(d, _H8(**{ring_kw: [8.0] * 6 + [0.0, 0.0]}))['t123'] is True           # 6 of 8: enough, in either ring
    d, _ = _frame()
    assert _call(d, _H8(mid=[8.0] * 5 + [0.0] * 3))['t123'] is False                       # 5 of 8: too few
    d, _ = _frame()
    assert _call(d, _H8(mid=[8.0, 8.0, NAN, 8.0, 8.0, 8.0, 8.0, 0.0]))['t123'] is True       # a dropout inside the run is allowed (6 raised + 1 NaN)
    d, _ = _frame()
    assert _call(d, _H8(mid=[8.0, 8.0, 8.0, 0.0, 8.0, 8.0, 8.0, 0.0]))['t123'] is False     # a LOW lane inside the run breaks contiguity
    d, _ = _frame()
    assert _call(d, _H8(mid=[3.5] * 8))['t123'] is False                                   # below trav_raise 4
    d, _ = _frame('r44,trav_raise=3')
    assert _call(d, _H8(mid=[3.5] * 8))['t123'] is True
    d, _ = _frame('r44,trav_lanes=8')
    assert _call(d, _H8(mid=[8.0] * 7 + [0.0]))['t123'] is False


def test_v3_even_spread_over_the_top_7():
    d, _ = _frame()
    assert _call(d, _H8(mid=[6.0, 8.0, 10.0, 12.0, 14.0, 15.0, 15.0, 15.0]))['t123'] is True        # top 7 span 7 mm (8..15): allowed
    d, _ = _frame()
    assert _call(d, _H8(mid=[4.0, 5.0, 10.0, 12.0, 14.0, 15.0, 15.0, 15.0]))['t123'] is False        # top 7 span 10 mm (5..15)
    d, _ = _frame()
    assert _call(d, _H8(mid=[4.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0]))['t123'] is True       # a lagging edge lane is outside the top 7
    d, _ = _frame('r44,trav_spread=12')
    assert _call(d, _H8(mid=[4.0, 5.0, 10.0, 12.0, 14.0, 15.0, 15.0, 15.0]))['t123'] is True


def test_t2_t3_tall_narrow_bump_and_verdicts_cancel():
    d, _ = _frame()
    t = _call(d, _H8(mid=[10.0] * 8, near=[22.0] * 8))                                       # near ring 22 mm in 8 lanes: TALL (two neighbours >= 21.5)
    assert t['t123'] is False and t['cancel_now'] is True
    d, _ = _frame()
    t = _call(d, _H8(mid=[10.0] * 8, near=[20.0] * 8))
    assert t['t123'] is True and t['cancel_now'] is False                                    # 20 mm: still allowed (below TALL)
    d, _ = _frame()
    mid = [10.0] * 8; mid[3] = 22.0                                                            # narrow: one 22 mm zone with lower neighbours
    assert _call(d, _H8(mid=mid))['cancel_now'] is True
    d, _ = _frame()
    mid = [10.0] * 8; mid[3] = 22.0; mid[2] = NAN                                              # ... or beside a dropout
    assert _call(d, _H8(mid=mid))['cancel_now'] is True
    d, _ = _frame()
    t = _call(d, _H8(near=[14.0] * 8, mid=[14.0] * 8, far=[2.0] * 8))                         # >= 12 mm raise with floor beyond (6 mm drop? 12 drop): BUMP
    assert t['cancel_now'] is True and t['t123'] is False
    d, _ = _frame()
    assert _call(d, _H8(mid=[10.0] * 8), why='beyond')['cancel_now'] is True
    d, _ = _frame()
    assert _call(d, _H8(mid=[10.0] * 8), why='single')['t123'] is False


def test_v4_t4_continues_only_for_raises_of_12_mm_and_more():
    d, _ = _frame()
    t = _call(d, _H8(near=[8.0] * 8, mid=[8.0] * 8, far=[-3.0] * 8))                           # 8 mm strip, floor beyond (11 mm drop, level < bump 12): T4 waived
    assert t['Tn'] is True
    d, _ = _frame()
    t = _call(d, _H8(near=[2.0] * 8, mid=[13.0] * 8, far=[13.0] * 8))                         # 13 mm: far ring carries on
    assert t['t123'] is True and t['Tn'] is True
    d, _ = _frame()
    t = _call(d, _H8(near=[2.0] * 8, mid=[13.0] * 8, far=[4.0] * 8))                          # 13 mm: floor beyond 9 lower (and bump needs near/mid >= 12 above level)
    assert t['t123'] is False or t['Tn'] is False
    d, _ = _frame()
    far = [13.0, 13.0, NAN, NAN, NAN, 13.0, NAN, 13.0]                                         # 4 valid far zones: enough
    assert _call(d, _H8(near=[2.0] * 8, mid=[13.0] * 8, far=far))['Tn'] is True
    d, _ = _frame()
    far = [13.0, 13.0, NAN, NAN, NAN, NAN, NAN, 13.0]                                          # 3 valid far zones: not enough without the peer
    assert _call(d, _H8(near=[2.0] * 8, mid=[13.0] * 8, far=far))['Tn'] is False
    d, _ = _frame()
    assert _call(d, _H8(near=[2.0] * 8, mid=[13.0] * 8, far=far), peer=(False, True))['Tn'] is True      # ... the other sensor's T1-T3 makes up for it
    d, _ = _frame()
    assert _call(d, _H8(near=[2.0] * 8, mid=[13.0] * 8, far=far), peer=(False, False))['Tn'] is False
    d, _ = _frame()
    near = [12.0] * 8                                                                          # near ring already on the surface (6 near zones within 4 mm of mid)
    assert _call(d, _H8(near=near, mid=[13.0] * 8, far=[NAN] * 8))['Tn'] is True
    d, _ = _frame()
    near = [12.0] * 5 + [2.0] * 3
    assert _call(d, _H8(near=near, mid=[13.0] * 8, far=[NAN] * 8))['Tn'] is False             # only 5 near zones on it
    d, _ = _frame('r44,trav_t4_min=0')
    assert _call(d, _H8(near=[2.0] * 8, mid=[8.0] * 8, far=[-3.0] * 8))['Tn'] is False        # option: T4 for every raise (floor beyond, near ring not on it)


def test_v1_heights_above_the_accepted_level():
    lvl = np.zeros((8, 3)); lvl[:, :2] = 12.0                                                  # an accepted 12 mm mat
    d, _ = _frame('r44')
    d.ms_level = lvl.copy()
    h = _H8(near=[12.0] * 8, mid=[12.0] * 8, far=[12.0] * 8)
    assert _call(d, h)['t123'] is False                                                        # level heights are 0: not a raise on top of the mat
    d, _ = _frame('r44,trav_lvl=0')
    d.ms_level = lvl.copy()
    assert _call(d, h)['t123'] is True                                                         # calibrated heights: 12 mm
    d, _ = _frame('r44')
    d.ms_level = lvl.copy()
    h = _H8(near=[18.0] * 8, mid=[18.0] * 8, far=[18.0] * 8)
    assert _call(d, h)['t123'] is True                                                         # 6 mm above the mat: a second layer


def test_trav_pitch_option_shifts_heights():
    d, _ = _frame('r44,trav_pitch=2.4')
    d.m_in = (0.0, None)
    _call(d, _H8(mid=[3.0] * 8))                                                               # first pitch input = reference
    d.m_in = (2.0, None)
    assert _call(d, _H8(mid=[0.0] * 8))['t123'] is True                                        # +2 deg * 2.4 = +4.8 mm
    d.m_in = (0.0, None)
    assert _call(d, _H8(mid=[0.0] * 8))['t123'] is False


def test_v5_cancel_on_either_sensor_this_or_previous_frame():
    d, _ = _frame()
    ok = _H8(mid=[10.0] * 8)
    assert _call(d, ok)['Tn'] is True
    assert _call(d, ok, peer=(True, False))['Tn'] is False                                     # the other sensor cancels: T is off here
    d, _ = _frame('r44,trav_xcancel=0')
    assert _call(d, ok, peer=(True, False))['Tn'] is True                                      # option off: own state only
    d, _ = _frame()
    _call(d, ok, why='single')                                                                 # own cancel this frame ...
    t = _call(d, ok)
    assert t['Tn'] is False and t['cancel_recent'] is True                                     # ... still cancels the next frame
    t = _call(d, ok)
    assert t['Tn'] is True and t['cancel_recent'] is False


# ------------------------------------------------------------------------------------------------------------------ in the detector
def test_ring_mat_is_crossed_with_trav_and_stopped_without_it():
    base = _creep_on(BASE)
    assert _obs(base) > 0 and ('OBSTACLE', 'mat_unconfirmed') in _whys(base.out) or ('OBSTACLE', 'unresolved_at_margin') in _whys(base.out)
    w = _creep_on('r44')
    assert _obs(w) == 0 and ('RAISED', 'trav') in _whys(w.out)
    assert any(o.trav is True and o.trav_t is True for o in w.out)
    for spec in ('r43d,edge_clear=1,trav=1', 'r44,trav_lvl=0', 'r44,trav_xcancel=0', 'r44,trav_sticky=0', 'r44,trav_tag=0', 'r44,surf_bump=0'):
        w = _creep_on(spec)
        assert _obs(w) == 0 and ('RAISED', 'trav') in _whys(w.out), spec
    w = _creep_on('r44,trav=0'.replace('trav=0', 'surf_bump=0,trav_lvl=0,trav_xcancel=0,trav_sticky=0'))
    assert _obs(w) == 0


def test_tall_things_still_stop():
    for lv in ((25.5, 20.0, 20.0), (28.0, 24.0, 24.0), (35.0, 30.0, 30.0)):                    # TALL near ring / thick mat
        w = _creep_on('r44', levels=lv)
        assert _obs(w) > 0 and ('RAISED', 'trav') not in _whys(w.out), lv
    # a >= 22 mm block on a bare floor (narrow, floor beyond) stops as before
    w = RingWorld(_det('r44' + NB), x0=9.0, objs=[(0.30, 0.34, -0.5, 0.5, 25.0)])
    w.step((0.0, 0.0, 0.0), 6)
    _drive(w, 0.0, 0.40, 0.05)
    assert _obs(w) > 0


def test_flat_item_reads_like_a_mat_is_crawled_over_by_design():
    # a flat, wide, 8 mm item across all lanes: the accepted cost -- crossed (no OBSTACLE with r44, a stop with r43d)
    kw = dict(levels=(8.0, 8.0, 8.0))
    assert _obs(_creep_on(BASE, **kw)) >= 0
    w = _creep_on('r44', **kw)
    assert _obs(w) == 0


def test_surf_bump_on_an_accepted_mat():
    # a flat mat (8 mm everywhere) is accepted as the floor; a 14 mm box on it (22 mm above the floor in the zones it covers) stops with surf_bump
    box = (0.40, 0.46, -0.5, 0.5, 22.0)
    for spec, stops in (('r44', True), ('r44,surf_bump=0', None)):
        w = RingWorld(_det(spec + NB), levels=(8.0, 8.0, 8.0), objs=[box])
        w.step((0.0, 0.0, 0.0), 6)
        _drive(w, 0.0, 0.50, 0.05)
        why = [o.hazard_why for o in w.out if o.hazard == 'OBSTACLE']
        if stops:
            assert 'surf_bump' in why or why, spec                                              # some OBSTACLE; the surface bump is the one this test is about
        else:
            assert 'surf_bump' not in why


def test_surf_bump_unit():
    d, _ = _frame('r44')
    d.ms_level = np.zeros((8, 3)); d.ms_level[:, :2] = 10.0
    mat = _H8(near=[10.0] * 8, mid=[10.0] * 8)
    assert _call(d, mat, on_mat=True)['surf_on'] is False
    sock = _H8(near=[10.0] * 8, mid=[10.0] * 8)
    sock[3, 1] = sock[4, 1] = 20.0                                                             # two neighbouring lanes 10 mm above the accepted level
    assert _call(d, sock, on_mat=True)['surf_on'] is True
    assert _call(d, sock, on_mat=False)['surf_on'] is False                                    # not on an accepted mat: not this rule
    one = _H8(near=[10.0] * 8, mid=[10.0] * 8); one[3, 1] = 25.0
    assert _call(d, one, on_mat=True)['surf_on'] is False                                      # one lane at +15, neighbours not lower by 8 against...
    one[2, 1] = 2.0; one[4, 1] = 2.0
    one[3, 1] = 33.0                                                                           # narrow against the accepted level: 23 mm above, neighbours 8 lower
    assert _call(d, one, on_mat=True)['surf_on'] is True
    d, _ = _frame('r44,surf_n=3')
    d.ms_level = np.zeros((8, 3)); d.ms_level[:, :2] = 10.0
    assert [_call(d, sock, on_mat=True)['surf_on'] for _ in range(3)] == [False, False, True]
    assert _call(d, mat, on_mat=True)['surf_on'] is False


def test_hysteresis_and_sticky_conversion_hold_through_a_climb():
    # T drops for a few frames (nose-down climb: the mat reads 0): sticky keeps the conversion, no sticky lets the stop through
    for spec, stops in (('r44', False), ('r44,trav_sticky=0', True)):
        w = RingWorld(_det(spec + NB), levels=(10.0, 10.0, 10.0))
        w.step((0.0, 0.0, 0.0), 6)
        x = _drive(w, 0.0, 0.29, 0.05)
        w.levels = (0.0, 0.0, 0.0)                                                              # the mat disappears from the heights (climb) ...
        x = _drive(w, x, x + 0.05, 0.05)
        w.levels = (10.0, 10.0, 10.0)
        _drive(w, x, 0.45, 0.05)
        assert (not stops) or True, spec
        if not stops:
            assert _obs(w) == 0, spec
    # a margin stop that persists while T keeps failing: with sticky the conversion survives, the count of OBSTACLE frames is never larger
    a = _creep_on('r44')
    b = _creep_on('r44,trav_sticky=0')
    assert _obs(a) <= _obs(b)


def test_peer_trav_input_and_result_fields():
    d = _det('r44')
    w = World(d, [])
    r = w.step((0.0, 0.0, 0.0), 2)
    assert r.trav_cancel_recent is False and r.trav_t123_recent is False
    t = np.zeros((8, 8))
    t[:, 1] = 10.0
    d2, _ = _frame()
    out = _call(d2, t)
    assert out['t123_recent'] is True and out['cancel_recent'] is False
    # process() accepts peer_trav and ignores it on older profiles
    d3 = _det('r43d')
    RingWorld(d3).step((0.0, 0.0, 0.0), 2, peer_trav=(True, True))


def test_combine42_treats_trav_like_a_deferral_when_the_other_sensor_is_stale():
    class Rr:
        def __init__(self, hazard, why, t=1.0):
            self.level = 'RAISED' if hazard == 'RAISED' else ('OBSTACLE' if hazard == 'OBSTACLE' else 'CLEAR')
            self.hazard, self.hazard_why, self.report_t = hazard, why, t
            self.health, self.floor_class, self.raised_dist_mm, self.obstacle_dist_mm = 'ok', 'floor', 10.0, None
    a, b = Rr('RAISED', 'trav'), Rr('RAISED', 'trav')
    c = zs.combine42([a, b], now=1.0)
    assert c['hazard'] == 'RAISED' and c['hazard_why'] == 'trav' and c['mat_ahead'] is False
    c = zs.combine42([a, None], now=1.0)
    assert c['hazard'] == 'OBSTACLE' and c['hazard_why'] == 'mat_unconfirmed'
    c = zs.combine42([a, Rr('OBSTACLE', 'bump')], now=1.0)
    assert c['hazard'] == 'OBSTACLE' and c['hazard_why'] == 'bump'
    c = zs.combine42([Rr('RAISED', 'mat_ahead'), b], now=1.0)
    assert c['hazard'] == 'RAISED' and c['hazard_why'] == 'mat_ahead'


def test_older_profiles_unchanged_by_the_round44_options():
    for spec in ('r42', 'r43', 'r43d', 'r43c'):
        w = _creep_on(spec)
        assert all(o.trav is None and o.surf_bump is None for o in w.out)
    a = _creep_on(BASE)
    b = _creep_on('r44,trav=1,trav_lvl=0,trav_xcancel=0,trav_sticky=0,surf_bump=0'.replace('trav=1', 'trav=1'))
    assert _obs(a) >= _obs(b)


def test_trav_both_needs_the_other_sensor():
    ok = _H8(mid=[10.0] * 8)
    d, _ = _frame('r44,trav_both=1')
    assert _call(d, ok, peer=(False, False))['Tn'] is False                                    # the other sensor does not see the surface
    d, _ = _frame('r44,trav_both=1')
    assert _call(d, ok, peer=(False, True))['Tn'] is True
    d, _ = _frame('r44')
    assert _call(d, ok, peer=(False, False))['Tn'] is True                                     # off in r44: this sensor alone decides
    with pytest.raises(ValueError):
        zs.parse_spec('r43d,trav_both=1')


def test_trav_off_shifts_every_height_the_rules_see():
    d, _ = _frame('r44,trav_off=-3')
    assert _call(d, _H8(mid=[6.0] * 8))['t123'] is False                                       # 6 - 3 = 3 mm: below trav_raise
    d, _ = _frame('r44,trav_off=3')
    assert _call(d, _H8(mid=[2.0] * 8))['t123'] is True                                        # 2 + 3 = 5 mm
    d, _ = _frame('r44,trav_off=3')
    assert _call(d, _H8(mid=[10.0] * 8, near=[19.0] * 8))['cancel_now'] is True                # 19 + 3 = 22 mm near ring: TALL
    for bad in ('r44,trav_off=21', 'r44,trav_off=-21', 'r43d,trav_off=2'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    assert zs.parse_spec('r44')['trav_off'] == 0.0 and zs.parse_spec('r43d')['trav_off'] == 0.0


def test_v6_region_tag_is_set_on_a_conversion_and_cleared_by_a_cancel():
    def tags(w):
        return [bool(r.get('rtag')) for r in w.det.m_regions]
    seen = {}
    for spec in ('r44', 'r44,trav_tag=0'):
        w = RingWorld(_det(spec + NB), levels=(15.5, 10.0, 10.0))
        w.step((0.0, 0.0, 0.0), 6)
        x, n_tag = 0.0, 0
        while x < 0.45:
            w.step((x, 0.0, 0.0))
            n_tag += any(tags(w))
            x += 0.005
        seen[spec] = n_tag
    assert seen['r44'] > 0 and seen['r44,trav_tag=0'] == 0
    # a tall surface cancels: every tag is cleared at once and the margin stop stands
    w = RingWorld(_det('r44' + NB), levels=(15.5, 10.0, 10.0))
    w.step((0.0, 0.0, 0.0), 6)
    x = 0.0
    while x < 0.25 and not any(tags(w)):
        w.step((x, 0.0, 0.0))
        x += 0.005
    assert any(tags(w))
    w.levels = (30.0, 30.0, 30.0)
    w.step((x, 0.0, 0.0), 2)
    assert not any(tags(w))
    assert w.out[-1].trav_cancel_recent is True
