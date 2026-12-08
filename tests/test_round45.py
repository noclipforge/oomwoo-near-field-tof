# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 45: S1 surf_narrow (a sock lying along a mat: one narrow zone >= sn_hi above the surface level whose lane
neighbours are lower) and S2 trav_thick (rule T is not allowed on a surface >= th mm above the CALIBRATED floor).  r44 and older profiles stay bit-identical."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det   # noqa: E402
from test_round44 import _frame, _H8, _call, NAN   # noqa: E402


def _mat(spec='r45a'):
    d, _ = _frame(spec)
    d.ms_level = np.zeros((8, 3))
    d.ms_level[:, :2] = 10.0
    return d


def _sock(level=10.0, rise=10.0, lane=3, ring=1, drop=8.0):
    h = _H8(near=[level] * 8, mid=[level] * 8)
    h[lane, ring] = level + rise
    return h


def _run(d, h, n, on_mat=True):
    return [_call(d, h, on_mat=on_mat)['sn_on'] for _ in range(n)]


# ------------------------------------------------------------------------------------------------------------------ profiles / options
def test_profiles_and_options_r45():
    assert zs.R45_OPTS == ('surf_narrow', 'trav_thick')
    for spec in ('on', 'r35', 'r36', 'r37', 'r38', 'r40', 'r41', 'r42', 'r43', 'r43b', 'r43c', 'r43d', 'r44'):
        k = zs.parse_spec(spec)
        assert k['surf_narrow'] == 0.0 and k['trav_thick'] == 0.0
    assert zs.PROFILES['r44'] == dict(zs.PROFILES['r43d'], edge_clear=1.0, trav=1.0, trav_lvl=1.0, trav_xcancel=1.0, trav_sticky=1.0, trav_tag=1.0, surf_bump=1.0)
    seen = []
    for i, (hi, dr, n) in enumerate(zs.R45_S1):
        p = zs.PROFILES['r45' + 'abcdefghijkl'[i]]
        assert p == dict(zs.PROFILES['r44'], surf_narrow=1.0, sn_hi=hi, sn_drop=dr, sn_n=n)
        seen.append((hi, dr, n))
    assert len(set(seen)) == 12 and seen[0] == (10.0, 6.0, 3.0) and seen[-1] == (6.0, 4.0, 2.0)
    for th, c in ((20.0, 'm'), (22.0, 'n'), (24.0, 'o')):
        assert zs.PROFILES['r45' + c] == dict(zs.PROFILES['r44'], trav_thick=th)
    for c, th, s1 in (('p', 20.0, 'a'), ('q', 20.0, 'e'), ('r', 20.0, 'i'), ('s', 22.0, 'l'), ('t', 24.0, 'l')):          # S1 + S2 combinations
        assert zs.PROFILES['r45' + c] == dict(zs.PROFILES['r45' + s1], trav_thick=th)
    assert zs.PROFILES['r45'] == zs.PROFILES['r45m'] == dict(zs.PROFILES['r44'], trav_thick=20.0)       # the decision-rule winner
    assert zs.parse_spec('r45')['trav_thick'] == 20.0 and zs.parse_spec('r45')['surf_narrow'] == 0.0
    for bad in ('r44,surf_narrow=2', 'r44,sn_hi=0', 'r44,sn_n=0', 'r44,sn_n=1.5', 'r44,sn_drop=-1', 'r44,trav_thick=-1', 'r41,trav_thick=20', 'r40,surf_narrow=1'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    zs.parse_spec('r43d,surf_narrow=1')                         # S1 on a mat does not need T
    r = World(_det('r44'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r44/1' and r.surf_narrow is None
    r = World(_det('r45a'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r45/1' and r.surf_narrow is False
    r = World(_det('r45m'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r45/1' and r.surf_narrow is False


# ------------------------------------------------------------------------------------------------------------------ S1 on an accepted mat
def test_s1_on_mat_one_zone_with_lower_neighbours():
    d = _mat()                                                  # r45a: sn_hi 10, sn_drop 6, sn_n 3
    sock = _sock(rise=11.0)
    assert _run(d, sock, 3) == [False, False, True]
    assert _run(d, _H8(near=[10.0] * 8, mid=[10.0] * 8), 1) == [False]
    assert _run(d, sock, 3) == [False, False, True]             # the count restarted
    assert _run(_mat(), sock, 4, on_mat=False) == [False] * 4   # not on a mat, no T: not this rule
    assert _run(_mat(), _sock(rise=9.5), 4) == [False] * 4      # below sn_hi
    h = _H8(near=[10.0] * 8, mid=[10.0] * 8)
    h[3, 1] = 21.0
    h[2, 1] = h[4, 1] = 16.5                                    # neighbours only 4.5 lower (sn_drop 6)
    assert _run(_mat(), h, 4) == [False] * 4
    h = _H8(near=[10.0] * 8, mid=[10.0] * 8)
    h[3, 1] = h[4, 1] = 21.0                                    # two neighbouring raised lanes: the wide kind (surf_bump), not narrow
    assert _run(_mat(), h, 4) == [False] * 4
    h = _sock(rise=11.0)
    h[2, 1] = NAN                                               # a dropout neighbour counts as not-lower
    assert _run(_mat(), h, 4) == [False] * 4
    assert _run(_mat(), _sock(rise=11.0, lane=0), 3) == [False, False, True]    # edge lane: its single neighbour is the test
    assert _run(_mat(), _sock(rise=11.0, ring=0), 3) == [False, False, True]    # the near ring counts too


def test_s1_variants_hi_drop_n():
    for spec, rise in (('r45g', 8.5), ('r45k', 6.5), ('r45a', 10.5), ('r45b', 10.5)):
        k = zs.parse_spec(spec)
        d = _mat(spec)
        h = _H8(near=[10.0] * 8, mid=[10.0] * 8)
        h[3, 1] = 10.0 + rise
        h[2, 1] = h[4, 1] = 10.0 + rise - k['sn_drop'] - 0.5
        n = _run(d, h, int(k['sn_n']) + 1)
        assert n.index(True) == int(k['sn_n']) - 1, (spec, n)
        h2 = np.array(h)
        h2[3, 1] = 10.0 + k['sn_hi'] - 0.5                       # just below sn_hi
        h2[2, 1] = h2[4, 1] = 0.0
        assert _run(_mat(spec), h2, int(k['sn_n']) + 1) == [False] * (int(k['sn_n']) + 1)


# ------------------------------------------------------------------------------------------------------------------ S1 while T holds
def test_s1_while_t_holds_and_cancels_t():
    d, _ = _frame('r45l')                                       # r45l: sn_hi 6, drop 4, n 2
    flat = _H8(near=[8.0] * 8, mid=[8.0] * 8)                   # a wide 8 mm surface: T holds (level < 12 so no T4)
    t = _call(d, flat)
    assert t['Tn'] is True and t['sn_on'] is False
    sock = _H8(near=[8.0] * 8, mid=[8.0] * 8)
    sock[3, 1] = 15.0                                           # one mid zone 7 mm above the surface
    sock[2, 1] = sock[4, 1] = 10.0                              # neighbours 5 mm lower than the zone
    t1 = _call(d, sock)
    t2 = _call(d, sock)
    assert t1['sn_on'] is False and t2['sn_on'] is True
    assert t2['Tn'] is False and t2['cancel_now'] is True and t2['cancel_recent'] is True      # cancels T (the peer is told through cancel_recent)
    assert _call(d, flat)['Tn'] is False                        # one frame of cancel hysteresis
    d, _ = _frame('r45l')
    bare = _H8(near=[0.0] * 8, mid=[0.0] * 8)
    bare[3, 1] = 7.0
    assert [_call(d, bare)['sn_on'] for _ in range(4)] == [False] * 4      # no mat, no T: S1 does not act on a bare floor


def test_s1_without_trav_works_on_a_mat_alone():
    d = _det('r43d,surf_narrow=1,sn_hi=8,sn_drop=6,sn_n=1')
    d.ms_level = np.zeros((8, 3))
    d.ms_level[:, :2] = 10.0
    d.m_in = (None, None)
    d.m_tr_peer = (False, False)
    h = _sock(rise=9.0)
    assert d._trav(h.reshape(64), np.array(h[:, :3]) - d.ms_level, dict(on_mat=True), None)['sn_on'] is True


def test_s1_in_the_detector_is_off_in_r44():
    from test_matahead42 import RingWorld, _drive, NB
    item = (0.40, 0.46, -0.03, 0.03, 20.0)
    res = {}
    for spec in ('r44', 'r45k'):
        w = RingWorld(_det(spec + NB), levels=(8.0, 8.0, 8.0), objs=[item])
        w.step((0.0, 0.0, 0.0), 6)
        _drive(w, 0.0, 0.50, 0.05)
        res[spec] = {o.hazard_why for o in w.out if o.hazard == 'OBSTACLE'}
    assert 'surf_narrow' not in res['r44']
    assert res['r45k']                                          # the item is stopped for (which rule fires first depends on the scene geometry)


# ------------------------------------------------------------------------------------------------------------------ S2
def test_s2_thick_surface_is_no_rule_t_surface():
    for spec, th in (('r45m', 20.0), ('r45n', 22.0), ('r45o', 24.0)):
        d, _ = _frame(spec)
        lo = _H8(near=[th - 1.0] * 8, mid=[th - 1.0] * 8, far=[th - 1.0] * 8)
        hi = _H8(near=[th + 1.0] * 8, mid=[th + 1.0] * 8, far=[th + 1.0] * 8)
        t = _call(d, hi)
        assert t['Tn'] is False and t['cancel_now'] is True and t['t123'] is False
        d, _ = _frame(spec)
        t = _call(d, lo)
        assert t['cancel_now'] == (th - 1.0 >= 21.5)             # below the threshold the r44 rules decide (TALL starts at 21.5 near)
    d, _ = _frame('r44')
    assert _call(d, _H8(near=[19.0] * 8, mid=[19.0] * 8, far=[19.0] * 8))['Tn'] is True        # r44: unchanged
    d, _ = _frame('r45m')
    h = _H8(near=[8.0] * 8, mid=[8.0] * 8)
    h[3, 1] = 20.5                                              # one lane alone is no thick surface
    assert _call(d, h)['cancel_now'] is False
    d, _ = _frame('r45m')
    h2 = _H8(near=[8.0] * 8, mid=[8.0] * 8)
    h2[3, 1] = h2[4, 1] = 20.5
    assert _call(d, h2)['cancel_now'] is True


def test_s2_uses_the_calibrated_floor_not_the_accepted_level():
    d, _ = _frame('r45m')
    d.ms_level = np.zeros((8, 3))
    d.ms_level[:, :2] = 12.0                                    # heights above the accepted level 8, above the calibrated floor 20.5
    h = _H8(near=[20.5] * 8, mid=[20.5] * 8, far=[20.5] * 8)
    t = _call(d, h)
    assert t['cancel_now'] is True and t['Tn'] is False


def test_r44_unchanged_by_the_round45_options_off():
    a = World(_det('r44'), [])
    b = World(_det('r44,surf_narrow=0,trav_thick=0'), [])
    ra = [a.step((0.0, 0.0, 0.0), 1) for _ in range(5)]
    rb = [b.step((0.0, 0.0, 0.0), 1) for _ in range(5)]
    assert [(r.hazard, r.hazard_why, r.report_version) for r in ra] == [(r.hazard, r.hazard_why, r.report_version) for r in rb]


def test_r45_thin_mat_is_still_crawled_in_the_detector():
    # the synthetic world accepts a plateau up to about 21 mm directly, so the S2 stop is covered by the _trav unit tests above and by the real drives / pushes
    # here: the default thin ring mat is crossed by r45 exactly as by r44, with a rule-T conversion.
    from test_round44 import _creep_on, _obs
    from test_matahead42 import _whys
    for spec in ('r44', 'r45'):
        w = _creep_on(spec)
        assert _obs(w) == 0 and ('RAISED', 'trav') in _whys(w.out), spec
