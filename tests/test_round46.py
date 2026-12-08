# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 46: r45 + the S1 surf_narrow rule at three settings: r46h (8, 4, 2), r46k (6, 4, 3), r46l (6, 4, 2).
'r46' is the candidate chosen by the spec's decision rule.  r45 and older profiles stay bit-identical."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det   # noqa: E402
from test_round44 import _H8, _call   # noqa: E402
from test_round45 import _mat, _sock, _run   # noqa: E402

CANDS = {'r46h': (8.0, 4.0, 2.0), 'r46k': (6.0, 4.0, 3.0), 'r46l': (6.0, 4.0, 2.0)}


def test_profiles_r46():
    assert zs.R46_CANDS == {'h': (8.0, 4.0, 2.0), 'k': (6.0, 4.0, 3.0), 'l': (6.0, 4.0, 2.0)}
    for name, (hi, dr, n) in CANDS.items():
        assert zs.PROFILES[name] == dict(zs.PROFILES['r45'], surf_narrow=1.0, sn_hi=hi, sn_drop=dr, sn_n=n)
        k = zs.parse_spec(name)
        assert k['surf_narrow'] == 1.0 and k['trav_thick'] == 20.0 and (k['sn_hi'], k['sn_drop'], k['sn_n']) == (hi, dr, n)
        # the same settings as the round-45 S1 variants h / k / l (r44 + S1), with S2 on top
        old = zs.PROFILES['r45' + name[-1]]
        assert (old['sn_hi'], old['sn_drop'], old['sn_n']) == (hi, dr, n)
    assert zs.PROFILES['r45'] == dict(zs.PROFILES['r44'], trav_thick=20.0)          # r45 is unchanged
    assert zs.parse_spec('r45')['surf_narrow'] == 0.0
    r = World(_det('r46k'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r45/1' and r.surf_narrow is False


def test_r46_candidates_fire_on_a_mat_by_their_own_settings():
    for name, (hi, dr, n) in CANDS.items():
        d = _mat(name)
        h = _H8(near=[10.0] * 8, mid=[10.0] * 8)
        h[3, 1] = 10.0 + hi + 0.5
        h[2, 1] = h[4, 1] = 10.0 + hi + 0.5 - dr - 0.5
        r = _run(d, h, int(n) + 1)
        assert r.index(True) == int(n) - 1, (name, r)
        h[3, 1] = 10.0 + hi - 0.5                               # just below sn_hi: no hit
        assert _run(_mat(name), h, int(n) + 1) == [False] * (int(n) + 1)
    # r45 has no S1: the same bump on the same mat never fires
    assert not any(_run(_mat('r45'), _sock(rise=10.0), 4))


def test_r46_thin_mat_still_crawled():
    # a flat thin mat (no narrow bump) is crossed by every candidate exactly as by r45 (rule T, no OBSTACLE)
    from test_round44 import _creep_on, _obs
    from test_matahead42 import _whys
    for spec in ('r45', 'r46h', 'r46k', 'r46l'):
        w = _creep_on(spec)
        assert _obs(w) == 0 and ('RAISED', 'trav') in _whys(w.out), spec


def test_r46_decision_rule_winner():
    # the least sensitive candidate (h) passes all four criteria, so 'r46' = r46h
    assert zs.PROFILES['r46'] == zs.PROFILES['r46h'] == dict(zs.PROFILES['r45'], surf_narrow=1.0, sn_hi=8.0, sn_drop=4.0, sn_n=2.0)
    k = zs.parse_spec('r46')
    assert k['surf_narrow'] == 1.0 and k['trav_thick'] == 20.0 and k['trav'] == 1.0
    # older profiles: S1 stays off
    for spec in ('on', 'r35', 'r36', 'r37', 'r38', 'r40', 'r41', 'r42', 'r43', 'r43d', 'r44', 'r45'):
        assert zs.parse_spec(spec)['surf_narrow'] == 0.0
    d = _mat('r46')
    h = _H8(near=[10.0] * 8, mid=[10.0] * 8)
    h[3, 1] = 18.5
    h[2, 1] = h[4, 1] = 13.0
    assert _run(d, h, 2) == [False, True]
