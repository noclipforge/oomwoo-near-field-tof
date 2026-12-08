# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 47: r46 + P2 'sn_loc' local-contrast narrow bump (a group of 1-3 lanes >= sn_loc above the ring's own median,
flanks >= sn_drop lower; sn_loc_abs: the group's lowest lane must also be >= sn_hi above the level S1 uses).  Profiles r47g (12, abs on), r47h (14, abs on), r47g0 (12, abs off).
r46 and every older profile stay bit-identical."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det   # noqa: E402
from test_round44 import _H8   # noqa: E402
from test_round45 import _mat, _run   # noqa: E402

OLD = ('on', 'r35', 'r36', 'r37', 'r38', 'r40', 'r41', 'r42', 'r43', 'r43b', 'r43c', 'r43d', 'r44', 'r45', 'r46', 'r46h', 'r46k', 'r46l')
NAN = float('nan')


def test_profiles_and_validation_r47():
    assert zs.R47_CANDS == {'g': (12.0, 1.0), 'h': (14.0, 1.0), 'g0': (12.0, 0.0)}
    for name, (loc, ab) in zs.R47_CANDS.items():
        assert zs.PROFILES['r47' + name] == dict(zs.PROFILES['r46'], sn_loc=loc, sn_loc_abs=ab)
        k = zs.parse_spec('r47' + name)
        assert k['sn_loc'] == loc and k['sn_loc_abs'] == ab and k['surf_narrow'] == 1.0 and (k['sn_hi'], k['sn_drop'], k['sn_n']) == (8.0, 4.0, 2.0)
    for spec in OLD + ('1',):
        k = zs.parse_spec(spec)
        assert k['sn_loc'] == 0.0 and k['sn_loc_abs'] == 0.0, spec
    assert zs.DEFAULTS['sn_loc'] == 0.0 and zs.DEFAULTS['sn_loc_abs'] == 0.0
    assert zs.PROFILES['r46'] == zs.PROFILES['r46h'] == dict(zs.PROFILES['r45'], surf_narrow=1.0, sn_hi=8.0, sn_drop=4.0, sn_n=2.0)   # r46 unchanged
    for bad in ('r46,sn_loc=-1', 'r46,sn_loc_abs=2', 'r46,sn_loc_abs=1', 'r45,sn_loc=12', 'r44,sn_loc=12', 'r47g,sn_loc=0', 'r47g,sn_loc_abs=0.5'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    for ok in ('r46,sn_loc=12', 'r46,sn_loc=12,sn_loc_abs=1', 'r47g,sn_loc_abs=0', 'r47g,sn_loc=20', 'r47h,sn_loc=0,sn_loc_abs=0'):
        zs.parse_spec(ok)
    r = World(_det('r47g'), []).step((0.0, 0.0, 0.0), 3)
    assert r.report_version == 'zone_space.r45/1' and r.surf_narrow is False


def _lanes(rise, base=10.0, lanes=(3, 4), ring=1):
    h = _H8(near=[base] * 8, mid=[base] * 8)
    for l in lanes:
        h[l, ring] = base + rise
    return h


def test_group_fires_where_s1_cannot():
    # a 2-lane block 13 mm over the ring on an accepted mat: S1 (one lane with both neighbours lower) never fires, P2 does after sn_n frames
    for spec, want in (('r46', False), ('r47g0', True), ('r47g', True), ('r47h', False)):
        assert any(_run(_mat(spec), _lanes(13.0), 4)) is want, spec
    assert any(_run(_mat('r47h'), _lanes(14.5), 4))                    # r47h needs 14 mm
    assert _run(_mat('r47g'), _lanes(13.0), 3) == [False, True, True]  # sn_n = 2
    assert not any(_run(_mat('r47g'), _lanes(11.5), 4))                # below sn_loc
    assert not any(_run(_mat('r47g'), _lanes(13.0, lanes=(3, 4, 5, 6)), 4))     # 4 lanes wide: a step, not a bump
    assert any(_run(_mat('r47g'), _lanes(13.0, lanes=(3, 4, 5)), 4))            # 3 lanes: still a bump
    assert any(_run(_mat('r47g'), _lanes(13.0, lanes=(0, 1)), 4))               # a group at the ring edge has one flank
    assert any(_run(_mat('r47g'), _lanes(13.0, ring=0), 4))                     # near ring too


def test_group_needs_valid_flanks_and_lanes():
    h = _lanes(13.0)
    h[2, 1] = NAN                                                      # a dropout flank counts as not lower
    assert not any(_run(_mat('r47g0'), h, 4))
    h = _lanes(13.0)
    h[2, 1] = 10.0 + 13.0 - 3.0                                        # flank only 3 mm lower (< sn_drop 4)
    assert not any(_run(_mat('r47g0'), h, 4))
    h = _lanes(13.0)
    h[[0, 1, 6], 1] = NAN                                              # only 5 valid lanes in the ring
    assert not any(_run(_mat('r47g0'), h, 4))
    h = _lanes(13.0)
    h[[0, 1], 1] = NAN                                                 # 6 valid lanes: allowed
    assert any(_run(_mat('r47g0'), h, 4))


def test_unchanged_when_off():
    for h in (_lanes(13.0), _lanes(9.0, lanes=(3,)), _H8(near=[10.0] * 8, mid=[10.0] * 8)):
        assert _run(_mat('r46'), h, 4) == _run(_mat('r46,sn_loc=0'), h, 4) == _run(_mat('r46,sn_loc=0,sn_loc_abs=0'), h, 4)
    for spec in ('r46', 'r47g', 'r47h', 'r47g0'):                      # a single narrow lane that S1 already sees is seen by every candidate
        assert any(_run(_mat(spec), _lanes(10.0, lanes=(3,)), 4)), spec


def _hit(spec, z, t_pre=False, stick=False, on_mat=False, rmask_lanes=None, ring=1):
    """_sn_hit directly: heights z (above the accepted level) in one ring, the other rings flat at 0; no mat unless on_mat"""
    d = _det(spec)
    d.ms_level = np.zeros((8, 3))
    d.m_tr_stick = stick
    Hn = np.zeros((8, 3))
    Hn[:, 2] = NAN
    Hn[:, ring] = z
    H8c = np.zeros((8, 8))
    H8c[:, :3] = Hn
    rmask = np.zeros((2, 8), bool)
    rmask[ring, list(rmask_lanes) if rmask_lanes is not None else list(range(8))] = True
    return d._sn_hit(Hn, H8c, dict(on_mat=on_mat), (True, True), rmask, t_pre)


def test_gate_is_s1_gate_or_sticky_not_region_tag():
    z = [0, 0, 0, 0, 0, 0, 13.0, 13.0]
    assert not _hit('r47g0', z)                                        # no T, no sticky, no mat: nothing (the region tag is not a gate)
    assert _hit('r47g0', z, t_pre=True)
    assert _hit('r47g0', z, stick=True)                                # a sticky T conversion alone opens the gate
    assert _hit('r47g0', z, on_mat=True)
    assert not _hit('r46', z, t_pre=True, stick=True)                  # off: nothing


def test_abs_guard_mat_corner():
    # 3 lanes on a mat corner / oblique exit: the group sits 12.5 over the ring median, but those lanes ARE the raised level S1 uses (median of the raised lanes 12.5)
    z = [0, 0, 0, 0, 0, 12.5, 12.5, 12.5]
    assert _hit('r47g0', z, t_pre=True, rmask_lanes=(5, 6, 7))          # abs off: a false stop
    assert not _hit('r47g', z, t_pre=True, rmask_lanes=(5, 6, 7))      # abs on: guarded (needs >= 12.5 + 8 above the accepted level)
    assert _hit('r47g', z, t_pre=True, rmask_lanes=range(8))           # raised lanes = the whole ring (median 0): a real bump, kept
    zl = [-14.0] * 6 + [-1.5, -1.0]                                    # rug-lip miss: every height dropped ~14 mm, the block reads 12-13 over the ring
    assert _hit('r47g', zl, t_pre=True, rmask_lanes=range(8))
    assert _hit('r47g', z, stick=True)                                 # sticky only: no T level, the level is 0
    assert _hit('r47g0', [-10.0] * 6 + [2.0, 2.0], on_mat=True)
    assert _hit('r47g', z, on_mat=True) and not _hit('r47g', [-10.0] * 6 + [2.0, 2.0], on_mat=True)   # on a mat the level is 0: 12 over the ring but only 2 over the level


def test_r47_decision_rule_winner():
    # both r47h and r47g pass the v2 rule; the less sensitive (h) is taken, so 'r47' = r47h = r46 + sn_loc 14 + sn_loc_abs 1
    assert zs.PROFILES['r47'] == zs.PROFILES['r47h'] == dict(zs.PROFILES['r46'], sn_loc=14.0, sn_loc_abs=1.0)
    k = zs.parse_spec('r47')
    assert k['sn_loc'] == 14.0 and k['sn_loc_abs'] == 1.0 and k['surf_narrow'] == 1.0 and k['trav_thick'] == 20.0 and k['trav'] == 1.0
    for spec in OLD:
        assert zs.parse_spec(spec)['sn_loc'] == 0.0
    assert any(_run(_mat('r47'), _lanes(14.5), 4)) and not any(_run(_mat('r47'), _lanes(13.0), 4))


def test_rc1_is_r47g0():
    # release candidate 1 = r47g0 (r46 + sn_loc 12, no abs guard); 'r47' stays the recorded rule winner r47h
    assert zs.PROFILES['rc1'] == zs.PROFILES['r47g0'] == dict(zs.PROFILES['r46'], sn_loc=12.0, sn_loc_abs=0.0)
    k = zs.parse_spec('rc1')
    assert k['sn_loc'] == 12.0 and k['sn_loc_abs'] == 0.0 and k['surf_narrow'] == 1.0 and k['trav_thick'] == 20.0
    assert zs.PROFILES['r47'] == zs.PROFILES['r47h']
