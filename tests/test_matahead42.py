# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 42: 'mat ahead' candidate (R1), deferral of the margin stop (R2), robot-level combine42 (R3),
speed / climb guards (R4); profile 'r42' = r41 + matahead.  Synthetic world-fixed scene like test_memory40.py / test_startgate41.py; the
'ring mat' below reads 15.5 mm on the near ring and 10 mm on the mid and far rings: flat and raised everywhere, but near and mid levels
differ by 5.5 mm (> ms_agree 5, < ms_beyond 6), so the r37 plateau is never accepted and the r40 margin rule fires -- the situation r42 defers."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det, _table, R, H   # noqa: E402

MAT_X0 = 0.30
NB = ',ms_resolve_s=0'        # r37's 1.5 s 'raised without a plateau' backstop OFF: the synthetic mat is never accepted and would hit it first


class RingWorld(World):
    """a mat whose edge is at x0; every ring reads its own height beyond the edge (levels = (near, mid, far) mm); lane_h optionally
    overrides the mid-ring heights per lane; far_extra adds mm to the far ring.  step() forwards extra process() kwargs."""
    def __init__(self, det, x0=MAT_X0, levels=(15.5, 10.0, 10.0), mid_lanes=None, far_extra=0.0, objs=(), lanes_on=range(8)):
        super().__init__(det, list(objs))
        self.x0, self.levels, self.mid_lanes, self.far_extra, self.lanes_on = x0, levels, mid_lanes, far_extra, set(lanes_on)

    def heights(self, pose):
        h = super().heights(pose)                                 # (8, 3): the box objects
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        X = x + c * self.cen[:, 0] - s * self.cen[:, 1]
        for ring in range(3):
            for lane in range(8):
                if lane in self.lanes_on and X[lane * 8 + ring] >= self.x0:
                    v = self.levels[ring] + (self.far_extra if ring == 2 else 0.0)
                    if ring == 1 and self.mid_lanes is not None:
                        v = self.mid_lanes[lane]
                    h[lane, ring] = max(h[lane, ring], v)
        return h

    def step(self, pose, n=1, drop=None, geom=None, **kw):
        for _ in range(n):
            self.t += 0.1
            h = self.heights(pose if pose is not None else (geom or (0.0, 0.0, 0.0)))
            t = _table()
            d = np.where(np.isfinite(t), t, 2000.0).copy()
            for z in range(64):
                if z % 8 < 3:
                    d[z] = t[z] * (1.0 - h[z // 8, z % 8] / H) if np.isfinite(h[z // 8, z % 8]) else np.nan
            D = np.stack([d, np.full(64, np.nan)], 1)
            S = np.stack([np.where(np.isfinite(d), 5.0, 255.0), np.full(64, np.nan)], 1)
            self.out.append(self.det.process(self.t, D, S, np.ones(64), pose=pose, **kw))
        return self.out[-1]


def _drive(w, x0, x1, v=0.05, **kw):
    x = x0
    while x <= x1 + 1e-9:
        w.step((x, 0.0, 0.0), **kw)
        x += v * 0.1
    return x


def _whys(out):
    seq = []
    for o in out:
        k = (o.hazard, o.hazard_why)
        if not seq or seq[-1] != k:
            seq.append(k)
    return seq


def _creep(spec, **wkw):
    d = _det(spec + NB)
    w = RingWorld(d, **wkw)
    # stand still for 0.6 s at the start (speed history), then creep at 0.05 m/s up to and onto the mat edge (it is 300 mm ahead)
    w.step((0.0, 0.0, 0.0), 6)
    _drive(w, 0.0, 0.45, 0.05)
    return w


# ------------------------------------------------------------------------------------------------------------------ profile / options
def test_profile_and_options_r42():
    assert zs.PROFILES['r42'] == dict(zs.PROFILES['r41'], matahead=1.0)
    for spec in ('on', 'r35', 'r36', 'r37', 'r38', 'r40', 'r41'):
        assert zs.parse_spec(spec)['matahead'] == 0.0
    assert zs.parse_spec('r42')['matahead'] == 1.0 and zs.parse_spec('r42')['ma_lanes'] == 7.0 and zs.parse_spec('r42')['ma_persist'] == 3.0
    for bad in ('r38,matahead=1', 'r37,matahead=1', 'r42,matahead=2', 'r42,ma_lanes=0', 'r42,ma_lanes=9', 'r42,ma_lanes=6.5', 'r42,ma_persist=0',
                'r42,ma_spread=-1', 'r42,ma_hi=1', 'r42,ma_raise=0', 'r42,ma_speed_s=0', 'r42,ma_far=2', 'r42,ma_defer_s=-1'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    w = World(_det('r41'), [])
    r = w.step((0.0, 0.0, 0.0), 3)
    assert r.mat_ahead is None and r.mat_deferred is None and r.report_version == zs.REPORT_VERSION_41      # older profile: nothing new
    w = World(_det('r42'), [])
    r = w.step((0.0, 0.0, 0.0), 3)
    assert r.mat_ahead is False and r.mat_deferred is False and r.mat_defer_s is None and r.report_version == zs.REPORT_VERSION_42


# ------------------------------------------------------------------------------------------------------------------ R1 candidate
def _cand_run(**wkw):
    w = RingWorld(_det('r42' if 'spec' not in wkw else wkw.pop('spec')), **wkw)
    w.step((0.0, 0.0, 0.0), 6)
    r = w.step((0.02, 0.0, 0.0), 4)                  # near the edge: mid + far zones on the mat
    return r


def test_candidate_on_a_flat_ring_mat_and_the_rejections():
    r = _cand_run()
    assert r.mat_ahead is True and abs(r.mat_ahead_mm - 10.0) < 0.6 and r.mat_ahead_n >= 3
    assert _cand_run(levels=(25.5, 20.0, 20.0)).mat_ahead is False                 # level 20 mm: above 18 (thick mat / item)
    assert _cand_run(levels=(10.0, 4.5, 4.5)).mat_ahead is False                   # level 4.5 mm: below 5
    ml = [10.0, 24.0] * 4                                                          # mid spread 14 mm > 7
    assert _cand_run(mid_lanes=ml).mat_ahead is False
    assert _cand_run(far_extra=11.0).mat_ahead is False                            # far max level + 11 > +10: a taller bump beyond
    assert _cand_run(far_extra=-8.0).mat_ahead is False                            # far median 8 mm below the mid level (< -3): the raise ends
    on7 = [0, 1, 2, 4, 5, 6, 7]                                                    # the mat covers 7 of 8 lanes: allowed
    assert _cand_run(lanes_on=on7).mat_ahead is True
    on6 = [0, 1, 2, 4, 5, 7]                                                       # 6 of 8: not enough ...
    assert _cand_run(lanes_on=on6).mat_ahead is False
    assert _cand_run(spec='r42,ma_lanes=6', lanes_on=on6).mat_ahead is True        # ... unless the lane threshold is relaxed
    assert _cand_run(spec='r42,ma_far=0', far_extra=11.0).mat_ahead is True        # mid-ring variant ignores the far ring


def test_candidate_needs_no_object_verdict():
    """a 'beyond' signature (a tall item whose far side reads floor) is never a candidate."""
    w = RingWorld(_det('r42'), x0=9.0)               # no mat; a crosswise sock-like raise on the near/mid rings only
    w.objs = [(0.30, 0.40, -0.10, 0.10, 20.0)]
    r = w.step((0.0, 0.0, 0.0), 12)
    assert r.mat_ahead is False and r.hazard in ('RAISED', 'OBSTACLE')


# ------------------------------------------------------------------------------------------------------------------ R2 deferral
def test_margin_stop_becomes_mat_ahead_and_never_clear_then_ends_at_the_front():
    w41 = _creep('r41')
    w42 = _creep('r42')
    s41, s42 = _whys(w41.out), _whys(w42.out)
    assert ('OBSTACLE', 'unresolved_at_margin') in s41                      # the r41 outcome: the margin stop
    assert ('RAISED', 'mat_ahead') in s42
    i = s42.index(('RAISED', 'mat_ahead'))
    assert s42[i + 1] == ('OBSTACLE', 'mat_unconfirmed')                    # the region reaches the robot front: (b)
    assert all(o.hazard != 'CLEAR' for o in w42.out[w42.out.index(next(o for o in w42.out if o.hazard_why == 'mat_ahead')):])
    first = next(o for o in w42.out if o.hazard_why == 'mat_ahead')
    assert first.mat_deferred is True and first.hazard == 'RAISED' and first.level == 'RAISED' and first.mat_defer_s == 0.0
    assert len(first.regions) >= 1 and first.raised_dist_mm is not None and first.raised_dist_mm <= 40.0   # the region was not deleted
    # the same frames in r41 and r42 are otherwise identical (the deferral only changes the label)
    assert [o.regions for o in w41.out] == [o.regions for o in w42.out]
    assert [o.raised_dist_mm for o in w41.out] == [o.raised_dist_mm for o in w42.out]


def test_deferral_lasts_at_most_two_seconds_then_stays_obstacle():
    d = _det('r42' + NB)
    w = RingWorld(d)
    w.step((0.0, 0.0, 0.0), 6)
    x = _drive(w, 0.0, 0.06, 0.05)                    # creep to just inside the 40 mm margin, then stand still
    for _ in range(80):
        w.step((x, 0.0, 0.0))
        if w.out[-1].hazard_why in ('mat_ahead', 'unresolved_at_margin'):
            break
    assert w.out[-1].hazard_why == 'mat_ahead'
    t0 = w.t
    w.step((x, 0.0, 0.0), 40)                         # 4 s standing at the margin
    seq = [(o.hazard, o.hazard_why) for o in w.out if o.hazard_why in ('mat_ahead', 'mat_unconfirmed')]
    n_def = sum(1 for k in seq if k[1] == 'mat_ahead')
    assert 18 <= n_def <= 22                          # about 2.0 s at 10 fps
    assert seq[-1] == ('OBSTACLE', 'mat_unconfirmed') and all(o.hazard == 'OBSTACLE' for o in w.out[-10:])   # (c), sticky
    assert w.t - t0 > 3.9


def test_object_rules_win_over_the_deferral():
    """a 'beyond' item in front of the mat (a sock on the carpet): that rule's OBSTACLE, never mat_ahead."""
    sock = (0.30, 0.34, -0.10, 0.10, 20.0)            # 20 mm crosswise sock; the mat edge is behind it
    d = _det('r42' + NB)
    w = RingWorld(d, x0=0.34, objs=[sock])
    w.step((0.0, 0.0, 0.0), 6)
    _drive(w, 0.0, 0.40, 0.05)
    assert all(o.hazard_why != 'mat_ahead' for o in w.out)
    assert any(o.hazard == 'OBSTACLE' for o in w.out)


# ------------------------------------------------------------------------------------------------------------------ R4 guards
def test_speed_guard():
    fast = _det('r42' + NB)
    w = RingWorld(fast)
    w.step((0.0, 0.0, 0.0), 3)
    _drive(w, 0.0, 0.45, 0.15)                       # 0.15 m/s: above 0.06
    assert all(o.hazard_why != 'mat_ahead' for o in w.out) and any(o.hazard_why == 'unresolved_at_margin' for o in w.out)
    d = _det('r42,ma_speed=1' + NB)                         # guard lifted: the same drive defers
    w = RingWorld(d)
    w.step((0.0, 0.0, 0.0), 3)
    _drive(w, 0.0, 0.45, 0.15)
    assert any(o.hazard_why == 'mat_ahead' for o in w.out)
    w = RingWorld(_det('r42' + NB))                           # no pose at all: no deferral (and never CLEAR)
    w.step(None, 20, geom=(0.0, 0.0, 0.0))
    assert all(o.hazard_why != 'mat_ahead' for o in w.out)


def test_climb_guard_pitch_and_wheels():
    for kw_in in (dict(pitch_deg=-3.0), dict(pitch_deg=-1.0, wheels_mm=None)):
        w = RingWorld(_det('r42' + NB))
        w.step((0.0, 0.0, 0.0), 6, **kw_in)
        _drive(w, 0.0, 0.45, 0.05, **kw_in)
        has = any(o.hazard_why == 'mat_ahead' for o in w.out)
        assert has == (kw_in['pitch_deg'] >= -2.0)                      # pitch < -2: no new deferral; -1: allowed
    # wheels disagree by > 10 mm over 0.5 s: no deferral
    w = RingWorld(_det('r42' + NB))
    x = 0.0
    for _ in range(6):
        w.step((0.0, 0.0, 0.0), 1, wheels_mm=(0.0, 0.0))
    for i in range(1, 90):
        x = 0.005 * i
        w.step((x, 0.0, 0.0), 1, wheels_mm=(1000 * x + 3.0 * i, 1000 * x - 3.0 * i))      # 12 mm split per 0.2 s: slipping
    assert all(o.hazard_why != 'mat_ahead' for o in w.out)
    w = RingWorld(_det('r42' + NB))
    for i in range(1, 90):
        x = 0.005 * i
        w.step((x, 0.0, 0.0), 1, wheels_mm=(1000 * x, 1000 * x))                           # wheels agree
    assert any(o.hazard_why == 'mat_ahead' for o in w.out)


LOW = (0.30, 0.33, 0.002, 0.016, 9.0)


def test_climb_freezes_new_storage_and_passed_clearing():
    # new storage: a LOW item seen for 3+ frames while pitch < -2 is not stored (still live RAISED); with no pitch input it is stored
    for pitch, stored in ((-3.0, 0), (None, 1), (-1.0, 1)):
        w = World(_det('r42'), [LOW])
        w.t = 0.0
        out = None
        for _ in range(6):
            w.t += 0.1
            h = w.heights((0.0, 0.0, 0.0)); t = _table()
            d = np.where(np.isfinite(t), t, 2000.0).copy()
            for z in range(64):
                if z % 8 < 3:
                    d[z] = t[z] * (1.0 - h[z // 8, z % 8] / H)
            D = np.stack([d, np.full(64, np.nan)], 1); S = np.stack([np.where(np.isfinite(d), 5.0, 255.0), np.full(64, np.nan)], 1)
            out = w.det.process(w.t, D, S, np.ones(64), pose=(0.0, 0.0, 0.0), pitch_deg=pitch)
        assert len(out.regions) == stored and out.hazard != 'CLEAR'
    # 'passed' clearing: drive over / past a stored item: r42 without the input clears it as r41 does; pitch < -2 holds it
    res = {}
    for pitch in (None, -3.0):
        w = World(_det('r42'), [LOW])
        w.step((0.0, 0.0, 0.0), 6)
        n = 0
        x = 0.0
        while x < 0.80:
            x += 0.01
            t = w.t + 0.1
            w.t = t
            h = w.heights((x, 0.0, 0.0)); tb = _table()
            d = np.where(np.isfinite(tb), tb, 2000.0).copy()
            for z in range(64):
                if z % 8 < 3:
                    d[z] = tb[z] * (1.0 - h[z // 8, z % 8] / H)
            D = np.stack([d, np.full(64, np.nan)], 1); S = np.stack([np.where(np.isfinite(d), 5.0, 255.0), np.full(64, np.nan)], 1)
            r = w.det.process(t, D, S, np.ones(64), pose=(x, 0.0, 0.0), pitch_deg=pitch)
            n += sum(1 for e in r.region_events if e['event'] == 'passed')
        res[pitch] = (n, len(r.regions))
    assert res[None][0] >= 1 and res[None][1] == 0
    assert res[-3.0][0] == 0 and res[-3.0][1] == 1


# ------------------------------------------------------------------------------------------------------------------ R3 robot level
def _res(hazard, why=None, level=None, t=1.0, health='ok', rd=None):
    return zs.Result(hazard=hazard, hazard_why=why, level=level or ('OBSTACLE' if hazard == 'OBSTACLE' else 'RAISED' if hazard == 'RAISED' else 'CLEAR'),
                     health=health, report_t=t, floor_class='floor', raised_dist_mm=rd, obstacle_dist_mm=rd if hazard == 'OBSTACLE' else None)


def test_combine42_rules():
    D = lambda: _res('RAISED', 'mat_ahead', rd=30.0)
    c = zs.combine42([D(), D()], now=1.0)
    assert c['hazard'] == 'RAISED' and c['hazard_why'] == 'mat_ahead' and c['mat_ahead'] is True and c['level'] == 'RAISED'
    c = zs.combine42([D(), _res('CLEAR')], now=1.0)                               # the other sensor clear: still the deferral
    assert c['hazard'] == 'RAISED' and c['mat_ahead'] is True
    c = zs.combine42([D(), _res('RAISED', 'near_mid', rd=90.0)], now=1.0)         # the other raised without a margin: allowed
    assert c['hazard'] == 'RAISED' and c['hazard_why'] == 'mat_ahead'
    for why in ('unresolved_at_margin', 'mat_unconfirmed', 'beyond', 'latched', 'single'):   # any other OBSTACLE wins
        c = zs.combine42([D(), _res('OBSTACLE', why, rd=20.0)], now=1.0)
        assert c['hazard'] == 'OBSTACLE' and c['level'] == 'OBSTACLE' and c['hazard_why'] == why and c['mat_ahead'] is False
    c = zs.combine42([D(), None], now=1.0)                                        # a missing sensor next to a deferral: stop
    assert c['hazard'] == 'OBSTACLE' and c['hazard_why'] == 'mat_unconfirmed' and c['level'] == 'OBSTACLE'
    c = zs.combine42([D(), _res('RAISED', 'mat_ahead', t=0.0)], now=1.0)          # a stale one (> 0.5 s) too
    assert c['hazard'] == 'OBSTACLE' and c['hazard_why'] == 'mat_unconfirmed'
    c = zs.combine42([_res('CLEAR'), _res('CLEAR')], now=1.0)
    assert c['hazard'] == 'CLEAR' and c['hazard_why'] is None and c['mat_ahead'] is False
    # never CLEAR with a deferral inside: the deferral is RAISED at both levels
    base = zs.combine([D(), D()], now=1.0)
    assert base['hazard'] == 'RAISED'


# ------------------------------------------------------------------------------------------------------------------ identity
def test_older_profiles_are_untouched_by_the_round_42_keys():
    for spec in ('on', 'r35', 'r35fast', 'r36', 'r37', 'r38', 'r40', 'r41'):
        assert zs.parse_spec(spec)['matahead'] == 0.0
    assert zs.PROFILES['r41'] == dict(zs.PROFILES['r40'], startgate=1.0, sg_flush=1.0, relevel=1.0, mem_mat_one=1.0, distflag=1.0)
    # r42 with the optional inputs absent and the speed guard impossible to meet changes no hazard against r41 on a synthetic clear world
    a = World(_det('r41'), [LOW]); b = World(_det('r42'), [LOW])
    ra = a.step((0.0, 0.0, 0.0), 8); rb = b.step((0.0, 0.0, 0.0), 8)
    assert (ra.hazard, ra.hazard_why, ra.raised_dist_mm) == (rb.hazard, rb.hazard_why, rb.raised_dist_mm)


def test_plain_r42_defers_through_the_r37_timeout_and_the_veto_is_an_option():
    """default r42 (ma_msveto=0): a creep that reaches the 40 mm margin later than r37's 1.5 s 'raised without a plateau' backstop still
    defers; with ma_msveto=1 the backstop's floor_state 'obstacle' vetoes the candidate and the margin stop stays an OBSTACLE."""
    res = {}
    for spec in ('r42', 'r42,ma_msveto=1'):
        w = RingWorld(_det(spec))                       # NO ms_resolve_s=0 here: the plain profile
        w.step((0.0, 0.0, 0.0), 6)
        _drive(w, 0.0, 0.45, 0.05)
        res[spec] = _whys(w.out)
    assert ('RAISED', 'mat_ahead') in res['r42'] and ('OBSTACLE', 'unresolved_at_margin') not in res['r42']
    assert ('RAISED', 'mat_ahead') not in res['r42,ma_msveto=1'] and ('OBSTACLE', 'unresolved_at_margin') in res['r42,ma_msveto=1']
