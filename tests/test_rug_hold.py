"""Rug HOLD: the rug region follows the robot while it is on the rug and ends at a rug-end line drawn where
the steep rows see the lower floor ahead.  Hand-built state, no sim."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.rug_pass import RugPassDetector, parse_spec  # noqa: E402

SPEC = 'bump_h=0.006,bump_n=2,bump_bearing=12,exit_mode=1,exit_level_deg=0.6,hold=1'


def mk():
    d = RugPassDetector(rug=SPEC)
    d.plane = np.array([0.0, 0.0, 0.0])
    d.rug_info = {}
    # one region from odom origin, heading +x, lateral -0.3..0.3, near end 0.2 m, seen at t=0, mark level 9 mm
    d._rregions = [[0.0, 0.0, 1.0, 0.0, -0.3, 0.3, 0.2, 0.0, 0.009, 0.2 + 1.5]]
    return d


def pts(rows):
    P = np.array([[x, 0.0, h] for x, h in rows])
    return P, np.full(len(P), -20.0), np.hypot(P[:, 0], P[:, 1])


def test_parse():
    rs = parse_spec(SPEC)
    assert rs.hold and rs.hold_drop_n == 3 and not parse_spec('bump_h=0.006').hold


def test_far_end_default_without_hold():
    d = RugPassDetector(rug='bump_h=0.006')
    rs = parse_spec('bump_h=0.006')
    assert d._gfar([0, 0, 1, 0, -1, 1, 0.2, 0, 0.009], rs) == 0.2 + rs.region_depth


def test_cut_drawn_at_nth_lower_floor_return():
    d, rs = mk(), parse_spec(SPEC)
    p = pts([(0.3, 0.0), (0.5, 0.0), (0.62, -0.009), (0.65, -0.009), (0.70, -0.009), (0.8, -0.009)])
    d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, p, {'ok': True}, 5.0)
    assert d._rp_cuts == []                                                      # one frame is not enough
    d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, p, {'ok': True}, 5.1)
    assert len(d._rp_cuts) == 1 and abs(d._rp_cuts[0][0] - 1.70) < 1e-9       # 3rd nearest low return at x=0.70 ahead of the robot at 1.0
    assert d._past_cut(1.75, 0.0) and not d._past_cut(1.65, 0.0)


def test_no_cut_from_two_stray_low_returns_or_texture_lumps():
    d, rs = mk(), parse_spec(SPEC)
    p = pts([(0.4, 0.012), (0.5, -0.009), (0.9, -0.009), (0.6, 0.015)])         # lumps up, only 2 low
    d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, p, {'ok': True}, 5.0)
    assert d._rp_cuts == []


def test_no_cut_when_not_on_rug_or_bad_fit_or_already_past():
    rs = parse_spec(SPEC)
    p = pts([(0.6, -0.01)] * 4)
    for on, ok in ((False, True), (True, False)):
        d = mk()
        d._rp_hold_cut(rs, (1.0, 0.0, 0.0), on, p, {'ok': ok}, 5.0)
        assert d._rp_cuts == []
    d = mk()
    d._rp_cuts = [[0.5, 0.0, 1.0, 0.0, 4.0]]
    d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, p, {'ok': True}, 5.0)
    assert len(d._rp_cuts) == 1                                                  # robot already past a rug end: no new line


def test_cut_expires():
    d, rs = mk(), parse_spec(SPEC)
    d._rp_cuts = [[0.5, 0.0, 1.0, 0.0, 0.0]]
    d._rp_hold_cut(rs, (0.0, 0.0, 0.0), False, None, {'ok': True}, rs.hold_cut_ttl + 0.1)
    assert d._rp_cuts == []


def test_one_line_ahead_moves_nearer_only():
    d, rs = mk(), parse_spec(SPEC)
    far = pts([(0.8, -0.009)] * 3); near = pts([(0.5, -0.009)] * 3)
    for tt in (5.0, 5.1):
        d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, far, {'ok': True}, tt)
    for tt in (5.2, 5.3, 5.4, 5.5):
        d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, far, {'ok': True}, tt)
    assert len(d._rp_cuts) == 1 and abs(d._rp_cuts[0][0] - 1.8) < 1e-9          # no growth
    for tt in (5.6, 5.7):
        d._rp_hold_cut(rs, (1.0, 0.0, 0.0), True, near, {'ok': True}, tt)
    assert len(d._rp_cuts) == 1 and abs(d._rp_cuts[0][0] - 1.5) < 1e-9          # moved nearer


# ---- end-to-end through _finish: items at a rug's far end must never be lost by hold ----
from oomwoo_near_field.core import NearFieldDetector, Result  # noqa: E402
from oomwoo_near_field.rug_pass import RugPassMixin  # noqa: E402

N2 = 'bump_h=0.006,bump_n=2,bump_bearing=12,exit_mode=1,exit_level_deg=0.6'
RUG_END = 0.40          # robot-frame x of the rug's far end; rug 9 mm, plane on the rug top


class _Fake(NearFieldDetector):
    def _finish(self, obs_live, floor_pts, pose, t, fit_info):
        return Result({}, np.zeros((1, 4)), np.zeros((0, 3)), self._cells, None)


class _D(RugPassMixin, _Fake):
    def __init__(self, spec):
        _Fake.__init__(self)
        self._rp_init(spec)


def _scene(x0, x1, h, lateral=True):
    P = []
    for x in np.arange(0.12, 1.0, 0.03):
        for yy in ((-0.15, 0.0, 0.15) if lateral else (0.0,)):
            P.append([x, yy, h if (yy == 0.0 and x0 <= x <= x1) else (0.0 if x < RUG_END else -0.009)])
    P = np.array(P)
    cells = np.array([[x, 0.0, h, h, 5] for x in np.arange(x0, x1 + 1e-9, 0.01)])
    return (P, np.full(len(P), -20.0), np.hypot(P[:, 0], P[:, 1])), cells


def _kept(spec, item):
    d = _D(spec)
    d.plane = np.array([0.0, 0.0, 0.0])
    d._rregions = [[0.0, 0.0, 1.0, 0.0, -0.3, 0.3, 0.2, 0.0, 0.009]]
    d._rp_last_region_t = 0.0
    for k in range(3):
        p, cells = _scene(*item)
        d._cells, d._rp_pts = cells, p
        res = d._finish(np.zeros((1, 4)), None, (1.0, 0.0, 0.0), 1.0 + 0.1 * k, {'ok': True})
    return len(res.cells)


def test_items_at_far_end_kept_at_least_as_well_as_n2():
    for item in ((0.35, 0.38, 0.012), (0.33, 0.37, 0.007), (0.42, 0.48, 0.012), (0.42, 0.48, 0.012, False), (0.35, 0.38, 0.012, False)):
        assert _kept(N2 + ',hold=1', item) >= _kept(N2, item), item
