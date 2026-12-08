"""Rug EXIT v2 (revised): the safety rules, on hand-built state (no sim)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.rug_pass import RugPassDetector, parse_spec  # noqa: E402

SPEC = 'level_margin=0.002,exit_mode=1,exit_level_deg=0.6'


def det(t=10.0, drop=0.010, on_rug=True):
    d = RugPassDetector(rug=SPEC)
    d.plane = np.array([0.0, 0.0, 0.0])
    d._rp_chist = [(t - 1.2 + 0.1 * i, drop if i < 8 else 0.0) for i in range(13)]      # floor height fell by `drop` 0.4 s ago
    d.plane = np.array([d._rp_chist[-1][1], 0.0, 0.0])
    d._rp_ahist = [(tt, 0.0, 0.0) for tt, _ in d._rp_chist]
    d._rp_on_t = t - 0.5 if on_rug else -1e9
    d._rp_last_region_t = t - 0.5
    d.rug_info = {}
    return d


def pts(rows):
    """rows: (range along x, height) steep returns straight ahead."""
    P = np.array([[r, 0.0, h] for r, h in rows])
    return P, np.full(len(P), -20.0), np.hypot(P[:, 0], P[:, 1])


def call(d, x, hc, p, t=10.0):
    x, hc = np.asarray(x, float), np.asarray(hc, float)
    y = np.zeros_like(x)
    cells = np.column_stack([x, y, hc, hc, np.ones_like(x)])
    return d._rp_exit_v2(d.rs_, cells, x, y, hc, x, y, p, {'ok': True}, t)[0]


def test_defaults():
    rs = parse_spec(SPEC)
    assert rs.exit_v == 2 and rs.exit_level_deg == 0.6
    assert parse_spec(SPEC + ',exit_v=1').exit_v == 1


def test_rug_edge_mark_dropped_cord_past_exit_kept():
    d = det()
    rug = [(0.15, 0.010), (0.20, 0.010), (0.24, 0.011)]
    floor = [(0.28, 0.0), (0.31, 0.0), (0.42, 0.0)]
    out = call(d, [0.22, 0.36], [0.011, 0.008], pts(rug + floor))
    assert out.tolist() == [True, False]                  # rug just ahead dropped; cord 8 cm past the edge kept (floor seen in front)
    assert d.rug_info['exit_kept_front'] == 1 and d.rug_info['exit_direct'] == 1


def test_no_trigger_without_recent_rug_or_with_roll():
    d = det(on_rug=False)
    assert not call(d, [0.22], [0.011], pts([(0.15, 0.010), (0.20, 0.010)])).any()
    d = det()
    d._rp_ahist = [(tt, 0.0, 0.03 * i / 12) for i, (tt, _) in enumerate(d._rp_chist)]     # roll changed ~1.7 deg: turning / diagonal climb
    assert not call(d, [0.22], [0.011], pts([(0.15, 0.010), (0.20, 0.010)])).any()


def test_single_spike_does_not_trigger():
    d = det(drop=0.0)
    d._rp_chist[2] = (d._rp_chist[2][0], 0.012)          # one transient high fit
    assert not call(d, [0.22], [0.011], pts([(0.15, 0.010), (0.20, 0.010)])).any()


def test_latch_own_allowance_and_invalidation():
    d = det()
    rug = pts([(0.15, 0.010), (0.20, 0.010)])
    assert call(d, [0.22], [0.011], rug).all()
    d._rp_chist = [(9.0 + 0.1 * i, 0.0) for i in range(11)]  # trigger over: only the latch can drop now
    assert call(d, [0.22], [0.011], rug).all() and d.rug_info['exit_latched'] == 1
    assert not call(d, [0.24], [0.011], rug).any()        # a neighbouring cell is NOT covered (own cell only)
    assert not call(d, [0.22], [0.020], rug).any()        # higher evidence than the allowance (10 + 4 mm): unlatched ...
    assert not call(d, [0.22], [0.011], rug).any()        # ... for good


def test_single_low_current_fit_does_not_trigger():
    d = det(drop=0.0)
    d._rp_chist[-1] = (d._rp_chist[-1][0], -0.010)        # one low fit right now (the "after" side was not smoothed)
    d.plane = np.array([-0.010, 0.0, 0.0])
    assert not call(d, [0.36], [0.008], pts([(0.15, -0.010), (0.20, -0.010)])).any()
    assert not d._rp_exit


def test_floor_veto_sticks_while_trigger_stays_on():
    d = det()
    rug, floor = [(0.15, 0.010), (0.20, 0.010), (0.24, 0.011)], [(0.28, 0.0), (0.31, 0.0)]
    out, keep = d._rp_exit_v2(d.rs_, *_cells([0.36], [0.008]), pts(rug + floor), {'ok': True}, 10.0)
    assert not out.any() and keep.all()                   # floor seen in front: kept, and protected against the region mask too
    assert not call(d, [0.36], [0.008], pts(rug), t=10.05).any()      # next frame no strip return (sparse rows): still kept


def test_latch_expires_from_first_sight():
    d = det()
    rug = pts([(0.15, 0.010), (0.20, 0.010)])
    assert call(d, [0.22], [0.011], rug).all()
    d._rp_chist = [(10.0 + 0.1 * i, 0.0) for i in range(11)]
    assert call(d, [0.22], [0.011], rug, t=11.0).all()
    assert not call(d, [0.22], [0.011], rug, t=14.5).any()   # > ttl (4 s) after first sight


def _cells(x, hc):
    x, hc = np.asarray(x, float), np.asarray(hc, float)
    y = np.zeros_like(x)
    return np.column_stack([x, y, hc, hc, np.ones_like(x)]), x, y, hc, x, y
