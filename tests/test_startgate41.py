# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 41: start-up storage gate (G1), health re-level (G2), one-sided MAT clearing (G3), distance coverage
flag (G4); profile 'r41' = r40 + them.  Same synthetic world-fixed objects as test_memory40.py."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402
from test_memory40 import World, _det, R, H     # noqa: E402

CAUT = (0.33, 0.40, -0.12, 0.12, 7.0)           # 7 mm over the mid ring only: a caution window (>= 6 mm), no raise (< 8 mm), no plateau
LOW = (0.30, 0.33, 0.002, 0.016, 9.0)           # one lane, 9 mm: unresolved raise (non-caution evidence)
FLAT = (0.0, 3.0, -1.0, 1.0, 4.5)               # +4.5 mm everywhere (the tilt gauge is switched off in these tests: it would absorb a quiet
                                                # seat): cold check 'refused' (> cold_tol 4), no caution (< 6), no plateau (< 5)


def _kinds(r):
    return [g['kind'] for g in r.regions]


def test_profile_and_options_r41():
    assert zs.PROFILES['r41'] == dict(zs.PROFILES['r40'], startgate=1.0, sg_flush=1.0, relevel=1.0, mem_mat_one=1.0, distflag=1.0)
    for k in ('startgate', 'relevel', 'mem_mat_one', 'distflag', 'sg_flush'):
        assert zs.parse_spec('r40')[k] == 0.0 and zs.parse_spec('r41')[k] == 1.0
    for bad in ('r38,startgate=1', 'r37,relevel=1', 'r36,mem_mat_one=1', 'r35,distflag=1', 'r41,startgate=2', 'r41,sg_mm=0', 'r41,relevel_valid=1.5',
                'r41,relevel_rms=0', 'r41,mem_mat_tol_hi=-1', 'r41,sg_flush=3'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    w = World(_det('r40'), [])
    r = w.step((0.0, 0.0, 0.0), 3)
    assert r.startup_gate is None and r.dist_unobserved is None and r.report_version == zs.REPORT_VERSION     # older profiles: nothing new
    w = World(_det('r41'), [])
    r = w.step((0.0, 0.0, 0.0), 3)
    assert r.startup_gate is True and r.dist_unobserved is False and r.report_version == zs.REPORT_VERSION_41


# ---------------------------------------------------------------------------------------------------------------------- G1
def test_caution_is_not_stored_before_the_first_motion_but_stored_after():
    for spec, stored_before in (('r40', 1), ('r41', 0)):
        d = _det(spec)
        w = World(d, [CAUT])
        r = w.step((0.0, 0.0, 0.0), 12)
        assert len(r.regions) == stored_before
        if spec == 'r41':
            assert r.startup_gate is True and r.hazard == 'RAISED' and r.hazard_why == 'caution_start' and r.raised_dist_mm is not None
            assert r.level == 'RAISED'                                    # reported live, never CLEAR
            r = w.step((0.002, 0.0, 0.0), 3)                              # 2 mm: still standing (jitter)
            assert r.startup_gate is True and r.regions == ()
            for x in (0.004, 0.006, 0.008, 0.010, 0.012, 0.014, 0.016, 0.018):
                r = w.step((x, 0.0, 0.0))                                 # > 3 mm: the gate is off for good
            assert r.startup_gate is False and _kinds(r) == ['caution'] and r.hazard_why == 'remembered'
            r = w.step((0.0, 0.0, 0.0), 2)                                # driving back to the start does not re-arm it
            assert r.startup_gate is False


def test_yaw_alone_opens_the_gate_and_no_pose_never_does():
    d = _det('r41')
    w = World(d, [CAUT])
    w.step((0.0, 0.0, 0.0), 6)
    assert w.out[-1].startup_gate is True
    w.step((0.0, 0.0, math.radians(1.5)), 1)
    assert w.out[-1].startup_gate is True                                 # 1.5 deg: below sg_deg
    w.step((0.0, 0.0, math.radians(2.5)), 1)
    assert w.out[-1].startup_gate is False
    d = _det('r41')                                                       # without a pose the robot never 'moved'
    w = World(d, [CAUT])
    for _ in range(30):
        r = w.step(None)
    assert r.startup_gate is True and r.regions == () and r.hazard_why == 'caution_start'


def test_non_caution_evidence_is_stored_before_the_first_motion_as_in_r40():
    out = {}
    for spec in ('r40', 'r41'):
        d = _det(spec)
        w = World(d, [LOW])
        out[spec] = w.step((0.0, 0.0, 0.0), 6)
    assert _kinds(out['r41']) == _kinds(out['r40']) == ['raised'] and out['r41'].startup_gate is True
    assert out['r41'].hazard == out['r40'].hazard and out['r41'].regions[0]['height_mm'] == out['r40'].regions[0]['height_mm']


def test_pose_reset_rearms_the_start_gate():
    d = _det('r41')
    w = World(d, [LOW])
    w.step((0.0, 0.0, 0.0), 4)
    r = w.step((1.0, 0.0, 0.0), 1)                                        # odometry jumped: first motion, gate off
    assert r.startup_gate is False and r.hazard_why == 'pose_reset'
    d.clear_regions()                                                     # the caller's explicit recovery re-arms the gate
    w.objs = [(1.33, 1.40, -0.12, 0.12, 7.0)]                              # the same caution patch, ahead of the new pose
    w.step((1.0, 0.0, 0.0), 1)
    assert w.out[-1].startup_gate is True
    r = w.step((1.0, 0.0, 0.0), 12)
    assert r.startup_gate is True and r.regions == () and r.hazard_why == 'caution_start'
    d.reset()                                                             # a reset re-arms it too
    assert d.m_moved is False and d.m_p0 is None


def test_caution_history_before_the_motion_is_not_a_post_motion_window():
    """sg_flush: the 5 standing frames of a caution window do not store it the frame the gate opens (the seat lasts a few
    frames into the motion on the real robot)."""
    d = _det('r41')
    w = World(d, [CAUT])
    w.step((0.0, 0.0, 0.0), 8)
    r = w.step((0.005, 0.0, 0.0), 1)                                      # motion > 3 mm: the very frame the gate opens
    assert r.startup_gate is False and r.regions == ()
    d2 = _det('r41,sg_flush=0')
    w2 = World(d2, [CAUT])
    w2.step((0.0, 0.0, 0.0), 8)
    assert len(w2.step((0.005, 0.0, 0.0), 1).regions) == 1                # without the flush the stale window stores it at once


# ---------------------------------------------------------------------------------------------------------------------- G2
def _hz(out):
    return [(o.hazard, o.hazard_why, o.raised_dist_mm, o.obstacle_dist_mm, o.stop, o.state, o.floor_class, o.regions) for o in out]


def test_relevel_changes_health_only_never_hazard_or_regions():
    """a planar seat offset (+4.5 mm on every zone) makes r40's cold check refuse (health 'refused'); with G2 the health is 'ok'.
    Hazards, regions, state, stop are identical with and without G2."""
    res = {}
    for spec in ('r40,startgate=1', 'r40,startgate=1,relevel=1'):
        d = _det(spec, cold_s=1.0, gauge=0.0)
        w = World(d, [FLAT])
        w.step((0.0, 0.0, 0.0), 14)
        res[spec] = w.out
    a, b = res['r40,startgate=1'], res['r40,startgate=1,relevel=1']
    assert a[-1].health == 'refused' and b[-1].health == 'ok'
    assert _hz(a) == _hz(b)
    assert [o.state for o in a] == [o.state for o in b] and [o.stop for o in a] == [o.stop for o in b]
    assert a[-1].level == 'FAULT' and b[-1].level == 'CLEAR'                # only the health-derived level differs
    d = _det('r40,relevel=1', cold_s=1.0, gauge=0.0)
    w = World(d, [FLAT])
    w.step((0.0, 0.0, 0.0), 14)
    assert d.rl_info['ok'] and d.rl_info['rms'] < 0.1 and abs(d.rl_info['off']) <= 8.0
    # after the first wheel motion the plain check applies again: the planar shift is for the standing seat only
    w.step((0.0, 0.0, 0.0), 1)
    d2 = _det('r40,relevel=1', cold_s=1.0, gauge=0.0)
    w2 = World(d2, [FLAT])
    w2.step((0.0, 0.0, 0.0), 12)
    assert d2.rl_ok
    w2.step((0.01, 0.0, 0.0), 1)
    assert not d2.rl_ok and w2.out[-1].health == 'refused'


def test_relevel_refuses_an_item_in_view_and_a_non_planar_floor():
    for objs in ([(0.25, 0.33, -0.2, 0.2, 15.0)], [(0.0, 3.0, -1.0, 0.0, 9.0)]):      # a 15 mm flat item over the near ring; a half-step
        d = _det('r40,relevel=1', cold_s=1.0, gauge=0.0)
        w = World(d, objs)
        w.step((0.0, 0.0, 0.0), 14)
        assert not d.rl_ok and w.out[-1].health == 'refused'


def test_relevel_bounds():
    """offset cap and zone-residual cap are real limits (a planar floor 9 mm high is a mount problem, not a seat)."""
    d = _det('r40,relevel=1', cold_s=1.0, gauge=0.0)
    w = World(d, [(0.0, 3.0, -1.0, 1.0, 4.5)])
    w.step((0.0, 0.0, 0.0), 14)
    assert d.rl_ok
    d = _det('r40,relevel=1,relevel_off=4', cold_s=1.0, gauge=0.0)
    w = World(d, [(0.0, 3.0, -1.0, 1.0, 4.5)])
    w.step((0.0, 0.0, 0.0), 14)
    assert not d.rl_ok and d.rl_info['why'] == 'offset'
    d = _det('r40,relevel=1,relevel_max=0.01', cold_s=1.0, gauge=0.0)
    w = World(d, [(0.0, 3.0, -1.0, 1.0, 4.5), (0.30, 0.33, 0.002, 0.016, 5.5)])
    w.step((0.0, 0.0, 0.0), 14)
    assert not d.rl_ok


# ---------------------------------------------------------------------------------------------------------------------- G3
def _mat_clear(spec, cell_h, mat_h=12.0, far_valid=8, frames=7):
    """store a one-lane region of height cell_h, then replace the world by a flat mat of mat_h (the region's own zone returns
    nothing from then on, so its cell keeps cell_h; its neighbours' footprints overlap it): did the MAT acceptance clear it?"""
    d = _det(spec)
    w = World(d, [(0.30, 0.33, 0.002, 0.016, cell_h)])
    w.step((0.0, 0.0, 0.0), 4)
    assert len(w.out[-1].regions) == 1
    z = next(iter(d.m_regions[0]['cells']))
    w.objs = [(0.0, 3.0, -1.0, 1.0, mat_h)]
    rows = np.r_[z // 8, np.arange(far_valid, 8)].astype(int)               # the cell's own near/mid zone and the far lanes that return nothing
    cols = np.r_[z % 8, np.full(8 - far_valid, 2)].astype(int)
    w.step((0.0, 0.0, 0.0), frames, drop=(rows, cols))
    ev = [e['event'] for o in w.out for e in o.region_events]
    return 'mat' in ev, 'mat_mismatch' in ev, d


def test_one_sided_mat_clear():
    assert _mat_clear('r41', 16.4)[0]                                          # +4.4 above the level: clears
    ok, mism, d = _mat_clear('r41', 16.6)
    assert not ok and mism and len(d.m_regions) >= 1                           # +4.6: stays (reported as a mismatch)
    assert _mat_clear('r41', 9.0, mat_h=19.0)[0]                               # -10 below the level: clears, however far below
    assert _mat_clear('r41', 9.0, mat_h=24.0)[0]                               # -15
    # r40's two-sided +-3 mm rule: +4.4 stays, -10 stays
    assert not _mat_clear('r40', 16.4)[0] and not _mat_clear('r40', 9.0, mat_h=19.0)[0]
    assert _mat_clear('r40', 14.5)[0]                                          # +2.5: r40 clears too
    # the tolerance is a key
    assert _mat_clear('r41,mem_mat_tol_hi=5.0', 16.6)[0] and not _mat_clear('r41,mem_mat_tol_hi=4.0', 16.4)[0]


def test_mat_clearing_needs_three_valid_far_lanes():
    ok3, _, _ = _mat_clear('r41', 14.0, far_valid=3)
    ok2, _, d2 = _mat_clear('r41', 14.0, far_valid=2)
    assert ok3 and not ok2 and len(d2.m_regions) == 1 and d2.ms_n_acc >= 1     # 2 lanes: the plateau is accepted (r38 guard needs 2) but the region stays
    assert _mat_clear('r40', 14.0, far_valid=2)[0]                             # r40 had no such guard


def test_sock_on_the_mat_is_not_cleared_by_the_one_sided_rule():
    """a sock standing 10 mm above a 12 mm mat is +10 above the level: stays (the cell is above, not below)."""
    d = _det('r41')
    w = World(d, [(0.30, 3.0, -1.0, 1.0, 12.0), (0.36, 0.38, -0.03, 0.03, 22.0)])
    w.drive(0.0, 0.40, v=0.05)
    assert w.out[-1].hazard == 'OBSTACLE'


def test_mat_is_still_crossed_under_r41():
    d = _det('r41')
    w = World(d, [(0.30, 3.0, -1.0, 1.0, 12.0)])
    w.drive(0.0, 0.40, v=0.05)
    assert not any(o.hazard == 'OBSTACLE' for o in w.out) and w.out[-1].floor_class == 'mat' and w.out[-1].regions == ()


# ---------------------------------------------------------------------------------------------------------------------- G4
def _lane_box(d, lane, ring=1, h=20.0, half=0.008):
    q = d.m_quad[lane * 8 + ring]
    cx, cy = float(np.nanmean(q[:, 0])), float(np.nanmean(q[:, 1]))
    return (cx - half, cx + half, cy - half, cy + half, h)


def test_dist_unobserved_flag():
    d = _det('r41', yaw=math.radians(-26.0), y=-0.019)                         # like the yawed sensor: its inner lanes look past the front
    inner = [l for l in range(8) if d.inner_lane[l]]
    outer = [l for l in range(8) if not d.inner_lane[l]]
    assert inner and outer
    w = World(d, [_lane_box(d, inner[0])])
    r = w.step((0.0, 0.0, 0.0), 8)
    assert r.hazard in ('RAISED', 'OBSTACLE') and r.dist_unobserved is True
    d = _det('r41', yaw=math.radians(-26.0), y=-0.019)
    w = World(d, [_lane_box(d, outer[0])])
    r = w.step((0.0, 0.0, 0.0), 8)
    assert r.hazard in ('RAISED', 'OBSTACLE') and r.dist_unobserved is False
    d = _det('r41', yaw=math.radians(-26.0), y=-0.019)                         # inner and outer together: the outer lane sees it
    w = World(d, [_lane_box(d, inner[0]), _lane_box(d, outer[0])])
    assert w.step((0.0, 0.0, 0.0), 8).dist_unobserved is False
    d = _det('r41', yaw=math.radians(-26.0), y=-0.019)                         # nothing raised
    assert World(d, []).step((0.0, 0.0, 0.0), 4).dist_unobserved is False
    d = _det('r41', yaw=math.radians(-26.0), y=-0.019, distflag=0.0)
    assert World(d, [_lane_box(d, inner[0])]).step((0.0, 0.0, 0.0), 8).dist_unobserved is None


def test_dist_unobserved_changes_no_number():
    out = {}
    for spec in ('r41', 'r41,distflag=0'):
        d = _det(spec, yaw=math.radians(-26.0), y=-0.019)
        inner = [l for l in range(8) if d.inner_lane[l]]
        w = World(d, [_lane_box(d, inner[0])])
        w.step((0.0, 0.0, 0.0), 8)
        out[spec] = [(o.hazard, o.hazard_why, o.raised_dist_mm, o.obstacle_dist_mm) for o in w.out]
    assert out['r41'] == out['r41,distflag=0']


# ----------------------------------------------------------------------------------------------------------- older profiles
def test_older_profiles_are_untouched_by_the_round_41_keys():
    for spec in ('on', 'r35', 'r35fast', 'r36', 'r37', 'r38', 'r40'):
        kw = zs.parse_spec(spec)
        assert all(kw[k] == 0.0 for k in ('startgate', 'relevel', 'mem_mat_one', 'distflag', 'sg_flush'))
    assert {k: v for k, v in zs.PROFILES['r40'].items()} == dict(zs.PROFILES['r38'], mem=1.0)
