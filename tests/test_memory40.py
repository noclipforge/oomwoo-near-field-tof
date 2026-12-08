# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Round 40: remembered unresolved regions + the explicit margin rule (zone_space option mem, profile 'r40' = r38 + it).  Synthetic WORLD-FIXED objects: each frame a zone reads the height of the object under its footprint centre (in
the odometry frame), so a moving / turning robot sees the object move through the rings (test_contract.py uses sensor-fixed
heights).  Level calibration table, sensor at the robot front (sensor_xy = (footprint_r, 0), yaw 0)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import zone_space as zs  # noqa: E402

H = 67.0
COL = np.arange(64) % 8
R = 0.1745                    # footprint radius = sensor x: base_link 0.1745 + d m = d m ahead of the front


def _table():
    t = np.full(64, np.nan)
    for c, d in enumerate((134.0, 186.0, 275.0)):
        t[COL == c] = d
    return t


class _Cal:
    def __init__(self):
        self.table = _table(); self.H = H; self.noise_sd = None; self.sig_q90 = None; self.health = 'ok'; self.fold_deg = None


def _det(spec='r40', yaw=0.0, y=0.0, **kw):
    sp = dict(zs.parse_spec(spec), cold_s=0.0)
    sp.update(kw)
    return zs.ZoneSpaceDetector(None, sp, calib=_Cal(), sensor_xy=(R, y), sensor_yaw=yaw)


class World:
    """objs: (x0, x1, y0, y1, height mm) boxes in the odometry frame.  step(pose, n, drop=(lanes, rings)) feeds frames."""
    def __init__(self, det, objs):
        self.det, self.objs, self.t, self.out = det, list(objs), 0.0, []
        q = getattr(det, 'm_quad', None)
        if q is None:                                    # r38: same geometry from zone_footprint
            q = zs.zone_footprint(det.table, det.kw['H'], det.slant, det.az, det.sensor_xy, det.sensor_yaw, det.kw['hz_az_sign'])[0]
        with np.errstate(invalid='ignore'):
            self.cen = np.nanmean(q, 1)

    def heights(self, pose):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        X = x + c * self.cen[:, 0] - s * self.cen[:, 1]
        Y = y + s * self.cen[:, 0] + c * self.cen[:, 1]
        h = np.zeros(64)
        for x0, x1, y0, y1, hh in self.objs:
            m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            h = np.where(m, np.maximum(h, hh), h)
        return h.reshape(8, 8)[:, :3].copy()

    def step(self, pose, n=1, drop=None, geom=None):
        for _ in range(n):
            self.t += 0.1
            h = self.heights(pose if pose is not None else (geom or (0.0, 0.0, 0.0)))
            if drop is not None:
                h[drop] = np.nan
            t = _table()
            d = np.where(np.isfinite(t), t, 2000.0).copy()
            for z in range(64):
                if z % 8 < 3:
                    d[z] = t[z] * (1.0 - h[z // 8, z % 8] / H) if np.isfinite(h[z // 8, z % 8]) else np.nan
            D = np.stack([d, np.full(64, np.nan)], 1)
            S = np.stack([np.where(np.isfinite(d), 5.0, 255.0), np.full(64, np.nan)], 1)
            self.out.append(self.det.process(self.t, D, S, np.ones(64), pose=pose))
        return self.out[-1]

    def drive(self, x0, x1, v=0.05, y=0.0, yaw=0.0, stop_on_obstacle=True):
        """drive along x at v (m/s, 10 fps) from x0 to x1; returns the last x (stops at the first OBSTACLE if asked)."""
        x = x0
        while x <= x1 + 1e-9:
            r = self.step((x, y, yaw))
            if stop_on_obstacle and r.hazard == 'OBSTACLE':
                return x
            x += v * 0.1
        return x


SOCK = (0.30, 0.33, -0.10, 0.10, 15.0)          # crosswise, 125 mm ahead of the front at x = 0
LOW = (0.30, 0.33, 0.002, 0.016, 9.0)           # low, one lane wide: no 'beyond' pair, below hz_single_mm -> unresolved


def _stored(r):
    return [g for g in (r.regions or ())]


def test_profile_and_options():
    assert zs.PROFILES['r40'] == dict(zs.PROFILES['r38'], mem=1.0)
    assert zs.parse_spec('r38')['mem'] == 0.0 and zs.parse_spec('r40')['mem_margin_mm'] == 40.0
    for bad in ('r40,mem=2', 'r37,mem=1', 'r40,mem_nobs=0', 'r40,mem_cap=0.5', 'r40,mem_jump_m=0'):
        with pytest.raises(ValueError):
            zs.parse_spec(bad)
    w = World(_det('r38'), [])
    r = w.step((0.0, 0.0, 0.0), 3)
    assert r.regions is None and r.report_version is None                    # option off: no r40 fields
    w = World(_det(), [])
    r = w.step((0.0, 0.0, 0.0), 3)
    assert r.report_version == zs.REPORT_VERSION and r.regions == () and r.hazard == 'CLEAR' and r.backstop_mode == 'off'


def test_footprint_lower_bound_geometry():
    az, el = zs.zone_dirs()
    slant = np.sqrt(1.0 + np.tan(az) ** 2 + np.tan(el) ** 2)
    t = _table()
    yaw = math.radians(30.0)
    fp38, _ = zs.zone_ground_fwd(t, 65.0, slant, az, yaw)
    q, rn, fp, cos_lb = zs.zone_footprint(t, 65.0, slant, az, (0.0, 0.0), yaw)
    fl = np.isfinite(t)
    assert np.all(fp[fl] <= fp38[fl] + 1e-9)                                 # never farther than r38's (the fix)
    waz = yaw - az
    assert np.allclose(fp[fl], (rn * np.cos(np.abs(waz) + math.radians(3.75)))[fl])
    assert np.allclose(np.min(q[fl][:, :, 0], 1) * 1000.0, fp[fl])           # = the smallest forward x over the quad
    # example: 100 mm radial at 30 deg -> 89.7 (r38 edge) vs 83.1 mm (the far azimuth edge)
    assert abs(100 * math.cos(math.radians(30 - 3.75)) - 89.7) < 0.1 and abs(100 * math.cos(math.radians(30 + 3.75)) - 83.1) < 0.1


def test_planner_reference():
    v = lambda d: zs.planner_vmax(d, 0.5, 0.5, 20.0)
    assert abs(v(50) - 0.054) < 1e-3 and abs(v(75) - 0.093) < 1e-3 and abs(v(200) - 0.242) < 1e-3
    assert abs(zs.planner_need_mm(0.3, 0.5, 0.5, 20.0) - 260.0) < 1e-9 and v(20) == 0.0
    p = zs.PlannerRef(v_cruise=0.3, a_mps2=0.5, tau_s=0.5, margin_mm=20.0, detect_mm=260.0, give_up_s=1.0)
    assert abs(p.command(dict(level='CLEAR', hazard='CLEAR'), 0.0) - 0.3) < 1e-9
    a = p.command(dict(level='RAISED', hazard='RAISED', raised_dist_mm=100.0), 0.1)
    b = p.command(dict(level='RAISED', hazard='RAISED', raised_dist_mm=220.0), 0.2)        # the live distance jumped back out
    assert b == a                                                                           # never increases while RAISED
    assert p.command(dict(level='RAISED', hazard='RAISED', raised_dist_mm=100.0), 0.3, pose_ok=False) == 0.0   # no pose: stop
    ob = dict(level='OBSTACLE', hazard='OBSTACLE', hazard_why='unresolved_at_margin')
    assert p.command(ob, 1.0) == 0.0 and p.state == 'stopped'
    p.command(ob, 2.1)
    assert p.state == 'replan'


def test_far_only_seed_is_live_and_never_stored():
    """an item only the far ring sees: RAISED 'far' with its distance, but no region (far footprints are 160 mm deep)."""
    d = _det()
    far = (0.43, 0.56, -0.10, 0.10, 20.0)
    w = World(d, [far])
    r = w.step((0.0, 0.0, 0.0), 15)
    assert r.hazard == 'RAISED' and r.hazard_why == 'far' and r.raised_dist_mm is not None and r.raised_dist_mm > 150
    assert r.regions == () and r.n_candidates == 0


def test_stored_after_three_near_mid_frames_and_one_frame_spike_is_nothing():
    d = _det()
    w = World(d, [LOW])
    w.step((0.0, 0.0, 0.0), 2)
    assert w.out[-1].regions == () and w.out[-1].n_candidates == 1
    w.objs = []
    w.step((0.0, 0.0, 0.0), 8)                                   # gone before the 3rd frame: the candidate expires (> 0.5 s)
    assert w.out[-1].regions == () and w.out[-1].n_candidates == 0 and w.out[-1].hazard == 'CLEAR'
    w.objs = [LOW]
    r = w.step((0.0, 0.0, 0.0), 3)
    assert len(r.regions) == 1 and any(e['event'] == 'stored' for e in r.region_events)
    # a one-frame live raise can never trigger the margin rule (the episode needs ms_nobs frames)
    d2 = _det()
    w2 = World(d2, [(0.18, 0.20, -0.1, 0.1, 30.0)])              # a tall return right at the window
    r = w2.step((0.0, 0.0, 0.0), 1)
    assert r.hazard != 'OBSTACLE'


def test_low_item_stops_at_the_margin_without_any_backstop():
    """a 9 mm crosswise item (no 'beyond' signature): r38 needed the travel backstop; r40 keeps it as a region and the margin rule
    stops the robot before contact, with the reported distance a lower bound of the true one."""
    d = _det()
    w = World(d, [LOW])
    x = w.drive(0.0, 0.2, v=0.05)
    r = w.out[-1]
    true_mm = 1000.0 * (LOW[0] - x - R)
    assert r.hazard == 'OBSTACLE' and r.hazard_why == 'unresolved_at_margin'
    assert r.obstacle_dist_mm <= 40.0 and true_mm > 0.0 and r.obstacle_dist_mm <= true_mm
    assert all(o.raised_dist_mm is None or o.raised_dist_mm <= 1000.0 * (LOW[0] - 0.0 - R) for o in w.out)
    # standing still in front of it: held, never released by time
    w.step((x, 0.0, 0.0), 50)
    assert all(o.hazard == 'OBSTACLE' for o in w.out[-50:])


def test_single_lane_dropout_keeps_the_region():
    d = _det()
    w = World(d, [LOW])
    w.step((0.0, 0.0, 0.0), 4)
    assert len(w.out[-1].regions) == 1
    lanes = (np.arange(8), slice(0, 2))
    r = w.step((0.0, 0.0, 0.0), 10, drop=(slice(3, 5), slice(0, 2)))      # two lanes lose their near/mid returns
    assert len(r.regions) == 1 and r.hazard in ('RAISED', 'OBSTACLE')
    assert r.regions[0]['state'] in ('observed', 'remembered')
    del lanes


def test_near_blind_disappearance_partial_footprints_do_not_clear():
    """the item gets closer than the near footprint: the near / mid footprints now read the floor BEYOND it (they do not contain
    it) -> the region stays and the margin rule stops the robot; the item is never 'cleared'."""
    d = _det()
    w = World(d, [LOW])
    x = w.drive(0.0, 0.2, v=0.03)
    assert w.out[-1].hazard_why == 'unresolved_at_margin'
    assert not any(e['event'] == 'clear_floor' for o in w.out for e in o.region_events)
    seen_live = [o for o in w.out if o.hazard_why == 'near_mid']
    assert seen_live and any(o.hazard_why == 'remembered' for o in w.out)   # it went out of sight before the stop
    assert 1000.0 * (LOW[0] - x - R) > 0.0


def test_clear_floor_needs_a_footprint_that_holds_the_whole_region():
    """(1) still: a phantom seen by one near zone, then that same (whole) footprint reads floor for 3 frames -> 'clear_floor'.
    (2) seen while moving: the region is the union of the zone's shifted footprints (55 mm deep), so no near footprint holds it;
    a near footprint lying across part of it reads floor (partial) -> kept.  Backing up 30 mm the mid footprint still holds only
    part of it -> kept; 60 mm -> the mid footprint holds it all -> 'clear_floor'."""
    d = _det()
    w = World(d, [])
    px, py = np.nanmean(d.m_quad, 1)[3 * 8]
    w.objs = [(px - 0.003, px + 0.003, py - 0.002, py + 0.002, 12.0)]
    w.step((0.0, 0.0, 0.0), 4)
    assert len(w.out[-1].regions) == 1
    w.objs = []
    w.step((0.0, 0.0, 0.0), 3)
    assert w.out[-1].regions == () and any(e['event'] == 'clear_floor' for e in w.out[-1].region_events)
    for back, want in ((0.03, False), (0.06, True)):
        d = _det()
        w = World(d, [(px - 0.004, px + 0.012, py - 0.002, py + 0.002, 12.0)])
        x = 0.0
        for _ in range(4):
            w.step((x, 0.0, 0.0)); x += 0.005
        assert len(w.out[-1].regions) == 1 and w.out[-1].regions[0]['x'][1] - w.out[-1].regions[0]['x'][0] > 0.05
        w.objs = []
        w.step((x, 0.0, 0.0), 10)
        assert len(w.out[-1].regions) == 1                         # partial footprints reading floor do not clear
        w.step((x - back, 0.0, 0.0), 5)
        cleared = any(e['event'] == 'clear_floor' for o in w.out for e in o.region_events)
        assert cleared == want and (w.out[-1].regions == ()) == want, back


def test_flicker_is_stored_across_gaps():
    up = [LOW]
    d = _det()
    w = World(d, up)
    for _ in range(3):
        w.objs = up; w.step((0.0, 0.0, 0.0), 1)
        w.objs = []; w.step((0.0, 0.0, 0.0), 2)                   # 0.2 s gaps <= hz_gap_s
    assert len(w.out[-1].regions) == 1


def test_two_objects_two_regions():
    d = _det()
    w = World(d, [(0.30, 0.32, 0.03, 0.05, 9.0), (0.30, 0.32, -0.05, -0.03, 9.0)])
    r = w.step((0.0, 0.0, 0.0), 4)
    assert len(r.regions) == 2 and len({g['id'] for g in r.regions}) == 2


def test_mat_is_crossed_and_its_region_cleared():
    d = _det()
    w = World(d, [(0.30, 3.0, -1.0, 1.0, 12.0)])
    w.drive(0.0, 0.40, v=0.05)
    assert not any(o.hazard == 'OBSTACLE' for o in w.out)
    assert any(e['event'] == 'mat' for o in w.out for e in o.region_events) and w.out[-1].floor_class == 'mat'
    assert w.out[-1].regions == ()


def test_block_that_ends_is_never_a_mat_and_stops_at_the_margin_or_beyond():
    d = _det()
    w = World(d, [(0.30, 0.42, -1.0, 1.0, 20.0)])
    x = w.drive(0.0, 0.3, v=0.05)
    assert w.out[-1].hazard == 'OBSTACLE' and 1000.0 * (0.30 - x - R) > 0.0 and d.ms_n_acc == 0


def test_mat_elsewhere_or_on_the_other_sensor_does_not_clear_a_sock():
    """P8: A accepts a MAT while B holds a sock region -> B keeps it (per-sensor memory) and the robot level is not CLEAR.
    Same sensor: a sock on the mat (region height 12 + 10 above the floor) is not explained by the 12 mm level."""
    A = _det(yaw=math.radians(-30.0), y=-0.02)
    B = _det(yaw=math.radians(30.0), y=0.02)
    wa = World(A, [(0.25, 3.0, -1.0, 1.0, 12.0)])                 # A's world: a mat (B's world below: a sock, no mat)
    sock = (0.30, 0.32, 0.06, 0.12, 9.0)
    wb = World(B, [sock])
    for i in range(12):
        ra = wa.step((0.0, 0.0, 0.0)); rb = wb.step((0.0, 0.0, 0.0))
    assert ra.floor_class == 'mat' and rb.floor_class == 'floor' and len(rb.regions) == 1
    c = zs.combine([ra, rb], now=rb.report_t)
    assert c['hazard'] in ('RAISED', 'OBSTACLE')
    d = _det()
    w = World(d, [(0.30, 3.0, -1.0, 1.0, 12.0), (0.36, 0.38, -0.03, 0.03, 22.0)])
    w.drive(0.0, 0.40, v=0.05)
    assert w.out[-1].hazard == 'OBSTACLE'                         # the sock on the mat is not cleared by the mat


def test_turn_away_and_back_keeps_the_region():
    """stopped at the margin before a low item, turn 180 deg in place: the region is behind (not ahead: no OBSTACLE) but within
    footprint_r + mem_pass_mm, so it is kept; turning back -> OBSTACLE again (the item is in the blind range, unseen)."""
    d = _det()
    w = World(d, [LOW])
    x = w.drive(0.0, 0.2, v=0.05)
    assert w.out[-1].hazard_why == 'unresolved_at_margin'
    for k in range(1, 19):                                         # 18 x 10 deg in place
        w.step((x, 0.0, math.radians(10.0 * k)), 1)
    r = w.out[-1]
    assert r.hazard != 'OBSTACLE' and len(r.regions) == 1 and r.regions[0]['dist_mm'] is None
    for k in range(17, -1, -1):
        w.step((x, 0.0, math.radians(10.0 * k)), 1)
    assert w.out[-1].hazard == 'OBSTACLE' and w.out[-1].hazard_why == 'unresolved_at_margin'
    # drive away 0.5 m after turning round: passed, dropped
    for k in range(1, 19):
        w.step((x, 0.0, math.radians(10.0 * k)), 1)
    xx = x
    for _ in range(12):
        xx -= 0.05
        w.step((xx, 0.0, math.pi), 1)
    assert w.out[-1].regions == () and any(e['event'] == 'passed' for o in w.out for e in o.region_events)


def test_pose_loss_and_reset():
    d = _det()
    w = World(d, [LOW])
    w.step((0.0, 0.0, 0.0), 4)
    r = w.step(None, 3)
    assert r.hazard == 'OBSTACLE' and r.hazard_why == 'no_pose_unresolved' and r.pose_valid is False
    r = w.step((0.0, 0.0, 0.0), 1)                                 # back, same place
    assert r.hazard != 'OBSTACLE' or r.hazard_why != 'no_pose_unresolved'
    assert r.pose_valid
    r = w.step((1.0, 0.0, 0.0), 1)                                 # odometry jumped 1 m: the stored geometry is void
    assert r.hazard == 'OBSTACLE' and r.hazard_why == 'pose_reset'
    w.objs = []
    w.step((1.0, 0.0, 0.0), 30)
    assert all(o.hazard_why == 'pose_reset' for o in w.out[-30:])  # never self-recovers
    d.clear_regions()
    assert w.step((1.0, 0.0, 0.0), 1).hazard == 'CLEAR'


def test_no_pose_from_the_start_never_clears():
    d = _det()
    w = World(d, [LOW])
    w.step(None, 4)
    assert w.out[-1].hazard == 'OBSTACLE' and w.out[-1].hazard_why == 'no_pose_unresolved'
    w.objs = []
    w.step(None, 40)
    assert all(o.hazard == 'OBSTACLE' for o in w.out[-40:])
    r = w.step((0.0, 0.0, 0.0), 1)                                 # a first pose after regions stored without one: void
    assert r.hazard_why == 'pose_reset'


def test_capacity_merges_never_evicts():
    d = _det(mem_cap=2)
    objs = [(0.30, 0.32, 0.06, 0.075, 9.0), (0.30, 0.32, 0.002, 0.016, 9.0), (0.30, 0.32, -0.075, -0.06, 9.0)]
    w = World(d, objs)
    r = w.step((0.0, 0.0, 0.0), 4)
    assert len(r.regions) == 2 and r.mem_full and r.mem_overflow >= 1
    ys = sorted(g['y'][0] for g in r.regions) + sorted(g['y'][1] for g in r.regions)
    assert min(ys) < -0.06 and max(ys) > 0.06                     # every object still covered by some region


def test_report_schema_fields():
    d = _det()
    w = World(d, [LOW])
    r = w.step((0.0, 0.0, 0.0), 4)
    g = r.regions[0]
    for k in ('id', 'kind', 'x', 'y', 'height_mm', 'frames', 'unc_mm', 'state', 'dist_mm', 'nopose'):
        assert k in g
    assert g['state'] == 'observed' and g['frames'] >= 3 and g['dist_mm'] is not None
    c = zs.combine([r, r], now=r.report_t)
    assert c['raised_dist_mm'] == r.raised_dist_mm


def test_r40_legacy_fields_equal_r38():
    """the memory is a post-process of the contract: legacy stop / evidence / floor_state are r38's."""
    out = {}
    for spec in ('r38', 'r40'):
        w = World(_det(spec), [LOW])
        w.drive(0.0, 0.15, v=0.05, stop_on_obstacle=False)
        out[spec] = w.out
    assert [r.stop for r in out['r38']] == [r.stop for r in out['r40']]
    assert [r.floor_state for r in out['r38']] == [r.floor_state for r in out['r40']]
