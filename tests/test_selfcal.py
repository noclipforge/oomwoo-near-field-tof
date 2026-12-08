# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""selfcal.py (round 36): plane fit with fixed height, multi-view acceptance, zone dropping, health classes, bounded update, JSON."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import selfcal as sc  # noqa: E402

H = 67.0
COL = np.arange(64) % 8
RNG = np.random.default_rng(7)


def _frames(views, n=40, noise=0.4, status=5.0, sigma=3.0):
    """views: list of (64,) depth arrays (NaN above the floor) -> calibrate() frames with n noisy frames per view."""
    D, S, SG, NT, V = [], [], [], [], []
    for v, d in enumerate(views):
        for _ in range(n):
            x = np.where(np.isfinite(d), d + RNG.normal(0, noise, 64), 2000.0)
            D.append(x); S.append(np.where(np.isfinite(d), status, 5.0)); SG.append(np.full(64, sigma)); NT.append(np.ones(64)); V.append(v)
    return dict(dist=np.array(D), status=np.array(S), sigma=np.array(SG), nt=np.array(NT), view=np.array(V))


def _floor(pitch_deg=0.0, roll_deg=0.0, dH=0.0):
    return sc.plane_depth(math.radians(pitch_deg), math.radians(roll_deg), dH, H)


def test_plane_fit_recovers_pitch_roll_and_height():
    for p, r, dh in ((0.0, 0.0, 0.0), (2.0, -1.5, 3.0), (-3.0, 4.0, -2.0), (5.0, 2.0, 1.0)):
        f = sc.fit_plane(_floor(p, r, dh), H)
        assert abs(f['pitch_deg'] - p) < 0.02 and abs(f['roll_deg'] - r) < 0.02 and abs(f['dH'] - dh) < 0.11
        assert np.nanmax(np.abs(f['res'])) < 0.1
    # height outside the bound is clipped to the bound (the fit cannot buy pitch with a free height)
    f = sc.fit_plane(_floor(0.0, 0.0, 9.0), H, dH_max=5.0)
    assert abs(f['dH'] - 5.0) < 1e-9


def test_two_views_accepted_and_table_keeps_real_optics_residuals():
    base = _floor(-1.0, -2.0, 2.0)
    bump = np.zeros(64); bump[COL == 2] = 3.0 * (-1.0) ** np.arange(8)  # far-ring optics deviation, mm of depth
    d = base + bump
    c = sc.calibrate(_frames([d, d]), H)
    assert c.accepted and c.n_views == 2 and c.health == 'normal'
    assert abs(c.pitch_deg + 1.0) < 0.15 and abs(c.roll_deg + 2.0) < 0.15
    fl = np.isfinite(d)
    assert np.nanmax(np.abs(c.table[fl] - d[fl])) < 0.6                     # the table is the measured floor (plane + residual)
    assert c.usable.sum() == 24 and np.all(c.noise_sd[fl] < 1.0) and np.all(np.abs(c.sig_q90[fl] - 3.0) < 1e-9)


def test_single_still_view_is_never_accepted():
    c = sc.calibrate(_frames([_floor()]), H)
    assert not c.accepted and any('too_few_views' in x for x in c.reasons)


def test_views_with_different_pose_are_rejected():
    c = sc.calibrate(_frames([_floor(0.0), _floor(1.2)]), H)
    assert not c.accepted and any('views_disagree_pose' in x for x in c.reasons)


def test_flat_sock_in_one_view_is_dropped_not_averaged():
    clean = _floor(0.5, 0.0)
    sock = clean.copy()
    for z in (3 * 8 + 1, 4 * 8 + 1, 3 * 8 + 2, 4 * 8 + 2):                # 12 mm sock over 4 mid/far zones in view 1 only
        sock[z] = clean[z] * (1 - 12.0 / H)
    c = sc.calibrate(_frames([clean, sock]), H)
    for z in (25, 33, 26, 34):                                             # never averaged: restored from the farther (clean) view
        assert c.dropped[z] == 'views_disagree' and c.ref_src[z] == 'far_view' and abs(c.table[z] - clean[z]) < 0.6
    assert c.accepted and c.health_info['zone_agree_share'] < 0.84         # 20 of 24 zones agree (83 %)
    # the same sock in BOTH views (robot never moved): not absorbed silently -- it stands above the fixed-height plane
    c2 = sc.calibrate(_frames([sock, sock]), H)
    assert all(not c2.usable[z] for z in (25, 33, 26, 34)) or not c2.accepted


def test_mostly_disagreeing_views_reject():
    a = _floor(); b = a.copy(); b[COL == 1] = a[COL == 1] * (1 - 8.0 / H); b[COL == 2] = a[COL == 2] * (1 - 8.0 / H)
    c = sc.calibrate(_frames([a, b]), H)
    assert not c.accepted


def test_health_classes():
    # normal: level template
    c = sc.calibrate(_frames([_floor(), _floor()]), H)
    assert c.health == 'normal' and 210 <= c.health_info['far_median_mm'] <= 285 and c.health_info['lookahead_mm'] > 250
    # pointed up 5 deg: far ring beyond the band -> degraded (works, slower), look-ahead falls back to a nearer ring
    up = _floor(5.0)
    c = sc.calibrate(_frames([up, up]), H)
    assert c.health == 'degraded' and c.accepted and c.health_info['far_median_mm'] > 285
    assert c.health_info['lookahead_mm'] < c.health_info['far_median_mm']
    # floor not in view (a box face: all rings read about the same depth) -> service
    box = np.where(COL < 3, 150.0 + COL * 2.0, np.nan)
    c = sc.calibrate(_frames([box, box]), H)
    assert c.health == 'service' and not c.accepted
    # too few usable near + mid zones -> service
    few = _floor(); few[(COL == 0) | ((COL == 1) & (np.arange(64) // 8 < 5))] = np.nan
    c = sc.calibrate(_frames([few, few]), H)
    assert c.health == 'service'


def test_accept_update_is_bounded():
    a = sc.calibrate(_turned(_frames([_floor(0.0), _floor(0.0)])), H)
    b = sc.calibrate(_turned(_frames([_floor(2.0), _floor(2.0)])), H)
    use, info = sc.accept_update(a, b)
    assert info['replaced'] and not info['recal_big'] and use.to_json() == b.to_json()
    big = sc.calibrate(_turned(_frames([_floor(5.0), _floor(5.0)])), H)
    use, info = sc.accept_update(a, big)
    assert use.table is not None and info['recal_big'] and not info['replaced'] and use.recal_big and not a.recal_big
    big3 = sc.calibrate(_turned(_frames([_floor(5.0), _floor(5.0), _floor(5.0)])), H)
    use, info = sc.accept_update(a, big3)
    assert info['replaced'] and info['recal_big'] and abs(use.pitch_deg - big3.pitch_deg) < 1e-12
    rej = sc.calibrate(_frames([_floor(0.5)]), H)
    use, info = sc.accept_update(a, rej)
    assert use is a and not info['replaced']


def test_json_roundtrip(tmp_path):
    c = sc.calibrate(_frames([_floor(1.0, 1.0), _floor(1.0, 1.0)]), H)
    p = tmp_path / 'cal.json'
    c.save(str(p))
    d = sc.Calib.load(str(p))
    assert np.allclose(d.table, c.table, equal_nan=True) and np.array_equal(d.usable, c.usable)
    assert d.health == c.health and d.accepted == c.accepted and abs(d.pitch_deg - c.pitch_deg) < 1e-12


def test_views_must_be_different_headings_when_odometry_is_given():
    fr = _frames([_floor(), _floor()])
    fr['heading'] = np.where(fr['view'] == 0, 0.0, math.radians(10.0))     # "two views" 10 deg apart: the robot barely turned
    c = sc.calibrate(fr, H)
    assert not c.accepted and any('views_not_turned' in x for x in c.reasons)
    fr['heading'] = np.where(fr['view'] == 0, math.radians(170.0), math.radians(-100.0))   # 90 deg apart across +-180
    assert sc.calibrate(fr, H).accepted


def test_single_heading_update_is_provisional_and_bounded():
    a = sc.calibrate(_frames([_floor(0.0), _floor(0.0)]), H)
    b = sc.calibrate(_frames([_floor(2.0), _floor(2.0)]), H)       # two still recordings at one heading
    assert sc.accept_update(None, b, single_heading=True)[0] is None
    use, info = sc.accept_update(a, b, single_heading=True)
    assert info['reason'] == 'provisional_single_heading' and use.health == 'degraded' and use.health_info['provisional']
    big = sc.calibrate(_frames([_floor(5.0), _floor(5.0), _floor(5.0)]), H)
    use, info = sc.accept_update(a, big, single_heading=True)
    assert abs(use.pitch_deg - a.pitch_deg) < 1e-12 and info['recal_big'] and not info['replaced']


def test_single_heading_update_drops_an_object_that_sat_in_both_views():
    stored = sc.calibrate(_frames([_floor(0.0), _floor(0.0)]), H)       # real (multi-view) calibration
    now = _floor(1.5, 0.5)                                             # the mount tilted since ...
    sock = now.copy()
    for z in (3 * 8 + 1, 4 * 8 + 1, 3 * 8 + 2, 4 * 8 + 2):              # ... and a 12 mm sock lies in view of both still recordings
        sock[z] = now[z] * (1 - 12.0 / H)
    new = sc.calibrate(_frames([sock, sock]), H)
    use, info = sc.accept_update(stored, new, single_heading=True)
    assert info['replaced'] and all(use.ref_src[z] == 'stored' for z in (25, 33, 26, 34))   # the sock is not learned: the
    kept = np.isfinite(use.table)                                      # stored shape, moved by the tilt, is the reference there
    assert kept.sum() == 24 and np.nanmax(np.abs(use.table[kept] - now[kept]) * H / now[kept]) < 1.0


# ------------------------------------------------- fixes of r36
from oomwoo_near_field import zone_space as zs  # noqa: E402


def _turned(fr):
    """the views were taken at different headings (a turn in place, odometry): 90 deg apart."""
    fr['heading'] = fr['view'] * (math.pi / 2)
    return fr


def _obj(d, zones, mm, Hh=H):
    x = d.copy()
    x[zones] = d[zones] * (1 - mm / Hh)
    return x


def _run(det, depth, n, t0=0.0, fps=10.0):
    D = np.where(np.isfinite(depth), depth, 2000.0)
    r = None
    for i in range(n):
        r = det.process(t0 + i / fps, np.stack([D, np.full(64, np.nan)], 1), np.stack([np.full(64, 5.0), np.full(64, np.nan)], 1),
                        np.ones(64))
    return r


def _det(c, **kw):
    return zs.ZoneSpaceDetector(None, dict(zs.parse_spec('r36'), cold_s=0.0, **kw), calib=c)


OBJ = [25, 26, 33, 34]


def test_object_in_one_calibration_view_is_not_a_silent_hole():
    clean = _floor()
    c = sc.calibrate(_turned(_frames([clean, _obj(clean, OBJ, 12.0)])), H)
    assert c.accepted and all(np.isfinite(c.ref_table[z]) for z in OBJ)
    assert c.health != 'normal' or all(c.usable[z] for z in OBJ)    # restored from the clean view, or flagged
    for mm in (10.0, 12.0, 20.0):
        det = _det(c)
        _run(det, clean, 20)
        r = _run(det, _obj(clean, OBJ, mm), 20, t0=2.0)
        assert (r.stop and r.evidence) if mm >= 12.0 else (r.stop or r.caution), mm
    r = _run(_det(c), clean, 60)
    assert not r.stop and not r.caution


def test_object_in_every_view_is_judged_against_the_floor_plane():  # (robot still in front of it)
    clean = _floor()
    ov = _obj(clean, OBJ, 12.0)
    c = sc.calibrate(_frames([ov, ov]), H)
    assert all(np.isfinite(c.ref_table[z]) for z in OBJ)
    assert c.health != 'normal' and c.health_info['holes']
    r = _run(_det(c), ov, 20)
    assert r.stop and r.confidence == 'provisional'


def test_cable_in_one_view_does_not_blind_a_lane():
    clean = _floor()
    lane = [6 * 8, 6 * 8 + 1, 6 * 8 + 2]
    c = sc.calibrate(_turned(_frames([clean, _obj(clean, lane, 6.0)])), H)
    det = _det(c)
    _run(det, clean, 20)
    r = _run(det, _obj(clean, [6 * 8 + 1], 20.0), 10, t0=2.0)
    assert r.evidence
    fr = _turned(_frames([clean, clean]))                           # lane 6 near + mid never valid at calibration
    for z in (6 * 8, 6 * 8 + 1):
        fr['status'][:, z] = 0
    c2 = sc.calibrate(fr, H)
    assert c2.health != 'normal' and 6 in c2.health_info['lane_holes']


def test_calibrated_height_is_used_by_the_detector():
    fl = sc.plane_depth(math.radians(-2.0), 0.0, 0.0, 76.0)
    c = sc.calibrate(_turned(_frames([fl, fl])), 76.0)
    assert c.accepted
    det = _det(c)                                                   # the spec's H is the 67 mm default
    _run(det, fl, 20)
    r = _run(det, _obj(fl, [25], 12.0, Hh=76.0), 10, t0=2.0)
    assert abs(r.height_mm[25] - 12.0) < 0.5 and r.stop


def test_accept_update_compares_absolute_heights():
    a = sc.calibrate(_turned(_frames([_floor(), _floor()])), 67.0)
    f76 = sc.plane_depth(0.0, 0.0, 0.0, 76.0)
    b = sc.calibrate(_turned(_frames([f76, f76])), 76.0)
    use, info = sc.accept_update(a, b)
    assert abs(info['change'][2] - 9.0) < 0.6 and info['recal_big'] and not info['replaced']


def test_full_acceptance_needs_heading_evidence():
    still = sc.calibrate(_frames([_floor(), _floor()]), H)
    assert still.accepted and still.provenance['kind'] == 'still'
    use, info = sc.accept_update(None, still)
    assert use is None and not info['replaced']
    assert _run(_det(still), _floor(), 10).confidence == 'provisional'
    turned = sc.calibrate(_turned(_frames([_floor(), _floor()])), H)
    assert turned.provenance['kind'] == 'turned'
    use, info = sc.accept_update(None, turned)
    assert use is turned and info['replaced']
    assert _run(_det(turned), _floor(), 10).confidence == 'calibrated'
    use, info = sc.accept_update(turned, sc.calibrate(_frames([_floor(1.0), _floor(1.0)]), H))   # still views: provisional only
    assert info['reason'] == 'provisional_single_heading'


def test_accept_update_does_not_mutate_and_json_keeps_int_keys():
    stored = sc.calibrate(_turned(_frames([_floor(), _floor()])), H)
    sock = _obj(_floor(1.0), OBJ, 12.0)
    new = sc.calibrate(_frames([sock, sock]), H)
    s0, n0 = stored.to_json(), new.to_json()
    sc.accept_update(stored, new, single_heading=True)
    sc.accept_update(stored, sc.calibrate(_frames([_floor(5.0)] * 3), H), single_heading=True)
    assert stored.to_json() == s0 and new.to_json() == n0
    d = sc.Calib.from_json(new.to_json())
    assert d.dropped and all(isinstance(k, int) for k in d.dropped)


def test_height_at_its_bound_is_not_normal():                       # a sensor sits at +5.0 mm
    fl = _floor(0.0, 0.0, 8.0)
    c = sc.calibrate(_turned(_frames([fl, fl])), H)
    assert c.health != 'normal' and c.health_info['dH_at_bound']


def test_folded_state_survives_a_reboot():
    c = sc.calibrate(_turned(_frames([_floor(), _floor()])), H)
    det = _det(c)
    t = 0.0
    for step in range(5):                                           # the mount drifts 1 deg at a time to 4 deg, driving 0.2 m/s
        fl = sc.plane_depth(math.radians(step * 1.0), 0.0, 0.0, H)
        D = np.where(np.isfinite(fl), fl, 2000.0)
        for i in range(250):
            det.process(t, np.stack([D, np.full(64, np.nan)], 1), np.stack([np.full(64, 5.0), np.full(64, np.nan)], 1), np.ones(64),
                        pose=(0.2 * t, 0.0, 0.0))
            t += 0.1
    saved = det.export_calib(c)
    assert saved.fold_deg[0] > 3.0 and list(c.fold_deg) == [0.0, 0.0]
    r = _run(_det(sc.Calib.from_json(saved.to_json())), sc.plane_depth(math.radians(4.0), 0.0, 0.0, H), 30)
    assert r.state == 'ok' and not r.stop


def test_turned_views_may_sit_differently_on_carpet():             # real turn-in-place bench data
    # each time the robot is set down it sits 1-1.4 deg differently: a RIGID pose change of the whole view
    poses = [(-1.2, -4.45), (-2.5, -4.6), (-1.25, -4.55), (-1.15, -4.3)]
    views = [_floor(p, r) for p, r in poses]
    fr = _frames(views); fr['heading'] = fr['view'] * (math.pi / 2)
    c = sc.calibrate(fr, H)
    assert c.accepted and c.health == 'normal' and c.usable.sum() == 24 and abs(c.dH) < 0.5
    assert abs(c.pitch_deg - np.median([p for p, _ in poses])) < 0.15         # the table sits at the views' median pose
    still = _frames(views)                                          # the same views WITHOUT heading evidence: no seat change allowed
    assert not sc.calibrate(still, H).accepted
    # an object in one of the seated views is still a local residual: not learned
    views[1] = _obj(views[1], OBJ, 12.0)
    fr = _frames(views); fr['heading'] = fr['view'] * (math.pi / 2)
    c = sc.calibrate(fr, H)
    assert c.accepted and all(c.ref_src[z] == 'far_view' for z in OBJ)
    r = _run(_det(c), _obj(_floor(-1.2, -4.45), OBJ, 12.0), 20)
    assert r.stop and r.evidence
    fr = _frames([_floor(0.0), _floor(4.0)]); fr['heading'] = fr['view'] * (math.pi / 2)   # beyond view_pose_max_deg: refused
    assert not sc.calibrate(fr, H).accepted
