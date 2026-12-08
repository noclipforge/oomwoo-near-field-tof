# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Neutral node items stream guard, summary diagnostics, read-only detector views.  No ROS needed."""
import math
import os

import numpy as np

from oomwoo_near_field import synth
from oomwoo_near_field.core import NearFieldDetector, Params, make_mount
from oomwoo_near_field.nodeutil import StreamGuard, build_diag
from oomwoo_near_field.synth import scan

MOUNT = make_mount(synth.MOUNT)
HERE = os.path.dirname(os.path.abspath(__file__))


def test_guard_accepts_the_latched_frame_and_counts():
    g = StreamGuard()
    g.latch('tof_front_link')
    assert [g.check('tof_front_link', t) for t in (1.0, 1.07, 1.13)] == ['ok'] * 3
    assert g.n_ok == 3 and g.n_bad_frame == 0 and g.n_time_back == 0


def test_guard_drops_a_foreign_frame_without_touching_the_clock():
    g = StreamGuard()
    g.latch('tof_front_link')
    g.check('tof_front_link', 5.0)
    assert g.check('tof_rear_link', 1.0) == 'bad_frame'         # a stamp from the other sensor must not look like time going back
    assert g.last_t == 5.0 and g.n_bad_frame == 1 and g.n_ok == 1
    assert g.check('tof_front_link', 5.07) == 'ok'


def test_guard_flags_time_going_backwards_once_and_rebases():
    g = StreamGuard()
    g.latch('f')
    for t in (10.0, 10.07, 10.14):
        assert g.check('f', t) == 'ok'
    assert g.check('f', 10.14 - 0.01) == 'ok'                    # tiny reordering is tolerated
    assert g.check('f', 2.0) == 'time_back'                      # sim restart / bag loop
    assert g.check('f', 2.07) == 'ok' and g.n_time_back == 1     # the new stamp is the reference


def test_unlatched_guard_accepts_any_frame():
    g = StreamGuard()
    assert g.check('anything', 1.0) == 'ok'


def _det_after(n=30, att=(0.0, 0.0), **kw):
    d = NearFieldDetector(Params(**kw), MOUNT)
    rng = np.random.default_rng(80)
    r = None
    for i in range(n):
        pts, _ = scan(0.0, 0.0, 0.0, [], rng=rng)
        r = d.process(pts, (0.0, 0.0, 0.0), i / 15., att)
    return d, r


def test_detector_views_match_published_floor_info():
    d, r = _det_after()
    assert round(1000 * d.thr_raise(), 2) == r.floor['thr_raise_mm']
    assert d.rough_sigma() == d._sig_f and len(d.slope_off_deg()) == 2
    d0, r0 = _det_after(rough_adapt=False, att_adapt=False)
    assert d0.thr_raise() == 0.0 and d0.slope_off_deg() == (0.0, 0.0)


def test_views_do_not_change_results():
    """Reading the views between frames must not perturb the detector (bit-identical outputs)."""
    rng = np.random.default_rng(81)
    frames = [scan(i * 0.01, 0.0, 0.0, [], rng=rng)[0] for i in range(25)]
    a, b = NearFieldDetector(Params(), MOUNT), NearFieldDetector(Params(), MOUNT)
    for i, pts in enumerate(frames):
        ra = a.process(pts, (i * 0.01, 0.0, 0.0), i / 15., (0.0, 0.0))
        b.rough_sigma(), b.thr_raise(), b.slope_off_deg()
        rb = b.process(pts, (i * 0.01, 0.0, 0.0), i / 15., (0.0, 0.0))
        assert ra.floor == rb.floor and np.array_equal(ra.cells, rb.cells)


def test_build_diag_fields():
    d, _ = _det_after()
    g = StreamGuard()
    g.latch('f')
    g.check('f', 1.0)
    out = build_diag(d, g, 0.0123456, True, True)
    assert set(out) == {'floor_rough_mm', 'thr_raise_mm', 'slope_off_deg', 'imu_age_s', 'imu_used', 'memory_active',
                        'n_frames', 'n_dropped_frame_id', 'n_time_resets', 'core_params_sha256'}
    assert out['imu_age_s'] == 0.0123 and out['imu_used'] is True and out['n_frames'] == 1
    assert out['floor_rough_mm'] >= 0 and all(math.isfinite(v) for v in out['slope_off_deg'])
    assert build_diag(d, g, None, False, False)['imu_age_s'] is None
    import json
    json.dumps(out)                                              # must be publishable as JSON


def test_node_wires_guard_and_diag():
    src = open(os.path.join(HERE, '..', 'oomwoo_near_field', 'node.py'), encoding='utf-8').read()
    assert 'StreamGuard' in src and 'guard.latch' in src and "'bad_frame'" in src and "'time_back'" in src
    assert 'self.det.reset()' in src and 'build_diag(' in src and "'diag'" in src
