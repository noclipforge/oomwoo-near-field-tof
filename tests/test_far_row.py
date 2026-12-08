# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""far_row.py: shallow-ray obstacles below the stricter height are dropped, steep-ray ones and tall ones kept; off by default."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.core import NearFieldDetector, make_mount  # noqa: E402
from oomwoo_near_field import far_row as fr  # noqa: E402


def _pt(T, el_deg, rng, h):
    u = np.array([math.cos(math.radians(el_deg)), 0.0, math.sin(math.radians(el_deg))])
    pb = T[:3, :3] @ (rng * u) + T[:3, 3]
    return np.array([pb[0], pb[1], pb[2], h])


def test_parse_spec():
    assert fr.parse_spec('') is None and fr.parse_spec('off') is None
    assert fr.parse_spec('on') == fr.DEFAULTS
    assert fr.parse_spec('h=0.025,el=-14') == {'h': 0.025, 'el': -14.0}
    with pytest.raises(ValueError):
        fr.parse_spec('x=1')


def test_shallow_low_mark_is_remembered_but_cannot_drive_a_stop_until_a_steep_ray_confirms():
    T = make_mount((0.1745, 0.0, 0.063), (0.0, 0.0, 0.0))
    d = fr.apply(NearFieldDetector(T_base_sensor=T), 'h=0.020,el=-16')
    shallow = _pt(T, -11.25, 0.30, 0.012)
    res = d._finish(np.array([shallow, shallow]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.0, {})
    res = d._finish(np.array([shallow, shallow]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.1, {})
    assert len(d.cells) >= 1 and res.nearest is None            # in memory (rug logic can use it), not a stop
    d2 = fr.apply(NearFieldDetector(T_base_sensor=T), {'h': 0.020, 'el': 90.0})   # el=90: every ray counts as steep
    d2._finish(np.array([shallow, shallow]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.0, {})
    res2 = d2._finish(np.array([shallow, shallow]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.1, {})
    assert res2.nearest is not None


def test_old_tall_spike_does_not_license_a_cell_for_ever_and_jump_resets():
    T = make_mount((0.1745, 0.0, 0.063), (0.0, 0.0, 0.0))
    d = fr.apply(NearFieldDetector(T_base_sensor=T), 'h=0.020,el=-16')
    tall = _pt(T, -11.25, 0.30, 0.030)
    low = _pt(T, -11.25, 0.30, 0.012)
    d._finish(np.array([tall, tall]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.0, {})
    r = d._finish(np.array([low, low]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 1.0, {})
    assert r.nearest is not None                                  # tall return 1 s ago: still confirmed
    for i in range(2, 9):                                         # only shallow-low hits keep the cell alive for 8 s
        r = d._finish(np.array([low, low]), np.zeros((0, 3)), (0.0, 0.0, 0.0), float(i), {})
    assert r.nearest is None                                      # the tall confirmation expired with the ttl (4 s)
    d2 = fr.apply(NearFieldDetector(T_base_sensor=T), 'h=0.020,el=-16')
    d2._finish(np.array([tall, tall]), np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.0, {})
    r2 = d2._finish(np.array([low, low]), np.zeros((0, 3)), (5.0, 0.0, 0.0), 0.1, {})   # odometry jump
    assert r2.nearest is None


def test_apply_off_is_identity():
    d = NearFieldDetector()
    f0 = d._finish
    assert fr.apply(d, '') is d and d._finish == f0
    fr.apply(d, 'on')
    assert d.far_row == fr.DEFAULTS
