# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""flicker_gate.py: an isolated low obstacle point is not marked; a repeated one (same place, earlier frame within dt) is; tall
evidence is never gated; motion handled in the odom frame; off by default."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.core import NearFieldDetector  # noqa: E402
from oomwoo_near_field import flicker_gate as fg  # noqa: E402

E = np.zeros((0, 3))


def _o(x, y, h):
    return np.array([[x, y, h, h]])


def test_parse_spec():
    assert fg.parse_spec('') is None and fg.parse_spec('off') is None
    assert fg.parse_spec('on') == fg.DEFAULTS
    assert fg.parse_spec('h=0.012,dt=0.3,r=0.05') == {'h': 0.012, 'dt': 0.3, 'r': 0.05, 'k': 1.0}
    with pytest.raises(ValueError):
        fg.parse_spec('x=1')
    for bad in ('h=nan', 'r=-0.1', 'dt=inf', 'h=0', 'k=1.5', 'k=0'):
        with pytest.raises(ValueError):
            fg.parse_spec(bad)


def test_isolated_low_flicker_is_not_marked():
    d = fg.apply(NearFieldDetector(), 'on')
    P = (0.0, 0.0, 0.0)
    r = d._finish(_o(0.40, 0.0, 0.011), E, P, 0.0, {})
    assert not d.cells and r.floor['flicker_held'] == 1
    r = d._finish(np.zeros((0, 4)), E, P, 0.06, {})
    r = d._finish(_o(0.41, 0.01, 0.011), E, P, 0.50, {})         # same spot but 0.5 s later: still isolated
    assert not d.cells


def test_repeated_low_return_is_marked_and_tall_never_gated():
    d = fg.apply(NearFieldDetector(), 'on')
    P = (0.0, 0.0, 0.0)
    d._finish(_o(0.40, 0.0, 0.011), E, P, 0.00, {})
    r = d._finish(_o(0.40, 0.02, 0.012), E, P, 0.06, {})
    assert len(d.cells) == 1 and r.floor['flicker_held'] == 0
    d2 = fg.apply(NearFieldDetector(), 'on')
    d2._finish(_o(0.40, 0.0, 0.020), E, P, 0.0, {})
    assert len(d2.cells) == 1


def test_motion_uses_odom_frame_and_jump_or_rewind_resets():
    d = fg.apply(NearFieldDetector(), 'on')
    d._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 0.00, {})
    d._finish(_o(0.38, 0.0, 0.011), E, (0.02, 0.0, 0.0), 0.06, {})   # same odom point seen from 2 cm further on
    assert len(d.cells) == 1
    d2 = fg.apply(NearFieldDetector(), 'on')
    d2._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 0.00, {})
    d2._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.30, 0.0), 0.06, {})  # same base point, 30 cm to the side in odom: no support
    assert not d2.cells
    d3 = fg.apply(NearFieldDetector(), 'on')
    d3._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 1.00, {})
    d3._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 0.95, {})   # clock rewind: history dropped
    assert not d3.cells


def test_apply_off_is_identity():
    d = NearFieldDetector()
    f0 = d._finish
    assert fg.apply(d, '') is d and d._finish == f0
    fg.apply(d, 'on')
    assert d.flicker_gate == fg.DEFAULTS


def test_reset_clears_history_and_real_jump_resets():
    d = fg.apply(NearFieldDetector(), 'on')
    d._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 1.00, {})
    d.reset()
    r = d._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 1.06, {})
    assert not d.cells and r.floor['flicker_held'] == 1
    d2 = fg.apply(NearFieldDetector(), 'on')
    d2._finish(_o(0.40, 0.0, 0.011), E, (0.0, 0.0, 0.0), 0.00, {})
    j = d2.p.jump_dist + 0.1                                         # a real odometry jump
    d2._finish(_o(0.40 - j, 0.0, 0.011), E, (j, 0.0, 0.0), 0.06, {})   # same odom point, but across a jump: history dropped
    assert not d2.cells


def test_k2_needs_two_distinct_earlier_frames():
    d = fg.apply(NearFieldDetector(), 'k=2,dt=0.25')
    P = (0.0, 0.0, 0.0)
    d._finish(_o(0.40, 0.0, 0.011), E, P, 0.00, {})
    d._finish(_o(0.40, 0.0, 0.011), E, P, 0.07, {})
    assert not d.cells                                    # only one earlier frame so far
    d._finish(_o(0.40, 0.0, 0.011), E, P, 0.14, {})
    assert len(d.cells) == 1                              # two distinct earlier frames
    d2 = fg.apply(NearFieldDetector(), 'k=2,dt=0.25')
    d2._finish(np.vstack([_o(0.40, 0.0, 0.011), _o(0.41, 0.0, 0.011)]), E, P, 0.00, {})   # two points, ONE frame
    d2._finish(_o(0.40, 0.0, 0.011), E, P, 0.07, {})
    assert not d2.cells
