"""oomwoo_near_field.robust_floor: opt-in robust floor / attitude self-calibration.  Host-only, synthetic, fixed seeds."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.core import NearFieldDetector, Params, make_mount  # noqa: E402
from oomwoo_near_field.robust_floor import RobustFloorDetector, RobustSpec, parse_spec, slope_estimate  # noqa: E402
from oomwoo_near_field.zone_model import ZoneFloorModel  # noqa: E402

SPEC = 'closest,n=5,layout=two,sigma=0.005'
HS = 0.076
DT = 1 / 15.0


def mount():
    return make_mount((0.1745, 0.0, HS - 0.013), (0.0, 0.0, 0.0))


def floor_cloud(seed):
    T = mount()
    zm = ZoneFloorModel(mode='closest', n=5, layout='two')
    R = zm.expected_ranges(T, np.array([-0.013, 0.0, 0.0]))
    rng = np.random.default_rng(seed)
    pts = (R + rng.normal(0, 0.0005, len(R)))[:, None] * zm.cen
    return np.where(np.isfinite(R)[:, None], pts, np.nan)


def test_spec_parsing():
    assert parse_spec('') is None and parse_spec('off') is None and parse_spec('0') is None
    assert parse_spec('slow').mode == 'slow' and parse_spec('on').gain() == 0.04 and parse_spec('fast').gain() == 0.7
    s = parse_spec('fast,holdoff=0.4,gate_hits=3,distinct=1,max_deg=2')
    assert s.mode == 'fast' and s.holdoff == 0.4 and s.gate_hits == 3 and s.distinct == 1 and s.max_deg == 2
    with pytest.raises(ValueError):
        parse_spec('nope=1')


def test_not_a_params_field_and_default_off_in_node():
    names = [f.name for f in __import__('dataclasses').fields(Params)]
    assert not any('robust' in n for n in names)
    src = open(os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'oomwoo_near_field', 'node.py'), encoding='utf-8').read()
    assert "os.environ.get('OOMWOO_ROBUST_FLOOR', '')" in src


def test_slope_estimate_recovers_tilt_and_rejects_outliers():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.1, 0.6, 80)
    y = rng.uniform(-0.45, 0.45, 80)
    r = 0.01 * x - 0.008 * y + rng.normal(0, 0.001, 80)
    r[:6] += 0.05                                           # a tall object in six zones
    th = slope_estimate(x, y, r, np.ones(80), 1.0, 0.006)
    assert abs(th[1] - 0.01) < 0.003 and abs(th[2] + 0.008) < 0.003
    assert slope_estimate(x[:5], y[:5], r[:5], np.ones(5), 1.0, 0.006) is None


def test_self_calibration_removes_a_fixed_imu_offset():
    err = np.radians([0.0, 1.5])                            # IMU roll error 1.5 deg on a level floor
    stock = NearFieldDetector(Params(att_adapt=False, rough_adapt=False), mount(), zone_model=SPEC)
    rob = RobustFloorDetector(Params(att_adapt=False, rough_adapt=False), mount(), zone_model=SPEC, robust='slow')
    n_s = n_r = 0
    for i in range(120):
        pts = floor_cloud(i)
        a = stock.process(pts, (0.0, 0.0, 0.0), i * DT, tuple(err))
        b = rob.process(pts, (0.0, 0.0, 0.0), i * DT, tuple(err))
        if i >= 90:
            n_s += len(a.obstacle_live)
            n_r += len(b.obstacle_live)
    assert n_s > 20 and n_r < n_s / 4
    assert abs(math.degrees(math.atan(-rob._off[1])) - 1.5) < 0.4 or abs(math.degrees(math.atan(rob._off[1])) - 1.5) < 0.4
    rob.reset()
    assert not rob._off.any()


def test_default_detector_unchanged_by_disabled_subclass():
    a = NearFieldDetector(Params(att_adapt=False, rough_adapt=False), mount(), zone_model=SPEC)
    b = RobustFloorDetector(Params(att_adapt=False, rough_adapt=False), mount(), zone_model=SPEC, robust=None)
    for i in range(30):
        pts = floor_cloud(i)
        ra = a.process(pts, (0.0, 0.0, 0.0), i * DT, (0.003, -0.002))
        rb = b.process(pts, (0.0, 0.0, 0.0), i * DT, (0.003, -0.002))
        assert np.allclose(ra.plane if hasattr(ra, 'plane') else a.plane, b.plane) and len(ra.obstacle_live) == len(rb.obstacle_live)


def test_distinct_frames_support():
    """core.py sums the hit counters of all cells within support_radius: two neighbouring cells marked in ONE frame confirm each other and live for
    ttl.  With distinct=1 the same single frame does not confirm; a second frame does."""
    pose = (0.0, 0.0, 0.0)
    live = np.array([[0.40, 0.00, -0.0, 0.012], [0.44, 0.00, 0.0, 0.012]])
    for spec, expect_first in (('mode=none', True), ('mode=none,distinct=1', False)):
        d = RobustFloorDetector(Params(att_adapt=False, rough_adapt=False), mount(), zone_model=None, robust=spec)
        d._update_memory(live, np.zeros((0, 2)), pose, 0.0)
        assert len(d._export(pose)) > 0 if expect_first else len(d._export(pose)) == 0
        d._update_memory(live[:1], np.zeros((0, 2)), pose, DT)
        assert len(d._export(pose)) > 0
