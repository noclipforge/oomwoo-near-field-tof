# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""zone_aware.py: fit-exclusion by position, same-zone persistence (grazing rows, status-12 flags), history breaks, yaw compensation,
off by default."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.core import NearFieldDetector  # noqa: E402
from oomwoo_near_field import zone_aware as za  # noqa: E402


def test_parse_spec():
    assert za.parse_spec('') is None
    assert za.parse_spec('on') == za.DEFAULTS
    assert za.parse_spec('zp=3') == dict(za.DEFAULTS, fitx=0.0, zp=3.0, zp12=0.0)
    for bad in ('x=1', 'zp=-1', 'zp=1.5', 'fitx=2', 'zp_h=0', 'gap=0'):
        with pytest.raises(ValueError):
            za.parse_spec(bad)


def _cloud(d, zone=5, el_deg=-11.0):
    """64 rows in the sensor frame: one ray in `zone` at range d, everything else NaN."""
    P = np.full((64, 3), np.nan)
    el = np.radians(el_deg)
    P[zone] = [d * np.cos(el), 0.0, d * np.sin(el)]
    return P


def test_zp_drops_a_lone_far_row_spike_and_keeps_a_persistent_one():
    d = za.apply(NearFieldDetector(), 'zp=2')
    st = d._zone_aware_state
    near = 0.10                                     # far shorter than the floor along that ray: stands well above the plane
    d.process(_cloud(near), None, 0.0)
    assert st['dropped'] == 1                       # first sighting: no history
    d.process(_cloud(near), None, 0.07)
    d.process(_cloud(near), None, 0.14)
    assert st['dropped'] == 2                       # third consecutive frame in the same zone passes
    d.process(_cloud(np.nan), None, 0.21)
    d.process(_cloud(near), None, 0.28)
    assert st['dropped'] == 3                       # a gap in the zone resets it


def test_history_restarts_after_a_time_gap_rewind_or_odometry_jump():
    cases = [((0.0, 0.07, 1.0), None), ((0.0, 0.07, 0.07), None),
             ((0.0, 0.07, 0.14), [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])]
    for times, poses in cases:
        d = za.apply(NearFieldDetector(), 'zp=2')
        for i, t in enumerate(times):
            d.process(_cloud(0.10), None if poses is None else poses[i], t)
        assert d._zone_aware_state['dropped'] == 3


def test_fitx_excludes_flagged_points_by_position():
    d = za.apply(NearFieldDetector(), 'fitx=1')
    P = np.full((64, 3), np.nan)
    for i in range(12):
        el = np.radians(-30.0)
        r = 0.13 + 0.002 * i
        P[i] = [r * np.cos(el), 0.01 * i - 0.06, r * np.sin(el)]
    ex = np.zeros(64, bool); ex[3] = True
    d.process(P, None, 0.0, None, fit_exclude=ex)
    assert d._zone_aware_state['ex_pb'].shape == (1, 3) and d._zone_aware_state['mis'] == 0
    with pytest.raises(ValueError):
        d.process(P, None, 0.1, None, fit_exclude=np.zeros(5, bool))


def test_zp12_drops_a_lone_status12_spike_in_a_steep_row():
    d = za.apply(NearFieldDetector(), 'zp12=2')
    P = _cloud(0.08, zone=3, el_deg=-26.0)
    ex = np.zeros(64, bool); ex[3] = True
    d.process(P, None, 0.0, None, fit_exclude=ex)
    assert d._zone_aware_state['dropped12'] == 1
    d.process(P, None, 0.07, None, fit_exclude=np.zeros(64, bool))   # high again, not flagged: history only
    d.process(P, None, 0.14, None, fit_exclude=ex)
    assert d._zone_aware_state['dropped12'] == 1               # persisted 2 earlier frames -> kept
    d.process(P, None, 0.21, None)                              # flags missing this frame: status-12 history restarts
    d.process(P, None, 0.28, None, fit_exclude=ex)
    assert d._zone_aware_state['dropped12'] == 2


def test_yaw_compensated_persistence_follows_an_object_across_zones_and_wraps():
    az = np.zeros(64); el = np.zeros(64)
    for i in range(64):
        az[i] = np.radians(-26.25 + 7.5 * (i // 8)); el[i] = np.radians([-26.3, -18.8, -11.2, -3.7, 3.7, 11.2, 18.8, 26.3][i % 8])

    def cloud(h):
        P = np.full((64, 3), np.nan); i = h * 8 + 2; r = 0.10
        P[i] = [r * np.cos(el[i]) * np.cos(az[i]), r * np.cos(el[i]) * np.sin(az[i]), r * np.sin(el[i])]
        return P
    step = np.radians(7.5)
    for yaw0 in (0.0, np.pi - step):                # the second run crosses +pi -> -pi
        d = za.apply(NearFieldDetector(), 'zp=2', zone_az=az, zone_el=el)
        for k, h in enumerate((6, 5, 4)):           # robot yaws +1 zone per frame: the object moves to lower azimuth (lower h)
            yaw = (yaw0 + k * step + np.pi) % (2 * np.pi) - np.pi
            d.process(cloud(h), (0.0, 0.0, yaw), 0.07 * (k + 1))
        assert d._zone_aware_state['dropped'] == 2  # third sighting kept: the history followed it across zones
    d2 = za.apply(NearFieldDetector(), 'zp=2')      # without zone directions every sighting is in a new zone
    for k, h in enumerate((6, 5, 4)):
        d2.process(cloud(h), (0.0, 0.0, k * step), 0.07 * (k + 1))
    assert d2._zone_aware_state['dropped'] == 3


def test_off_is_identity():
    d = NearFieldDetector()
    p0 = d.process
    assert za.apply(d, '') is d and d.process == p0
