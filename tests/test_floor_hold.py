# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""floor_hold.py: on an insufficient-support fit failure the plane is kept and the unstable hold not renewed, only within the time,
attitude and travel bounds; out-of-bounds fits and missing IMU/pose fall back to the core behaviour; off by default."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.core import NearFieldDetector  # noqa: E402
from oomwoo_near_field import floor_hold as fh  # noqa: E402


def _det(spec='on'):
    d = fh.apply(NearFieldDetector(), spec)
    d.plane = np.array([-0.020, 0.0, 0.0])        # pretend a fitted floor 7 mm below the prior
    return d


def _step(d, t, pose=(0.0, 0.0, 0.0), att=(0.0, 0.0), good=False, reason='too few inliers', path=None):
    """Drive the wrapped state the way process() would, then call _blend for one frame."""
    st = d._floor_hold_state
    st['pose'], st['att'] = pose, att
    if path is not None:
        st['path'] = path
    d._t = t
    info = {'reason': '' if good else reason}
    d._blend(d.plane.copy() if good else None, info)
    return info


def test_parse_spec():
    assert fh.parse_spec('') is None and fh.parse_spec('off') is None
    assert fh.parse_spec('on') == fh.DEFAULTS
    assert fh.parse_spec('s=0.4,att=0.2,travel=0.05,yaw=5') == dict(fh.DEFAULTS, s=0.4, att=0.2, travel=0.05, yaw=5.0)
    assert fh.parse_spec('tol=3,still=5,imu=1')['tol'] == 3.0
    for bad in ('x=1', 's=0', 'att=nan', 'travel=-1', 'imu=2', 'tol=-1'):
        with pytest.raises(ValueError):
            fh.parse_spec(bad)


def test_hold_keeps_plane_and_does_not_renew_unstable():
    d = _det()
    _step(d, 0.0, good=True)
    info = _step(d, 0.4)
    assert info.get('floor_held') and d._unstable_until < 0.4
    assert d.plane[0] == pytest.approx(-0.020)


def test_hold_expires_after_s_and_core_behaviour_resumes():
    d = _det()
    _step(d, 0.0, good=True)
    info = _step(d, 0.7)
    assert not info.get('floor_held') and d._unstable_until > 0.7
    assert d.plane[0] > -0.020                    # relaxed toward the prior


@pytest.mark.parametrize('kw', [dict(att=(math.radians(0.5), 0.0)), dict(att=None), dict(path=0.2), dict(pose=None),
                                dict(reason='fit out of bounds')])
def test_guards_fall_back_to_core(kw):
    d = _det()
    _step(d, 0.0, good=True)
    info = _step(d, 0.3, **kw)
    assert not info.get('floor_held') and d._unstable_until > 0.3


def test_no_good_fit_yet_or_reset_means_no_hold():
    d = _det()
    assert not _step(d, 0.1).get('floor_held')
    d2 = _det()
    _step(d2, 0.0, good=True)
    d2.reset()
    d2.plane = np.array([-0.020, 0.0, 0.0])
    assert not _step(d2, 0.2).get('floor_held')


def test_apply_off_is_identity_and_process_runs():
    d = NearFieldDetector()
    b0 = d._blend
    assert fh.apply(d, '') is d and d._blend == b0
    fh.apply(d, 'on')
    r = d.process(np.zeros((0, 3)), (0.0, 0.0, 0.0), 0.0, (0.0, 0.0))
    assert r is not None and d.floor_hold == fh.DEFAULTS


def test_rejected_fallback_disarms_until_a_new_accepted_fit():
    d = _det()
    _step(d, 0.0, good=True)
    assert not _step(d, 0.1, reason='fit out of bounds').get('floor_held')     # plane relaxed, anchor cleared
    assert not _step(d, 0.2).get('floor_held')                                  # would have re-entered before the fix
    _step(d, 0.3, good=True)
    assert _step(d, 0.4).get('floor_held')
    _step(d, 0.5, good=True)
    assert not _step(d, 0.6, att=None).get('floor_held')                        # guard violation disarms too
    assert not _step(d, 0.7).get('floor_held')


def test_process_tracks_path_and_turn_and_rejects_nonfinite():
    class Stub:                                   # process() without a floor fit, so the anchor is not cleared in between
        _t, plane = 0.0, np.zeros(3)

        def _blend(self, th, info, direct=False):
            return None

        def process(self, *a):
            return None

        def reset(self):
            return None
    d = fh.apply(Stub(), 'on')
    st = d._floor_hold_state
    d.process(None, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0))
    d.process(None, (0.03, 0.04, 0.3), 0.1, (0.0, 0.0))
    assert st['path'] == pytest.approx(0.05) and st['turn'] == pytest.approx(0.3)
    d.process(None, (0.0, 0.0, 0.0), 0.2, (float('nan'), 0.0))
    assert st['att'] is None and st['good'] is None


def test_clean_anchor_ignores_pulled_fits_and_holds_the_clean_plane():
    d = _det('tol=3')
    _step(d, 0.0, good=True)                                  # clean anchor at c = -20 mm (first fit = reference)
    d.plane = np.array([-0.012, 0.0, 0.0])                    # an accepted fit pulled up 8 mm by an object
    _step(d, 0.1, good=True)
    info = _step(d, 0.3)
    assert info.get('floor_held') and d.plane[0] == pytest.approx(-0.020)
    assert not _step(d, 0.6).get('floor_held')                # the clean anchor (t=0) aged out; pulled fits did not refresh it


def test_clean_reference_reacquires_after_a_real_floor_change():
    d = _det('tol=3,reacq=0.5')
    _step(d, 0.0, good=True)
    d.plane = np.array([-0.010, 0.0, 0.0])                    # a real 10 mm floor change (rug) that persists
    for t in (0.1, 0.3, 0.5, 0.7):
        _step(d, t, good=True)                                # consistent, no gaps > 0.5 s
    assert d._floor_hold_state['ref'] == pytest.approx(-0.010)
    assert _step(d, 0.8).get('floor_held')


def test_still_extends_the_hold_only_while_stationary():
    d = _det('still=3')
    _step(d, 0.0, good=True)
    assert _step(d, 2.0).get('floor_held')
    d2 = _det('still=3')
    _step(d2, 0.0, good=True)
    assert not _step(d2, 2.0, path=0.05).get('floor_held')


def test_imu_rederives_slopes_while_holding():
    d = _det('imu=1,att=1.0')
    _step(d, 0.0, good=True)
    d._att = (math.radians(0.5), 0.0)                       # the core's attitude for this frame (process() sets it)
    info = _step(d, 0.2, att=(math.radians(0.5), 0.0))
    assert info.get('floor_held') and d.plane[1] == pytest.approx(math.tan(math.radians(0.5) - math.radians(d.p.att_pitch_offset_deg)) + d._off[0])


def test_reacquire_needs_consistent_gapless_candidates_and_no_fallback():
    d = _det('tol=3,reacq=0.5')
    _step(d, 0.0, good=True)                                  # reference -20 mm
    d.plane = np.array([-0.012, 0.0, 0.0])
    _step(d, 0.1, good=True)                                  # candidate starts
    _step(d, 0.2, reason='fit out of bounds')                 # fallback breaks the candidate
    _step(d, 0.9, good=True)
    assert d._floor_hold_state['ref'] == pytest.approx(-0.020)
    d.plane = np.array([-0.005, 0.0, 0.0])                    # inconsistent with the candidate -> restarts
    _step(d, 1.0, good=True)
    assert d._floor_hold_state['ref'] == pytest.approx(-0.020)


def test_imu_option_ignored_without_attitude_use():
    d = _det('imu=1,att=1.0')
    d.p.use_attitude = False
    d._att = (math.radians(0.5), 0.0)
    _step(d, 0.0, good=True)
    info = _step(d, 0.2, att=(math.radians(0.5), 0.0))
    assert info.get('floor_held') and d.plane[1] == 0.0
