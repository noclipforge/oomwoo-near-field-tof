"""oomwoo_near_field.cord_stage: the opt-in soft 'suspect_cord' stage next to the unchanged detector.  Host-only, synthetic, fixed seeds."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field.core import NearFieldDetector, Params, make_mount  # noqa: E402
from oomwoo_near_field.cord_stage import CordStage, DEFAULT_THR, parse_spec  # noqa: E402
from oomwoo_near_field.zone_model import ZoneFloorModel  # noqa: E402

SPEC = 'closest,n=5,layout=two,sigma=0.005'
HS = 0.076                      # mount height above the floor
DT = 1 / 15.0
V = 0.2


def mount():
    return make_mount((0.1745, 0.0, HS - 0.013), (0.0, 0.0, 0.0))


class Scene:
    """Two-board closest-return zone cloud over a flat floor with an optional straight cord across the path (analytic, in the detector's own
    zone model geometry: a zone whose reported floor point lies on the cord sees it at the cord height).  Truth-free for the stage."""
    def __init__(self, cord_x=None, hc=0.008, width=0.02, sigma=0.0005, seed=1):
        self.T = mount()
        self.zm = ZoneFloorModel(mode='closest', n=5, layout='two')
        self.plane = np.array([-0.013, 0.0, 0.0])
        self.R = self.zm.expected_ranges(self.T, self.plane)
        eff = self.zm.effective_dirs(self.T, self.plane)
        self.P_s = self.zm.orig + eff * self.R[:, None]              # reported floor point of each zone, sensor frame
        self.P_b = self.P_s @ self.T[:3, :3].T + self.T[:3, 3]       # base frame
        self.cen = self.zm.cen
        self.orig = self.zm.orig
        self.cord_x, self.hc, self.width = cord_x, hc, width
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma
        self.off = self.rng.normal(0, 0.0005, len(self.R))

    def cloud(self, x):
        r = self.R.copy()
        if self.cord_x is not None:
            wx = x + self.P_b[:, 0]
            on = np.abs(wx - self.cord_x) < self.width / 2
            hs = HS                                                     # sensor height over the floor
            r = np.where(on, r * (hs - self.hc) / hs, r)
        r = r + self.rng.normal(0, self.sigma, len(r)) + self.off
        pts = r[:, None] * self.cen                          # adapter contract: r * zone-centre direction from the common origin
        return np.where(np.isfinite(self.R)[:, None], pts, np.nan)


def run(scene, spec, n=130, x0=0.0, stop=False, pose_none=False):
    det = NearFieldDetector(Params(), mount(), zone_model=SPEC)
    st = CordStage(det, parse_spec(spec))
    outs, hard = [], []
    for i in range(n):
        x = x0 + V * DT * i
        pts = scene.cloud(x)
        t = i * DT
        pose = None if pose_none else (x, 0.0, 0.0)
        res = det.process(pts, pose, t, None)
        hard.append(None if res.nearest is None else res.nearest['clearance_m'])
        outs.append(st.update(pts, pose, t, fit_ok=bool(res.floor.get('ok'))))
    return det, st, outs, hard


def test_spec_parsing():
    assert parse_spec('') is None and parse_spec('0') is None and parse_spec('off') is None and parse_spec(None) is None
    d = parse_spec('1')
    assert d['thr'] == DEFAULT_THR and d['stop'] is False
    d = parse_spec('thr=9,stop=1,offset_cal=1,row_fit=linear,kinds=cord,latch=2')
    assert d['thr'] == 9 and d['stop'] is True and d['cfg'] == {'offset_cal': True, 'row_fit': 'linear'} and d['kinds'] == 'cord' and d['latch'] == 2
    assert parse_spec('rows=2-3')['rows'] == (2, 3) and parse_spec('rows=3')['rows'] == (3, 3) and parse_spec('1')['rows'] == (0, 7)
    with pytest.raises(ValueError):
        parse_spec('rows=3-9')
    with pytest.raises(ValueError):
        parse_spec('nope=1')
    with pytest.raises(ValueError):
        parse_spec('row_fit=quadratic')


def test_default_off_node_has_no_stage():
    """The node builds a stage only when the spec parses; the default env value is disabled and nothing is imported at module load."""
    src = open(os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'oomwoo_near_field', 'node.py'), encoding='utf-8').read()
    assert "os.environ.get('OOMWOO_CORD_SEARCH', '')" in src
    assert 'cord_search' not in [f.name for f in __import__('dataclasses').fields(Params)]      # not a Params field: pinned hashes unchanged


def test_clear_floor_no_hit_and_hard_output_untouched():
    sc = Scene(None, seed=3)
    det, st, outs, hard = run(sc, 'thr=15')
    assert all(o['hit'] is None for o in outs)
    assert outs[-1]['state'] == 'ready'
    # the hard detector ran identically without a stage on the same cloud stream (the stage is a pure observer)
    det2 = NearFieldDetector(Params(), mount(), zone_model=SPEC)
    sc2 = Scene(None, seed=3)
    hard2 = []
    for i in range(130):
        res = det2.process(sc2.cloud(V * DT * i), (V * DT * i, 0.0, 0.0), i * DT, None)
        hard2.append(None if res.nearest is None else res.nearest['clearance_m'])
    assert hard == hard2


def test_cord_flagged_soft_with_position_and_class_while_hard_output_unchanged():
    sc = Scene(cord_x=1.4, hc=0.008, seed=4)
    det, st, outs, hard = run(sc, 'thr=15', n=150)
    hits = [(i, o['hit']) for i, o in enumerate(outs) if o['hit'] is not None]
    assert hits, 'the 8 mm cord is never flagged'
    i0, h0 = hits[0]
    x_robot = V * DT * i0
    assert h0['kind'] in ('cord', 'step', 'bar', 'unknown')
    assert abs(h0['wx'] - 1.4) < 0.15 and abs(h0['wy']) < 0.45          # located at the cord
    assert 1.4 - (x_robot + 0.1745) > 0.15                               # flagged before the cord is inside the blind range
    assert h0['bearing_deg'] == pytest.approx(math.degrees(math.atan2(h0['y'], h0['x'])), abs=1.0)
    # the soft stage did not create a hard stop: with stop off the stage output has no merged nearest
    assert all(o['soft_nearest'] is None for o in outs)


def test_stop_flag_merges_latched_soft_hit_into_clearance():
    sc = Scene(cord_x=1.4, hc=0.008, seed=4)
    det, st, outs, hard = run(sc, 'thr=15,stop=1', n=150)
    sn = [o['soft_nearest'] for o in outs if o['soft_nearest'] is not None]
    assert sn and all(s['soft'] is True for s in sn)
    cl = [s['clearance_m'] for s in sn]
    assert cl[-1] < cl[0]                                                  # latched: the clearance shrinks as the robot approaches
    st2 = CordStage(det, parse_spec('thr=15,stop=1,kinds=cord'))
    st2.latched = (0.0, dict(sn[0], kind='step', wx=1.0, wy=0.0, x=0.5, y=0.0, n_points=10, height_mm=5.0))
    o = st2._with_latch({}, (0.0, 0.0, 0.0), 0.1)
    assert o['soft_nearest'] is None                                       # kinds=cord does not stop on a step


def test_no_pose_skips_and_reset_clears():
    sc = Scene(cord_x=1.4, seed=5)
    det, st, outs, hard = run(sc, 'thr=15', n=40, pose_none=True)
    assert all(o['skipped'] == 'no_pose' and o['hit'] is None for o in outs)
    st.latched = (0.0, {'wx': 1.0, 'wy': 0.0})
    st.reset()
    assert st.latched is None and st.cs.state == 'calibrating' and st.n_frames == 0


def test_thin_cloud_without_zone_model_indexes_zones():
    """Stage works on a plain thin merged cloud (no zone model): zone grid is recovered from the ray directions."""
    from oomwoo_near_field import synth
    det = NearFieldDetector(Params(), make_mount(synth.MOUNT, (0, 0, 0)))
    st = CordStage(det, parse_spec('1'))
    pts, _ = synth.scan(0.0, 0.0, 0.0, [])
    res = det.process(pts, (0.0, 0.0, 0.0), 0.0, None)
    xy, hh = st._zones(pts)
    assert xy.shape == (8, 16, 2) and hh.shape == (8, 16)
    ok = np.isfinite(hh)
    assert ok.sum() >= 16
    assert np.nanmax(np.abs(hh)) < 0.01          # flat floor: heights over the fitted plane are ~0
