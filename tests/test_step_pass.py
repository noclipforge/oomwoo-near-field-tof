"""oomwoo_near_field.step_pass: opt-in climbable-step pass.  Host-only, synthetic, fixed seeds (behaviour is)."""
import dataclasses
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field'))
from oomwoo_near_field import synth  # noqa: E402
from oomwoo_near_field.core import NearFieldDetector, Params, make_mount  # noqa: E402
from oomwoo_near_field.robust_floor import RobustFloorDetector  # noqa: E402
from oomwoo_near_field.step_pass import StepPassDetector, StepSpec, _bands, make_step_class, parse_spec  # noqa: E402
from oomwoo_near_field.synth import Box, scan  # noqa: E402

MOUNT = make_mount(synth.MOUNT)


def drive(d, objects, xs, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i, x in enumerate(xs):
        pts, _ = scan(x, 0.0, 0.0, objects, rng=rng)
        out.append(d.process(pts, (x, 0.0, 0.0), i / 15.0))
    return out


def test_spec_parsing():
    assert parse_spec('') is None and parse_spec('off') is None and parse_spec('0') is None
    assert parse_spec('on') == StepSpec()
    s = parse_spec('hold_clear=0.08,n_behind=4')
    assert s.hold_clear == 0.08 and s.n_behind == 4 and isinstance(s.n_behind, int)
    with pytest.raises(ValueError):
        parse_spec('nope=1')


def test_not_a_params_field_and_default_off_in_node():
    names = [f.name for f in dataclasses.fields(Params)]
    assert not any('step' in n for n in names)
    src = open(os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'oomwoo_near_field', 'node.py'), encoding='utf-8').read()
    assert "os.environ.get('OOMWOO_STEP_PASS', '')" in src and "summary['opt_in']" in src


def test_bands_link_by_bearing_and_range():
    th = np.radians([-20, -12.5, -5, 2.5, 10])
    xy = np.column_stack([0.6 * np.cos(th), 0.6 * np.sin(th)])
    assert _bands(xy, 0.08, 10.0).max() == 0                       # 7.5 deg apart at 0.6 m: one band
    assert _bands(xy, 0.06, None).max() > 0                       # plain 6 cm linkage splits it (columns ~8 cm apart)


def test_identical_to_stock_without_low_wide_bands():
    """Clear floor and a tall narrow box: no band, so cells and nearest equal the stock detector's frame by frame."""
    xs = np.arange(0.0, 0.5, 0.02)
    objs = [Box(x=0.9, y=0.0, yaw=0.0, sx=0.06, sy=0.06, sz=0.05)]
    a = drive(NearFieldDetector(Params(), MOUNT), objs, xs)
    b = drive(StepPassDetector(Params(), MOUNT, step='on'), objs, xs)
    assert any(r.nearest is not None for r in a)                   # the box is seen
    for ra, rb in zip(a, b):
        assert np.array_equal(ra.cells, rb.cells)
        assert (ra.nearest is None) == (rb.nearest is None)


def test_tall_cells_are_never_dropped():
    d = StepPassDetector(Params(), MOUNT, step='on')
    assert d.ss.h_cap <= 0.020


def test_make_step_class_composes_with_robust_floor():
    cls = make_step_class(RobustFloorDetector)
    d = cls(Params(), MOUNT, robust='slow', step='hold_clear=0.09')
    assert d.ss.hold_clear == 0.09 and d.rs.mode == 'slow'
    drive(d, [], np.arange(0.0, 0.2, 0.02))


def test_off_and_false_disable_the_pass_in_class_and_node():
    for v in ('off', 'false', '0', ''):
        d = StepPassDetector(Params(), MOUNT, step=v)
        assert d.ss is None
    src = open(os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'oomwoo_near_field', 'node.py'), encoding='utf-8').read()
    assert "('', '0', 'off', 'none', 'false')" in src


def test_latches_do_not_spread_to_neighbours(monkeypatch):
    """A latched cell must not make its neighbours latched (unbounded propagation)."""
    from oomwoo_near_field.core import Result
    d = StepPassDetector(Params(), MOUNT, step='on')
    cells = np.array([[0.22, 0.02, 0.0, 0.009, 3], [0.26, 0.02, 0.0, 0.009, 3]])
    k0 = (int(np.floor(0.22 / 0.02)), int(np.floor(0.02 / 0.02)))
    d._latch[k0] = 0.0
    base = Result({'ok': True}, np.zeros((0, 4)), np.zeros((0, 3)), cells, None)
    monkeypatch.setattr(NearFieldDetector, '_finish', lambda self, *a, **k: base)      # isolate the mixin from the core
    d._sp_pts = (np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    r = d._finish(None, None, (0.0, 0.0, 0.0), 0.1, {'ok': True})
    assert list(d._latch) == [k0]                                   # nothing inherited
    assert len(r.cells) == 1 and abs(r.cells[0, 0] - 0.26) < 1e-9  # the latched cell is dropped, its neighbour is not


def test_rug_pass_off_is_identity_and_node_wiring():
    from oomwoo_near_field.rug_pass import RugPassDetector, make_rug_class, parse_spec as rparse
    assert rparse('off') is None and rparse('false') is None and rparse('on').depth_min == 0.18
    xs = np.arange(0.0, 0.5, 0.02)
    objs = [Box(x=0.9, y=0.0, yaw=0.0, sx=0.06, sy=0.06, sz=0.05)]
    a = drive(NearFieldDetector(Params(), MOUNT), objs, xs)
    b = drive(RugPassDetector(Params(), MOUNT, rug='off'), objs, xs)
    c = drive(RugPassDetector(Params(), MOUNT, rug='on'), objs, xs)       # a tall narrow box is never touched
    for ra, rb, rc in zip(a, b, c):
        assert np.array_equal(ra.cells, rb.cells) and np.array_equal(ra.cells, rc.cells)
    d = make_rug_class(RobustFloorDetector)(Params(), MOUNT, robust='slow', rug='on')
    assert d.rs_.depth_min == 0.18
    src = open(os.path.join(os.path.dirname(__file__), '..', 'oomwoo_near_field', 'oomwoo_near_field', 'node.py'), encoding='utf-8').read()
    assert "os.environ.get('OOMWOO_RUG_PASS', '')" in src
