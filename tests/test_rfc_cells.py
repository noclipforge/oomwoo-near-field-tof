# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Validation of the RFC cell world (tools/gen_rfc_cells.py): truth entry per cell, no overlapping footprints, everything inside the
arena and the cell's own 6 m square, parts inside their item's rect, deterministic output, committed files equal to the generator."""
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(REPO, 'tools'))
import gen_rfc_cells as R  # noqa: E402

WORLDS = os.path.join(REPO, 'oomwoo_near_field', 'worlds')
KINDS = {'obstacle', 'climb', 'trap', 'tall'}


@pytest.fixture(scope='module')
def world():
    cells, pos, arena = R.build()
    sdf, js = R.render(cells, pos, arena)
    return cells, pos, arena, sdf, json.loads(js)


def obb(r):
    c, s = math.cos(r['yaw']), math.sin(r['yaw'])
    ax = ((c, s), r['sx'] / 2)
    ay = ((-s, c), r['sy'] / 2)
    return (r['x'], r['y']), (ax, ay)


def overlap(a, b):
    """Separating-axis test on two rects (strict overlap, 1 mm tolerance)."""
    (ca, aa), (cb, ab) = obb(a), obb(b)
    for (ax, _) in aa + ab:
        def rad(boxes):
            return sum(h * abs(ax[0] * d[0] + ax[1] * d[1]) for d, h in boxes)
        dist = abs((cb[0] - ca[0]) * ax[0] + (cb[1] - ca[1]) * ax[1])
        if dist >= rad(aa) + rad(ab) - 0.001:
            return False
    return True


def inside_rect(pt, r, tol=1e-3):
    c, s = math.cos(r['yaw']), math.sin(r['yaw'])
    dx, dy = pt[0] - r['x'], pt[1] - r['y']
    return abs(c * dx + s * dy) <= r['sx'] / 2 + tol and abs(-s * dx + c * dy) <= r['sy'] / 2 + tol


def test_sdf_parses_and_every_model_belongs_to_a_truth_cell(world):
    cells, pos, arena, sdf, truth = world
    root = ET.fromstring(sdf)
    names = [m.get('name') for m in root.iter('model')]
    assert len(names) == len(set(names))
    cellnames = {c['name'] for c in truth['cells']}
    seen = set()
    for n in names:
        if n == 'ground_plane' or n.startswith('wall_'):
            continue
        m = re.match(r'^(.*)_(\d+)(?:_up|_top|_down)?$', n)
        assert m and m.group(1) in cellnames, n
        seen.add(m.group(1))
    assert seen == cellnames                      # every truth entry has geometry and vice versa


def test_every_cell_has_a_complete_truth_entry(world):
    cells, pos, arena, sdf, truth = world
    assert len(truth['cells']) == len(cells) >= 28
    names = [c['name'] for c in truth['cells']]
    assert len(names) == len(set(names))
    for c in truth['cells']:
        assert c['group'] == 'rfc' and c['variant'] == 'base' and c['kind'] in KINDS, c['name']
        for k in ('cat', 'thetas', 'lats', 'speeds', 'conds', 'floor_z', 'slope_deg', 'cx', 'cy', 'rects', 'expect', 'floor_type', 'rfc'):
            assert k in c, (c['name'], k)
        tg = [r for r in c['rects'] if r['role'] == 'target']
        assert tg, c['name']
        for r in c['rects']:
            assert set(r) >= {'x', 'y', 'yaw', 'sx', 'sy', 'h', 'role'} and r['role'] in ('target', 'ignore')
        assert c['expect']['outcome'] in ('success', 'no_stop', 'stall')
        if c['kind'] == 'obstacle':
            assert c['expect']['outcome'] == 'success'
        if c['kind'] == 'trap':
            assert c['expect']['outcome'] == 'no_stop'
    assert any(c['kind'] == 'climb' and c.get('climb_limited') and c['expect']['outcome'] == 'stall' for c in truth['cells'])
    assert [d['item'] for d in truth['declared_not_modelled']][0].startswith('cliff')


def test_no_overlapping_footprints_inside_a_cell_or_between_cells(world):
    cells, pos, arena, sdf, truth = world
    for c in truth['cells']:
        rs = c['rects']
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                assert not overlap(rs[i], rs[j]), (c['name'], i, j)
    for i, a in enumerate(truth['cells']):                       # cell squares do not touch: spacing 6 m, content within 2.9 m of the centre
        for b in truth['cells'][i + 1:]:
            assert max(abs(a['cx'] - b['cx']), abs(a['cy'] - b['cy'])) >= R.SPACING - 1e-9


def test_objects_are_inside_the_arena_and_their_cell_square(world):
    cells, pos, arena, sdf, truth = world
    for c in cells:
        cx, cy = pos[c['name']]
        for p in c['prims']:
            if p['t'] == 'bevel':
                continue
            if p['t'] == 'patch':
                assert p['half'] <= R.SPACING / 2 - 0.1
                continue
            for x, y in R.corners(p) if p['t'] != 'wall' else [(p['x'], p['y'])]:
                ax, ay = cx + x, cy + y
                assert arena['x0'] < ax < arena['x1'] and arena['y0'] < ay < arena['y1'], (c['name'], p['t'])
                if not (p['t'] == 'box' and p['sx'] >= 5.0):     # the 5 x 5 m rug plate fills the cell square by design
                    assert abs(x) < 2.9 and abs(y) < 2.9, (c['name'], p['t'])
    for c in truth['cells']:
        for r in c['rects']:
            assert arena['x0'] < r['x'] < arena['x1'] and arena['y0'] < r['y'] < arena['y1']


def test_parts_lie_inside_their_item_rect_and_rect_height_is_the_item_top(world):
    cells, pos, arena, sdf, truth = world
    for c in cells:
        for p in c['prims']:
            it = p.get('item')
            if it is None or p['t'] in ('bevel', 'wall'):
                continue
            r = c['rects'][it]
            assert r['role'] == 'target'
            for pt in R.corners(p):
                assert inside_rect(pt, r), (c['name'], p['t'])
            assert R.top(p) <= r['h'] + 1e-6
        for i, r in enumerate(c['rects']):
            tops = [R.top(p) for p in c['prims'] if p.get('item') == i]
            if tops:
                assert abs(max(tops) - r['h']) < 1e-5, (c['name'], i)


def test_torture_cluster_is_within_one_robot_width_and_has_five_items(world):
    cells = world[0]
    t = next(c for c in cells if c['name'] == 'rfc_torture')
    assert len(t['rects']) == 5
    ys = [R.corners(dict(t='box', x=r['x'], y=r['y'], sx=r['sx'], sy=r['sy'], yaw=r['yaw'])) for r in t['rects']]
    lo = min(y for cs in ys for _, y in cs)
    hi = max(y for cs in ys for _, y in cs)
    assert hi - lo <= R.ROBOT_WIDTH, hi - lo


def test_cell_contents_match_the_rfc_cases(world):
    cells = {c['name']: c for c in world[0]}
    h = lambda n: cells[n]['rects'][0]['h']       # noqa: E731
    assert {n for n in cells if n.startswith('rfc_shoe_')} >= {'rfc_shoe_flat_280', 'rfc_shoe_yawed_200', 'rfc_shoe_side_280', 'rfc_shoe_slipper_250'}
    for n in cells:
        if n.startswith('rfc_pw_') and not n.endswith('_wood'):
            r = cells[n]['rects'][0]
            assert 0.015 - 1e-9 <= r['h'] <= 0.030 + 1e-9 and 0.029 <= r['sx'] <= 0.09 and 0.029 <= r['sy'] <= 0.09, n
    assert {cells[n]['reflect'] for n in cells if n.startswith('rfc_pw_')} == {'dark', 'light'}
    assert [h(f'rfc_hl_{m:02d}') for m in (2, 5, 10, 20, 40)] == [0.002, 0.005, 0.01, 0.02, 0.04]
    rb = cells['rfc_ribbon_across']['rects'][0]
    assert (rb['sx'], rb['h']) == (0.012, 0.003)
    sq, bv = cells['rfc_th20_square'], cells['rfc_th20_bevel_1_4']
    assert sq['rects'][0]['h'] == bv['rects'][0]['h'] == 0.02 and sq['climb_limited'] and bv['climb_limited']
    assert any(p['t'] == 'bevel' for p in bv['prims']) and not any(p['t'] == 'bevel' for p in sq['prims'])
    for n in ('rfc_rug_thin_item10', 'rfc_rug_normal_item20'):
        assert cells[n]['floor_z'] > 0 and cells[n]['rects'][0]['h'] <= 0.02
    # no cell is a cliff: nothing below the floor except the sunk part of a spherical cap
    assert all(p['t'] != 'cliff' for c in cells.values() for p in c['prims'])


def test_wood_twins_have_the_same_footprints_on_a_patch_with_other_friction(world):
    cells = {c['name']: c for c in world[0]}
    twins = [c for c in cells.values() if c.get('twin_of')]
    assert len(twins) == 5
    for w in twins:
        b = cells[w['twin_of']]
        assert [dict(r) for r in w['rects']] == [dict(r) for r in b['rects']]
        assert w['floor_type'] == 'wood_polished' and b['floor_type'] == 'plain'
        patch = [p for p in w['prims'] if p['t'] == 'patch']
        assert len(patch) == 1 and patch[0]['mu'] < 1.0
        assert 'glossy_floor' in w['conds'] and w['kind'] == b['kind']


def test_conditions_exist_in_the_degrader(world):
    sys.path.insert(0, os.path.join(REPO, 'oomwoo_near_field'))
    try:
        from oomwoo_near_field import degrade
    except Exception:
        pytest.skip('degrade module needs ROS-free import only')
    for c in world[0]:
        for cond in c['conds']:
            assert cond in degrade.CONDITIONS, (c['name'], cond)


def test_generator_is_deterministic_and_committed_files_match(world, tmp_path):
    cells, pos, arena, sdf, truth = world
    a, b = tmp_path / 'a', tmp_path / 'b'
    R.main(['--out', str(a)])
    R.main(['--out', str(b)])
    for ext in ('sdf', 'json'):
        x = (a / f'scenario_rfc.{ext}').read_bytes()
        assert x == (b / f'scenario_rfc.{ext}').read_bytes()
        assert b'\r' not in x
        committed = os.path.join(WORLDS, f'scenario_rfc.{ext}')
        assert os.path.exists(committed)
        assert open(committed, 'rb').read().replace(b'\r\n', b'\n') == x, 'regenerate: python tools/gen_rfc_cells.py'
    cells2, pos2, arena2 = R.build()
    assert R.render(cells2, pos2, arena2)[0] == sdf


def test_existing_worlds_are_untouched_by_the_generator(tmp_path):
    before = {f: open(os.path.join(WORLDS, f), 'rb').read() for f in os.listdir(WORLDS) if f != 'scenario_rfc.sdf' and f != 'scenario_rfc.json'}
    R.main(['--out', str(tmp_path)])
    assert sorted(os.listdir(tmp_path)) == ['scenario_rfc.json', 'scenario_rfc.sdf']
    after = {f: open(os.path.join(WORLDS, f), 'rb').read() for f in before}
    assert before == after
