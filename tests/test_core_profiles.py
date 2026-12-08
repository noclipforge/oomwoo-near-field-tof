# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Runnable arms from config alone, with exact hashed parameter sets (config/PROFILES_HASHES.json).

Profiles: final (shipped default), baseline_u3 (frozen comparison profile), final_noslope, final_noimu.  Pure numpy / PyYAML."""
import dataclasses
import json
import math
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
CONFIG = os.path.join(ROOT, 'oomwoo_near_field', 'config')
sys.path.insert(0, os.path.join(ROOT, 'oomwoo_near_field'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from oomwoo_near_field import profiles as P  # noqa: E402
from oomwoo_near_field import synth  # noqa: E402
from oomwoo_near_field.core import PROFILES, NearFieldDetector, Params, make_mount  # noqa: E402
from oomwoo_near_field.synth import Box, scan  # noqa: E402

MOUNT = make_mount(synth.MOUNT)
NEW = ('final', 'baseline_u3', 'final_noslope', 'final_noimu')
yaml = pytest.importorskip('yaml')


def _yaml_params(name):
    with open(os.path.join(CONFIG, name), encoding='utf-8') as f:
        return yaml.safe_load(f)['near_field_node']['ros__parameters']


def test_arms_and_stacks_are_defined():
    assert P.ARMS == NEW
    for n in NEW + ('default', 'lowcpu'):
        assert n in P.STACKS and (n == 'lowcpu' or n in PROFILES)       # lowcpu = default + resource knobs, no table entry
        for fn in P.profile_files(n):
            assert os.path.isfile(os.path.join(CONFIG, fn)), fn
    with pytest.raises(KeyError):
        P.profile_files('nope')


@pytest.mark.parametrize('name', NEW)
def test_profile_yaml_equals_profile_table(name):
    """Every Params key a profile yaml sets equals core.PROFILES[name] (and the yaml sets all of them)."""
    names = {f.name for f in dataclasses.fields(Params)}
    own = P.STACKS[name][-1]
    keys = {k: v for k, v in _yaml_params(own).items() if k in names}
    assert keys == PROFILES[name]


@pytest.mark.parametrize('name', ['default', 'lowcpu'] + list(NEW))
def test_resolved_yaml_params_equal_core_profile_plus_resource_knobs(name):
    r = P.resolve(name)
    low = {'lean': True, 'fast_empty': True} if name != 'default' else {}
    want = Params.profile('default' if name == 'lowcpu' else name, **low)
    assert Params(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in r['core_params'].items()}) == want


def test_final_is_the_current_default_and_arms_differ_exactly_as_named():
    base = dataclasses.asdict(Params.profile('final'))
    assert Params.profile('final') == Params() == Params.profile('default')

    def diff(n):
        d = dataclasses.asdict(Params.profile(n))
        return {k for k in d if d[k] != base[k]}
    assert diff('final_noslope') == {'att_adapt'}
    assert diff('final_noimu') == {'use_attitude'}
    assert diff('baseline_u3') == {'att_adapt', 'rough_adapt'}
    assert PROFILES['baseline_u3'] == dict(att_adapt=False, rough_adapt=False, health=False)   # frozen: unchanged


def test_noimu_node_params_do_not_subscribe_to_the_imu():
    assert P.resolve('final_noimu')['node_params']['imu_topic'] == ''
    for n in ('final', 'baseline_u3', 'final_noslope'):
        assert P.resolve(n)['node_params']['imu_topic'] == '/imu'


def test_committed_hash_table_is_current():
    with open(os.path.join(CONFIG, P.HASHES_FILE), encoding='utf-8') as f:
        want = json.load(f)
    have = json.loads(P.dumps(P.build_table()))
    assert want == have, 'config/PROFILES_HASHES.json is stale: python -m oomwoo_near_field.profiles write'
    assert set(want['profiles']) == set(P.STACKS) and want['arms'] == list(NEW)
    hs = [want['profiles'][n]['params_sha256'] for n in NEW]
    assert len(set(hs)) == 4 and all(len(h) == 64 for h in hs)       # the four arms are pairwise distinct sets
    assert P.main(['check']) is None


def test_hash_follows_values_not_formatting(tmp_path):
    d = tmp_path / 'cfg'
    shutil.copytree(CONFIG, d)
    h0 = P.profile_hash('final_noslope', str(d))
    assert h0 == P.profile_hash('final_noslope')
    f = d / 'near_field_final_noslope.yaml'
    txt = f.read_text(encoding='utf-8')
    f.write_bytes((txt.replace('\n', '\r\n') + '# comment\n').encode())        # CRLF + comment: same values
    assert P.profile_hash('final_noslope', str(d)) == h0
    f.write_text(txt.replace('att_adapt: false', 'att_adapt: true'), encoding='utf-8')
    assert P.profile_hash('final_noslope', str(d)) != h0
    f.write_text(txt, encoding='utf-8')
    assert P.profile_hash('final_noslope', str(d)) == h0
    base = d / 'near_field.yaml'
    base.write_text(base.read_text(encoding='utf-8').replace('h_obs: 0.010 ', 'h_obs: 0.011 '), encoding='utf-8')
    assert all(P.profile_hash(n, str(d)) != P.profile_hash(n) for n in NEW)       # a base-file change moves every arm


def test_check_cli_fails_on_a_stale_table(tmp_path):
    d = tmp_path / 'cfg'
    shutil.copytree(CONFIG, d)
    p = d / 'near_field_final_noimu.yaml'
    p.write_text(p.read_text(encoding='utf-8').replace('rough_max: 0.010', 'rough_max: 0.020'), encoding='utf-8')
    with pytest.raises(SystemExit):
        P.main(['check', '--config-dir', str(d)])


def test_node_core_hash_matches_the_table():
    from oomwoo_near_field.nodeutil import StreamGuard, build_diag
    for n in NEW:
        r = P.resolve(n)
        run = Params.from_dict(r['node_params'])         # what the node builds from the loaded yaml stack
        assert P.core_params_hash(run) == r['core_params_sha256']
    assert P.core_params_hash(Params.profile('final_noslope')) != P.core_params_hash(Params.profile('final'))
    d = NearFieldDetector(Params(), MOUNT)
    assert build_diag(d, StreamGuard(), None, False, False, 'abc')['core_params_sha256'] == 'abc'


def test_launch_file_uses_the_shared_stacks():
    src = open(os.path.join(ROOT, 'oomwoo_near_field', 'launch', 'near_field.launch.py'), encoding='utf-8').read()
    assert 'profile_files' in src and "default_value='lowcpu'" in src
    st = open(os.path.join(ROOT, 'oomwoo_near_field', 'setup.py'), encoding='utf-8').read()
    assert 'config/*.json' in st            # PROFILES_HASHES.json is installed next to the yaml files


# -------------------------------------------------- behaviour of the arms ----
def _frames(kind, n=70, seed=90):
    rng = np.random.default_rng(seed)
    out = []
    sock = Box(1.0 + 0.1745, 0.0, math.pi / 2, 0.20, 0.08, 0.03)
    for i in range(n):
        att = (0.0, math.radians(2.0)) if kind == 'roll' else (0.0, 0.0)
        pts, _ = scan(i * 0.01, 0.0, 0.0, [sock] if kind != 'roll' else [], rng=rng)
        out.append((pts, (i * 0.01, 0.0, 0.0), i / 15., att))
    return out


def test_final_noimu_ignores_attitude_bit_for_bit():
    """final_noimu given an attitude == final given none (replays pass attitude regardless of profile)."""
    a = NearFieldDetector(Params.profile('final_noimu'), MOUNT)
    b = NearFieldDetector(Params.profile('final'), MOUNT)
    for pts, pose, t, att in _frames('roll'):
        ra, rb = a.process(pts, pose, t, att), b.process(pts, pose, t, None)
        assert ra.floor == rb.floor and np.array_equal(ra.cells, rb.cells)
        assert np.array_equal(ra.obstacle_live, rb.obstacle_live)
    assert a.slope_off_deg() == (0.0, 0.0)


def test_final_noslope_never_learns_a_slope_but_final_does():
    on = NearFieldDetector(Params.profile('final'), MOUNT)
    off = NearFieldDetector(Params.profile('final_noslope'), MOUNT)
    for pts, pose, t, att in _frames('roll', 90, seed=91):
        on.process(pts, pose, t, att)
        off.process(pts, pose, t, att)
    assert abs(on.slope_off_deg()[1]) > 0.5 and off.slope_off_deg() == (0.0, 0.0)


def test_final_noslope_equals_final_when_no_slope_is_learned():
    """On a scene where slope adaptation never triggers the two arms are bit-identical (the arm changes one thing)."""
    a = NearFieldDetector(Params.profile('final'), MOUNT)
    b = NearFieldDetector(Params.profile('final_noslope'), MOUNT)
    for pts, pose, t, att in _frames('sock', 50, seed=92):
        ra, rb = a.process(pts, pose, t, att), b.process(pts, pose, t, att)
        assert ra.floor == rb.floor and np.array_equal(ra.cells, rb.cells)
