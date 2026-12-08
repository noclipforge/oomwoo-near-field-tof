# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Named parameter profiles: which yaml files make up a profile and a hash of its fully RESOLVED parameter set.

ROS-free (needs PyYAML only for resolve/hash).  The launch file takes its file stacks from here, so there is one
table.  The hash is over the parsed values (comments / line endings do not matter) of

  * node_params : near_field.yaml + the profile's yaml stack merged in launch order (what the node loads), and
  * core_params : every field of core.Params after applying those values (defaults of the INSTALLED core included),

``core_params_sha256`` hashes the core_params alone (the node publishes the same number for the Params it runs).
So a changed yaml value, a changed core default or a changed profile table all change the hash.  Launch-time
overrides (use_sim_time, input_topic, a user ``params_file:=`` replacing near_field.yaml) are NOT part of it; the run
manifest hashes params_file content separately.

CLI:
    python -m oomwoo_near_field.profiles list
    python -m oomwoo_near_field.profiles hash NAME [--config-dir DIR]     # prints the sha256 of NAME's resolved set
    python -m oomwoo_near_field.profiles write [--config-dir DIR] [--out FILE]   # regenerate PROFILES_HASHES.json
    python -m oomwoo_near_field.profiles check [--config-dir DIR] [--file FILE]  # exit 1 unless FILE == recomputed
"""
import argparse
import dataclasses
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional

from .core import Params

BASE = 'near_field.yaml'
LOWCPU = 'near_field_lowcpu.yaml'
# profile -> yaml files loaded AFTER near_field.yaml, in order.  'default' = the bare base file (no resource knobs).
STACKS: Dict[str, List[str]] = {
    'default': [],
    'lowcpu': [LOWCPU],
    'final': [LOWCPU, 'near_field_final.yaml'],
    'baseline_u3': [LOWCPU, 'near_field_baseline_u3.yaml'],
    'final_noslope': [LOWCPU, 'near_field_final_noslope.yaml'],
    'final_noimu': [LOWCPU, 'near_field_final_noimu.yaml'],
}
# the profiles of the comparison, in the order they are documented (profile names accepted by the launch file)
ARMS = ('final', 'baseline_u3', 'final_noslope', 'final_noimu')
LAUNCH_OVERRIDES = ('use_sim_time', 'input_topic')      # set by the launch file on top of the yaml stack
HASHES_FILE = 'PROFILES_HASHES.json'


def default_config_dir() -> str:
    """config/ of the source tree (next to the python package) or, when installed, <prefix>/share/oomwoo_near_field/config
    of the first AMENT_PREFIX_PATH entry that has it (the one ament / launch resolves)."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config')
    if os.path.isfile(os.path.join(src, BASE)):
        return src
    for pre in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep):
        d = os.path.join(pre, 'share', 'oomwoo_near_field', 'config')
        if pre and os.path.isfile(os.path.join(d, BASE)):
            return d
    return src


DEFAULT_CONFIG_DIR = default_config_dir()


def profile_files(name: str) -> List[str]:
    """File names (in load order, base first) of profile `name`."""
    if name not in STACKS:
        raise KeyError(f"unknown profile {name!r}; known: {', '.join(STACKS)}")
    return [BASE] + STACKS[name]


def _load(path: str) -> Dict:
    import yaml
    with open(path, encoding='utf-8') as f:
        d = yaml.safe_load(f)
    return dict(d['near_field_node']['ros__parameters'])


def _sha(b: bytes) -> str:
    return hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def core_params_dict(p: Params) -> Dict:
    d = dataclasses.asdict(p)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


def core_params_hash(p: Params) -> str:
    """sha256 of every core.Params field.  The node publishes it (summary['diag']['core_params_sha256']) so a run can
    be checked against the table: the RUNNING detector uses exactly the parameters the profile promises."""
    return hashlib.sha256(_canon(core_params_dict(p))).hexdigest()


def resolve(name: str, config_dir: Optional[str] = None) -> Dict:
    """Fully resolved parameter set of profile `name` from the yaml files in `config_dir` (default: the package's)."""
    cdir = config_dir or DEFAULT_CONFIG_DIR
    files = profile_files(name)
    node: Dict = {}
    fsha = {}
    for fn in files:
        path = os.path.join(cdir, fn)
        node.update(_load(path))
        with open(path, 'rb') as f:
            fsha[fn] = _sha(f.read())
    core = core_params_dict(Params.from_dict(node))
    body = {'node_params': node, 'core_params': core}
    return {'profile': name, 'files': files, 'files_sha256': fsha, 'launch_overrides': list(LAUNCH_OVERRIDES),
            'node_params': node, 'core_params': core, 'params_sha256': hashlib.sha256(_canon(body)).hexdigest(),
            'core_params_sha256': hashlib.sha256(_canon(core)).hexdigest()}


def profile_hash(name: str, config_dir: Optional[str] = None) -> str:
    return resolve(name, config_dir)['params_sha256']


def build_table(config_dir: Optional[str] = None) -> Dict:
    return {'version': 1,
            'doc': 'sha256 of the resolved parameter set of each profile (see oomwoo_near_field/profiles.py); '
                   'regenerate with: python -m oomwoo_near_field.profiles write',
            'arms': list(ARMS),
            'profiles': {n: {k: v for k, v in resolve(n, config_dir).items() if k != 'profile'} for n in STACKS}}


def dumps(table: Dict) -> str:
    return json.dumps(table, indent=1, sort_keys=True) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['list', 'hash', 'write', 'check'])
    ap.add_argument('name', nargs='?')
    ap.add_argument('--config-dir', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--file', default=None)
    a = ap.parse_args(argv)
    cdir = a.config_dir or DEFAULT_CONFIG_DIR
    if a.cmd == 'list':
        for n in STACKS:
            print(n, profile_hash(n, a.config_dir), ' '.join(profile_files(n)))
    elif a.cmd == 'hash':
        print(profile_hash(a.name, a.config_dir))
    elif a.cmd == 'write':
        out = a.out or os.path.join(cdir, HASHES_FILE)
        with open(out, 'w', encoding='utf-8', newline='\n') as f:
            f.write(dumps(build_table(a.config_dir)))
        print('wrote', out)
    else:
        fn = a.file or os.path.join(cdir, HASHES_FILE)
        with open(fn, encoding='utf-8') as f:
            want = json.load(f)
        have = json.loads(dumps(build_table(a.config_dir)))
        bad = [n for n in sorted(set(want['profiles']) | set(have['profiles']))
               if want['profiles'].get(n, {}).get('params_sha256') != have['profiles'].get(n, {}).get('params_sha256')]
        if bad or want != have:
            print('PROFILES MISMATCH:', ', '.join(bad) or 'metadata differs', file=sys.stderr)
            sys.exit(1)
        print('profiles OK:', ' '.join(f"{n}={have['profiles'][n]['params_sha256'][:12]}" for n in have['profiles']))


if __name__ == '__main__':
    main()
