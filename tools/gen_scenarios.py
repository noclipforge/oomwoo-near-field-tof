#!/usr/bin/env python3
# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Write oomwoo_near_field/worlds/scenario_{tuned,heldout}.sdf + .json from tools/scenarios.py.
Run from the repo root:  python tools/gen_scenarios.py"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_worlds as G  # noqa: E402
import scenarios as S  # noqa: E402

OUT = G.OUT
SPACING = 6.0
COLS = 6


def sph(name, x, y, z, r):
    return f"""    <model name="{name}"><static>true</static><pose>{x} {y} {z} 0 0 0</pose><link name="link">
      <collision name="c"><geometry><sphere><radius>{r}</radius></sphere></geometry></collision>
      <visual name="v"><geometry><sphere><radius>{r}</radius></sphere></geometry><material><ambient>0.9 0.1 0.1 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse></material></visual>
    </link></model>
"""


def cyl(name, x, y, z, r, h, color='0.5 0.3 0.1 1'):
    return f"""    <model name="{name}"><static>true</static><pose>{x} {y} {z} 0 0 0</pose><link name="link">
      <collision name="c"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
      <visual name="v"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry><material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
    </link></model>
"""


def rot(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def slab(name, x, y, z, pitch, yaw, L, W, T, color='0.8 0.3 0.2 1'):
    """Box L x W x T with its centre at (x, y, z), pitched (about y, local) then yawed (about z)."""
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x:.6f} {y:.6f} {z:.6f} 0 {pitch:.6f} {yaw:.6f}</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{L:.6f} {W:.6f} {T:.6f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{L:.6f} {W:.6f} {T:.6f}</size></box></geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
      </link>
    </model>
"""


def bevel_models(n, cx, cy, p):
    """SDF of a bevelled step (scenarios.bevel_prim): leading ramp (tilted slab whose top face runs from the floor at the foot to
    the step height h over k*h), a box top, optional trailing ramp.  Pure geometry; no collision lip at the foot."""
    h, k, top, w, yaw = p['h'], p['k'], p['top'], p['w'], p['yaw']
    run = k * h
    a = math.atan2(h, run)
    L = math.hypot(run, h)
    T = 0.02
    c, s_ = math.cos(yaw), math.sin(yaw)

    def world(lx, lz):
        return cx + p['x'] + c * lx, cy + p['y'] + s_ * lx, lz

    def ramp(name, x0, rising):
        # local top-face midpoint (x0 + run/2, h/2); slab centre sits T/2 below the face along the face normal
        mx = x0 + run / 2
        nx, nz = (-math.sin(a), math.cos(a)) if rising else (math.sin(a), math.cos(a))
        X, Y, Z = world(mx - nx * T / 2, h / 2 - nz * T / 2)
        return slab(name, X, Y, Z, -a if rising else a, yaw, L, w, T)

    out = ramp(f'{n}_up', 0.0, True)
    X, Y, Z = world(run + top / 2, h / 2)
    out += slab(f'{n}_top', X, Y, Z, 0.0, yaw, top, w, h)
    if p.get('back', True):
        out += ramp(f'{n}_down', run + top, False)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', default='tuned,heldout,climb2,devbevel')
    ap.add_argument('--out', default=None, help='output directory (default: the package worlds directory); required for group probe')
    ap.add_argument('--probe', action='store_true', help='also write the crossability probe world (group probe; needs --out)')
    a = ap.parse_args(argv)
    outdir = a.out or OUT
    os.makedirs(outdir, exist_ok=True)
    groups = a.groups.split(',') + (['probe'] if a.probe else [])
    if 'probe' in groups and not a.out:
        raise SystemExit('group probe is a scratch set: give --out DIR')
    cells = S.build() + S.climb2_cells() + S.devbevel_cells() + (S.bevel_probe_cells() if 'probe' in groups else [])
    # climb2 / devbevel / probe are kept out of build(): the held-out generator derives from build()
    for group in groups:
        base = [c for c in cells if c['group'] == group and c['variant'] == 'base']
        if not base:
            continue
        pos = {}
        for i, c in enumerate(base):
            pos[c['name']] = ((i % COLS) * SPACING - SPACING * (COLS - 1) / 2, (i // COLS) * SPACING - 15.0)
        rows = (len(base) + COLS - 1) // COLS
        arena = dict(x0=-COLS * SPACING / 2 - 1, x1=COLS * SPACING / 2 + 1, y0=-15.0 - SPACING / 2 - 1, y1=-15.0 + rows * SPACING - SPACING / 2 + 1)
        sdf = G.HEADER + G.walls(**arena)
        for c in base:
            cx, cy = pos[c['name']]
            for k, p in enumerate(c['prims']):
                n = f"{c['name']}_{k}"
                t = p['t']
                if t == 'box' or t == 'wall':
                    z0 = p.get('z0', 0.0)
                    if z0 == 'slope':
                        z0 = math.tan(math.radians(c['slope_deg'])) * (p['x'] + 3.0)
                    x, y = rot(p['x'], p['y'], 0.0)
                    sdf += G.box(n, cx + x, cy + y, z0 + p['sz'] / 2, p['yaw'], p['sx'], p['sy'], p['sz'],
                                 '0.9 0.9 0.9 1' if t == 'wall' else '0.8 0.3 0.2 1')
                elif t == 'cable':
                    sdf += G.cable(n, cx + p['x'], cy + p['y'], p['r'], p['L'], yaw=p['yaw']).replace(
                        f"<pose>{cx + p['x']} {cy + p['y']} {p['r']} ", f"<pose>{cx + p['x']} {cy + p['y']} {p['r'] + p.get('z0', 0.0)} ")
                elif t == 'cyl':
                    sdf += cyl(n, cx + p['x'], cy + p['y'], p['h'] / 2, p['r'], p['h'])
                elif t == 'sphere':
                    sdf += sph(n, cx + p['x'], cy + p['y'], p['r'], p['r'])
                elif t == 'bevel':
                    sdf += bevel_models(n, cx, cy, p)
                elif t == 'ramp':
                    sdf += G.step_models(cx + p['x'], cy + p['y'], h=p['h']).replace('step_ramp', n + '_r').replace('step_plateau', n + '_p')
                elif t == 'slopeplate':
                    a = math.radians(c['slope_deg'])
                    zc = math.tan(a) * 3.0 - 0.025
                    L = p['sx'] / math.cos(a)
                    sdf += f"""    <model name="{n}"><static>true</static><pose>{cx} {cy} {zc} 0 {-a} 0</pose><link name="link">
      <collision name="c"><geometry><box><size>{L} {p['sy']} 0.05</size></box></geometry></collision>
      <visual name="v"><geometry><box><size>{L} {p['sy']} 0.05</size></box></geometry><material><ambient>0.6 0.55 0.45 1</ambient><diffuse>0.6 0.55 0.45 1</diffuse></material></visual>
    </link></model>
"""
        out = []
        for c in cells:
            if c['group'] != group:
                continue
            cx, cy = pos[c['name']]
            c2 = {k: v for k, v in c.items() if k not in ('prims',)}
            c2['cx'], c2['cy'] = cx, cy
            c2['rects'] = [dict(r, x=r['x'] + cx, y=r['y'] + cy) for r in c['rects']]
            out.append(c2)
        with open(os.path.join(outdir, f'scenario_{group}.sdf'), 'w', newline=chr(10)) as f:
            f.write(sdf + G.FOOTER)
        with open(os.path.join(outdir, f'scenario_{group}.json'), 'w', newline=chr(10)) as f:
            json.dump(dict(arena=arena, cells=out), f, indent=1)
        print(group, len(base), 'cells,', sum(1 for _ in out), 'cell-variants')


if __name__ == '__main__':
    main()
