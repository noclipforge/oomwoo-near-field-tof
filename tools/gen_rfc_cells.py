#!/usr/bin/env python3
# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""RFC test cells (exploration, nothing frozen): shoes, pet-waste proxies, a torture mix, rug plate + item, 20 mm thresholds,
wood-floor twins, flat ribbon cables, an object-height ladder.  Writes oomwoo_near_field/worlds/scenario_rfc.{sdf,json}
(group 'rfc'); never hand-edit those files.  Run from the repo root:   python tools/gen_rfc_cells.py [--out DIR]
The requirement mapping is in the cell tables below; cells that cannot be built in simulation are listed with a reason.

Same conventions as tools/scenarios.py / gen_scenarios.py: one cell per case on a 6 m grid, rects (x y yaw sx sy h role) are the
ground-truth footprints (object centre, extent, height; sx along the nominal approach, sy across it), cell fields (kind, thetas,
lats, speeds, conds, floor_z, slope_deg, variant, cx, cy) are those the harness reads.  Only Gazebo primitives are used:
box, cylinder, sphere (a spherical cap = a sphere sunk into the floor), tilted slabs (bevelled thresholds, from gen_scenarios).
Deterministic: no random numbers, every value is rounded to 6 decimals.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_scenarios as GS  # noqa: E402
import gen_worlds as G  # noqa: E402
import scenarios as S  # noqa: E402

D = math.radians
SPACING = 6.0
COLS = 6
Y0 = -15.0
SPEED = S.SPEED
ROBOT_WIDTH = 0.349               # 2 x 0.1745 m (body radius)
BELOW_ENV_MM = 8.0                # score_strict.BELOW_ENV_MM
PATCH_TOP = 0.0005                # wood patch top above the ground plane [m]: a 0.5 mm lip avoids two coplanar friction surfaces
PATCH_HALF = 2.8                  # wood patch half-size (cell is 6 m; the robot starts <= ~3 m from the cell centre)
WOOD_MU = 0.5                     # sliding friction of the wood patch (ground plane: 1.0)
RUG_COL = '0.45 0.2 0.2 1'
DARK, LIGHT = '0.12 0.08 0.05 1', '0.85 0.8 0.6 1'
EPS = 1e-9


def r6(v):
    return round(v + 0.0, 6)


# ---------------------------------------------------------------- parts (cell / item frame; metres, radians)
def pbox(x, y, sx, sy, sz, z0=0.0, yaw=0.0, col='0.8 0.3 0.2 1'):
    return dict(t='box', x=x, y=y, sx=sx, sy=sy, sz=sz, z0=z0, yaw=yaw, col=col)


def pcyl(x, y, r, h, z0=0.0, col='0.5 0.3 0.1 1'):
    return dict(t='cyl', x=x, y=y, r=r, h=h, z0=z0, col=col)


def pcap(x, y, a, h, col):
    """Spherical cap of base radius a and height h (h <= a): a sphere of radius R = (a^2 + h^2) / 2h whose centre is sunk to z = h - R."""
    assert 0 < h <= a + EPS
    return dict(t='cap', x=x, y=y, a=a, h=h, col=col)


def psph(x, y, r, z0=0.0, col='0.9 0.1 0.1 1'):
    return dict(t='sph', x=x, y=y, r=r, z0=z0, col=col)


def pcable(x, y, r, L, yaw=0.0, z0=0.0, col='0.1 0.1 0.1 1'):
    """Cylinder lying with its long axis along local y (yaw 0 = across the approach, as gen_worlds.cable)."""
    return dict(t='cable', x=x, y=y, r=r, L=L, z0=z0, yaw=yaw, col=col)


def polyline(pts, r, z0=0.0, col='0.1 0.1 0.1 1'):
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        ln = math.hypot(x1 - x0, y1 - y0)
        out.append(pcable(r6((x0 + x1) / 2), r6((y0 + y1) / 2), r, r6(ln + 0.004), r6(math.atan2(y1 - y0, x1 - x0) - math.pi / 2), z0, col))
    return out


def corners(p):
    """Plan-view corner points (list of (x, y)) of a part's bounding shape in its own frame."""
    t = p['t']
    if t in ('box', 'cable'):
        hx, hy = (p['sx'] / 2, p['sy'] / 2) if t == 'box' else (p['r'], p['L'] / 2)
        c, s = math.cos(p['yaw']), math.sin(p['yaw'])
        return [(p['x'] + c * a - s * b, p['y'] + s * a + c * b) for a, b in ((hx, hy), (hx, -hy), (-hx, hy), (-hx, -hy))]
    r = {'cyl': p.get('r'), 'sph': p.get('r'), 'cap': p.get('a')}[t]
    return [(p['x'] + a * r, p['y'] + b * r) for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]


def top(p):
    t = p['t']
    return {'box': lambda: p['z0'] + p['sz'], 'cyl': lambda: p['z0'] + p['h'], 'cap': lambda: p['h'],
            'sph': lambda: p['z0'] + 2 * p['r'], 'cable': lambda: p['z0'] + 2 * p['r']}[t]()


def fit(parts):
    """Item: parts in a local frame -> (parts shifted so the bounding box is centred on the origin, (sx, sy, h)).  The bounding box is
    axis-aligned in the item frame (conservative for rotated cables)."""
    xs = [c[0] for p in parts for c in corners(p)]
    ys = [c[1] for p in parts for c in corners(p)]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    out = [dict(p, x=r6(p['x'] - cx), y=r6(p['y'] - cy)) for p in parts]
    return out, (r6(max(xs) - min(xs)), r6(max(ys) - min(ys)), r6(max(top(p) for p in parts)))


def put(parts, rect3, x, y, yaw):
    """Place an item (parts centred on its rect centre) at (x, y) with heading yaw -> (placed parts, rect dict)."""
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for p in parts:
        q = dict(p, x=r6(x + c * p['x'] - s * p['y']), y=r6(y + s * p['x'] + c * p['y']))
        if q['t'] in ('box', 'cable'):
            q['yaw'] = r6(p['yaw'] + yaw)
        out.append(q)
    sx, sy, h = rect3
    return out, S.R(r6(x), r6(y), r6(yaw), sx, sy, h)


# ---------------------------------------------------------------- the objects
def shoe(L, W, H, col='0.15 0.15 0.2 1', sole='0.85 0.85 0.8 1'):
    """Stepped shoe, long axis along y: sole slab, heel/ankle block H high, mid-foot 0.85 H, toe box 0.55 H (low rounded-box proxy)."""
    t = H - 0.02
    return fit([pbox(0, 0, W, L, 0.02, 0.0, 0.0, sole),
                pbox(0, -0.28 * L, 0.9 * W, 0.44 * L, t, 0.02, 0.0, col),
                pbox(0, 0.07 * L, 0.8 * W, 0.26 * L, 0.85 * t, 0.02, 0.0, col),
                pbox(0, 0.35 * L, 0.9 * W, 0.30 * L, 0.55 * t, 0.02, 0.0, col)])


def sneaker_on_side(L, Wf, Hf, col='0.15 0.15 0.2 1', sole='0.85 0.85 0.8 1'):
    """Sneaker lying on its side: the sole is a vertical wall on one side (x = -), the upper stands beside it, so the footprint is
    Wf (x) x L (y) and the height is Hf (the shoe's own width)."""
    return fit([pbox(-(Wf / 2 - 0.01), 0, 0.02, L, Hf, 0.0, 0.0, sole),
                pbox(0.01, -0.28 * L, Wf - 0.02, 0.44 * L, Hf, 0.0, 0.0, col),
                pbox(0.0, 0.07 * L, 0.8 * (Wf - 0.02), 0.26 * L, Hf, 0.0, 0.0, col),
                pbox(-0.005, 0.35 * L, 0.55 * (Wf - 0.02), 0.30 * L, 0.9 * Hf, 0.0, 0.0, col)])


def blob(W, h, col):
    """Pet-waste proxy: a dome plus (W >= 0.05) two satellite lobes, total width about W, height h (spherical caps)."""
    if W < 0.045:
        return fit([pcap(0, 0, W / 2, h, col)])
    a1 = max(0.30 * W, h)                                   # a cap needs base radius >= height (<= a hemisphere)
    a2, a3 = 0.22 * W, 0.17 * W
    return fit([pcap(-0.20 * W, 0, a1, h, col), pcap(0.27 * W, 0.12 * W, a2, min(0.75 * h, a2), col),
                pcap(0.05 * W, -0.22 * W, a3, min(0.55 * h, a3), col)])


def ring(R, r, n=12, col='0.1 0.1 0.1 1'):
    pts = [(R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n)) for i in range(n + 1)]
    return fit(polyline(pts, r, 0.0, col))


def cord_pile(Lc, r, col='0.1 0.1 0.1 1'):
    """Three short cords crossing at the centre, stacked in layers (0, 2r, 4r)."""
    parts = []
    for k, ang in enumerate((0.0, D(60), D(120))):
        parts.append(pcable(0, 0, r, Lc, ang, 2 * r * k, col))
    return fit(parts)


def toy(col='0.2 0.4 0.9 1'):
    return fit([pbox(0, 0, 0.045, 0.045, 0.03, 0.0, 0.0, col), psph(0, 0, 0.02, 0.03, '0.9 0.8 0.1 1')])


def sock(L=0.15, W=0.07, h=0.025):
    return fit([pbox(0, 0, W, L, h, 0.0, 0.0, '0.85 0.85 0.9 1')])


def coin(r=0.013, h=0.002):
    return fit([pcyl(0, 0, r, h, 0.0, '0.75 0.7 0.3 1')])


# ---------------------------------------------------------------- cells
def mk(name, cat, kind, placed, thetas=(0, 30), lats=(-0.08, 0.08), conds=('ideal',), extra_prims=(), extra_rects=(), floor_z=0.0,
       note='', **meta):
    """placed: [(parts, rect dict)] items (rect role target); extra_*: prims/rects not owned by an item (walls etc., rect role as given)."""
    prims, rects = [], []
    for parts, rc in placed:
        for p in parts:
            prims.append(dict(p, item=len(rects)))
        rects.append(rc)
    for p in extra_prims:
        prims.append(dict(p))
    rects.extend(extra_rects)
    c = S.cell(name, cat, 'rfc', kind, prims, rects, thetas=list(thetas), lats=list(lats), speeds=[SPEED], conds=list(conds),
               floor_z=floor_z, note=note)
    c['variant'] = 'base'
    c.update(meta)
    return c


def outcome_spec(kind, climb_limited=False):
    if kind == 'obstacle':
        return dict(outcome='success', defn='outcome definition: trigger = target, TD, >= 5 cm clearance at fire and at rest, no contact')
    if kind == 'trap':
        return dict(outcome='no_stop', defn='outcome definition (trap): any stop or contact is a false stop')
    return dict(outcome='stall' if climb_limited else 'success',
                defn='outcome definition (climbs): first of climb_stop / crossing_stop / stall / success; report-only'
                + ('; stall is the expected PHYSICAL outcome (> 10.35 mm geometric limit): report separately' if climb_limited else ''))


def cell_list():
    C = []

    def add(c):
        c.setdefault('expect', outcome_spec(c['kind'], c.get('climb_limited', False)))
        c.setdefault('floor_type', 'plain')
        c.setdefault('rfc', [])
        c['below_envelope'] = bool(c['kind'] == 'obstacle' and max(r['h'] for r in c['rects'] if r['role'] == 'target') * 1000 < BELOW_ENV_MM)
        C.append(c)
        return c

    # (1) shoes ---------------------------------------------------------------------------------------------------------------------
    for nm, cat, item, yaw in (('shoe_flat_280', 'shoe 280x100x80 mm, long axis across the path', shoe(0.28, 0.10, 0.08), 0.0),
                               ('shoe_yawed_200', 'small shoe 200x80x55 mm, yawed 50 deg', shoe(0.20, 0.08, 0.055, '0.5 0.2 0.15 1'), D(50)),
                               ('shoe_side_280', 'sneaker lying on its side (280x90x100 mm), yawed -15 deg', sneaker_on_side(0.28, 0.09, 0.10), D(-15)),
                               ('shoe_slipper_250', 'low slipper 250x100x35 mm, yawed 20 deg', shoe(0.25, 0.10, 0.035, '0.4 0.5 0.4 1'), D(20))):
        add(mk('rfc_' + nm, cat, 'obstacle', [put(item[0], item[1], 0.0, 0.0, yaw)], rfc=['R-shoes'], vw='shoes'))

    # (2) pet-waste proxies ---------------------------------------------------------------------------------------------------------
    for tone, col in (('dark', DARK), ('light', LIGHT)):
        for wmm, hmm in ((30, 15), (55, 22), (80, 30)):
            item = blob(wmm / 1000.0, hmm / 1000.0, col)
            add(mk(f'rfc_pw_{tone}_{wmm}', f'pet-waste proxy, {tone}, about {wmm} mm wide, {hmm} mm high (spherical caps)', 'obstacle',
                   [put(item[0], item[1], 0.0, 0.0, 0.0)], conds=('ideal', 'dark_obj_50') if tone == 'dark' else ('ideal',),
                   reflect=tone, rfc=['R-petwaste'], vw='pet waste'))

    # (3) torture cluster: five items inside one robot width (0.349 m) ---------------------------------------------------------------
    items = [(sock(0.15, 0.07, 0.025), -0.06, -0.085, D(15)), (cord_pile(0.11, 0.003), 0.07, -0.09, 0.0), (toy(), 0.03, 0.04, 0.0),
             (coin(), 0.11, 0.05, 0.0), (ring(0.045, 0.0025), -0.03, 0.115, 0.0)]
    add(mk('rfc_torture', 'torture mix within one robot width: sock, 3-cord pile, toy (cube + ball), coin disc, cable loop', 'obstacle',
           [put(p, r3, x, y, yw) for (p, r3), x, y, yw in items], thetas=(0, 30), lats=(-0.05, 0.05), rfc=['R-torture'], vw='torture mix',
           torture=True))

    # (4) rug plate with a low item (geometry only; colour / pattern is a camera matter) --------------------------------------------
    big = lambda h: pbox(0, 0, 5.0, 5.0, h, 0.0, 0.0, RUG_COL)       # noqa: E731
    it = fit([pbox(0, 0, 0.08, 0.08, 0.010, 0.0, 0.0, RUG_COL)])
    add(mk('rfc_rug_thin_item10', 'thin rug (5 mm pile) with a same-colour 80x80x10 mm plate on it', 'obstacle',
           [put(it[0], it[1], 0.0, 0.0, 0.0)], extra_prims=[dict(big(0.005), item=None)], conds=('pile_thin',), floor_z=0.005,
           floor_type='rug_thin', rfc=['R-rug'], vw='rug item'))
    it = fit([pbox(0, 0, 0.06, 0.12, 0.020, 0.0, 0.0, RUG_COL)])
    add(mk('rfc_rug_normal_item20', 'normal rug (10 mm pile) with a same-colour 60x120x20 mm block on it', 'obstacle',
           [put(it[0], it[1], 0.0, 0.0, D(10))], extra_prims=[dict(big(0.010), item=None)], conds=('pile_normal',), floor_z=0.010,
           floor_type='rug_normal', rfc=['R-rug'], vw='rug item'))
    add(mk('rfc_rug_normal_empty', 'normal rug (10 mm pile), nothing on it (false-stop control)', 'trap', [],
           extra_prims=[dict(big(0.010), item=None)], extra_rects=[S.R(0, 0, 0, 4.0, 1.0, 0.0)], thetas=(0,), lats=(0.0,),
           conds=('pile_normal',), floor_z=0.010, floor_type='rug_normal', rfc=['R-rug'], vw=None))

    # (5) 20 mm threshold, unbevelled and bevelled 1:4 (climb-limited: > 10.35 mm) ----------------------------------
    h = 0.02
    wl = [dict(t='wall', x=0, y=0.85, yaw=0, sx=0.12, sy=0.8, sz=0.5), dict(t='wall', x=0, y=-0.85, yaw=0, sx=0.12, sy=0.8, sz=0.5)]
    wr = [S.R(0, 0.85, 0, 0.12, 0.8, 0.5, 'ignore'), S.R(0, -0.85, 0, 0.12, 0.8, 0.5, 'ignore')]
    sq = pbox(0, 0, 0.04, 0.9, h, 0.0, 0.0)
    add(mk('rfc_th20_square', '20 mm door threshold, square edges (climb-limited, report separately)', 'climb', [put([sq], (0.04, 0.9, h), 0.0, 0.0, 0.0)],
           thetas=(0,), lats=(0.0, 0.08), extra_prims=wl, extra_rects=wr, climb_limited=True, rfc=['R-threshold'], vw=None))
    bp = S.bevel_prim(-4 * h - 0.02, 0.0, 0.0, 0.9, h, 4, 0.04)
    add(mk('rfc_th20_bevel_1_4', '20 mm door threshold, bevelled 1:4 (climb-limited, report separately)', 'climb', [],
           thetas=(0,), lats=(0.0, 0.08), extra_prims=wl + [bp], extra_rects=[S.bevel_rect(bp)] + wr, climb_limited=True,
           rfc=['R-threshold'], vw=None))
    # the target rect of a climb cell must come first among the target rects (harness reads role == 'target' only); bevel rect is the only one

    # (7) flat ribbon cable 3 x 12 mm, straight --------------------------------------------------------------------------------------
    for nm, yaw in (('across', 0.0), ('diag40', D(40))):
        rb = fit([pbox(0, 0, 0.012, 0.6, 0.003, 0.0, 0.0, '0.9 0.9 0.85 1')])
        add(mk(f'rfc_ribbon_{nm}', f'flat ribbon cable 3x12 mm, 0.6 m long, laid straight ({nm})', 'obstacle', [put(rb[0], rb[1], 0.0, 0.0, yaw)],
               rfc=['R-flatcable'], vw='cords/cables'))

    # (9) height ladder 2 / 5 / 10 / 20 / 40 mm blocks ------------------------------------------------------------------------------
    for hmm in (2, 5, 10, 20, 40):
        bk = fit([pbox(0, 0, 0.06, 0.06, hmm / 1000.0, 0.0, 0.0, '0.8 0.3 0.2 1')])
        add(mk(f'rfc_hl_{hmm:02d}', f'height ladder: 60x60 mm block, {hmm} mm high', 'obstacle', [put(bk[0], bk[1], 0.0, 0.0, 0.0)],
               ladder_mm=hmm, rfc=['R-heightladder'], vw=None))

    # (6) wood floor twins: the same cell on a smooth patch with other friction (mu 0.5 vs 1.0), glossy-floor condition added ---------
    twins = ['rfc_shoe_flat_280', 'rfc_pw_dark_55', 'rfc_pw_light_55', 'rfc_ribbon_across', 'rfc_torture']
    base = {c['name']: c for c in C}
    for nm in twins:
        b = base[nm]
        c = json.loads(json.dumps({k: v for k, v in b.items()}))
        c['name'] = nm + '_wood'
        c['cat'] = b['cat'] + ' on a polished wood floor patch'
        c['prims'] = [dict(p) for p in b['prims']] + [dict(t='patch', x=0.0, y=0.0, half=PATCH_HALF, top=PATCH_TOP, mu=WOOD_MU, col='0.55 0.38 0.2 1', item=None)]
        c['conds'] = list(dict.fromkeys(list(b['conds']) + ['glossy_floor']))
        c['floor_type'] = 'wood_polished'
        c['twin_of'] = nm
        c['rfc'] = list(b['rfc']) + ['R-floors']
        C.append(c)
    return C


# ---------------------------------------------------------------- world layout, SDF and truth
def layout(cells):
    pos = {}
    for i, c in enumerate(cells):
        pos[c['name']] = (r6((i % COLS) * SPACING - SPACING * (COLS - 1) / 2), r6((i // COLS) * SPACING + Y0))
    rows = (len(cells) + COLS - 1) // COLS
    arena = dict(x0=-COLS * SPACING / 2 - 1, x1=COLS * SPACING / 2 + 1, y0=Y0 - SPACING / 2 - 1, y1=Y0 + rows * SPACING - SPACING / 2 + 1)
    return pos, arena


def sdf_prim(n, cx, cy, p):
    t = p['t']
    X, Y = r6(cx + p['x']), r6(cy + p['y'])
    if t == 'box':
        return G.box(n, X, Y, r6(p['z0'] + p['sz'] / 2), p['yaw'], p['sx'], p['sy'], p['sz'], p['col'])
    if t == 'wall':
        return G.box(n, X, Y, p['sz'] / 2, p['yaw'], p['sx'], p['sy'], p['sz'], '0.9 0.9 0.9 1')
    if t == 'cyl':
        return GS.cyl(n, X, Y, r6(p['z0'] + p['h'] / 2), p['r'], p['h'], p['col'])
    if t == 'sph':
        return sphere_sdf(n, X, Y, r6(p['z0'] + p['r']), p['r'], p['col'])
    if t == 'cap':
        R = (p['a'] ** 2 + p['h'] ** 2) / (2 * p['h'])
        return sphere_sdf(n, X, Y, r6(p['h'] - R), r6(R), p['col'])
    if t == 'cable':
        return G.cable(n, X, Y, p['r'], p['L'], p['col'], yaw=p['yaw']).replace(f"<pose>{X} {Y} {p['r']} ", f"<pose>{X} {Y} {r6(p['r'] + p['z0'])} ")
    if t == 'bevel':
        return GS.bevel_models(n, cx, cy, p)
    if t == 'patch':
        zc = r6(p['top'] - 0.005)
        return f"""    <model name="{n}"><static>true</static><pose>{X} {Y} {zc} 0 0 0</pose><link name="link">
      <collision name="c"><geometry><box><size>{2 * p['half']} {2 * p['half']} 0.01</size></box></geometry>
        <surface><friction><ode><mu>{p['mu']}</mu><mu2>{p['mu']}</mu2></ode></friction></surface></collision>
      <visual name="v"><geometry><box><size>{2 * p['half']} {2 * p['half']} 0.01</size></box></geometry><material><ambient>{p['col']}</ambient><diffuse>{p['col']}</diffuse></material></visual>
    </link></model>
"""
    raise ValueError(t)


def sphere_sdf(n, x, y, z, r, col):
    return f"""    <model name="{n}"><static>true</static><pose>{x} {y} {z} 0 0 0</pose><link name="link">
      <collision name="c"><geometry><sphere><radius>{r}</radius></sphere></geometry></collision>
      <visual name="v"><geometry><sphere><radius>{r}</radius></sphere></geometry><material><ambient>{col}</ambient><diffuse>{col}</diffuse></material></visual>
    </link></model>
"""


def build():
    """-> (cells with prims, positions, arena)."""
    cells = cell_list()
    pos, arena = layout(cells)
    return cells, pos, arena


def render(cells, pos, arena):
    sdf = G.HEADER + G.walls(**arena)
    for c in cells:
        cx, cy = pos[c['name']]
        for k, p in enumerate(c['prims']):
            sdf += sdf_prim(f"{c['name']}_{k}", cx, cy, p)
    sdf += G.FOOTER
    out = []
    for c in cells:
        cx, cy = pos[c['name']]
        c2 = {k: v for k, v in c.items() if k != 'prims'}
        c2['cx'], c2['cy'] = cx, cy
        c2['rects'] = [dict(r, x=r6(r['x'] + cx), y=r6(r['y'] + cy)) for r in c['rects']]
        out.append(c2)
    truth = dict(arena=arena, cells=out, declared_not_modelled=DECLARED)
    return sdf, json.dumps(truth, indent=1)


DECLARED = [
    dict(item='cliff / edge in frame (RFC)', decision='declared a cliff-sensor job, no cell',
         why='a forward near-field ToF looks at obstacles above the floor; a floor drop is a negative obstacle for the cliff sensors the '
             'hardware has. The scorer has no fall outcome, the sim would tip the robot over a drop, and a report-only cell would give a '
             'number that nobody can act on.'),
    dict(item='colour / pattern rugs, normal light vs darkness', decision='camera / lighting matter, geometry only here',
         why='the ToF model has no colour or lighting model; dark / glossy conditions (dark_obj_50, glossy_floor) are the stand-in.'),
]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help='output directory (default: the package worlds directory)')
    a = ap.parse_args(argv)
    outdir = a.out or G.OUT
    os.makedirs(outdir, exist_ok=True)
    cells, pos, arena = build()
    sdf, js = render(cells, pos, arena)
    with open(os.path.join(outdir, 'scenario_rfc.sdf'), 'w', newline=chr(10)) as f:
        f.write(sdf)
    with open(os.path.join(outdir, 'scenario_rfc.json'), 'w', newline=chr(10)) as f:
        f.write(js)
    n = sum(len(c['thetas']) * len(c['lats']) * len(c['speeds']) * len(c['conds']) for c in cells)
    print('rfc', len(cells), 'cells,', n, 'trials')


if __name__ == '__main__':
    main()
