# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Scenario catalogue for the broad-coverage tests (data only; see gen_scenarios.py / harness_scen.py).

Each cell = one physical arrangement in the world + a list of trials (approach angle x lateral
offset x speed x degradation condition).  'tuned' cells were written first and used while the
detector was being developed; 'heldout' cells use other sizes, yaws, positions, speeds, angles and
surface parameters and were NOT used for any tuning (thresholds frozen before they were run).

Primitives (cell-relative, metres, radians):
  box   x y yaw sx sy sz [z0]      cable x y yaw r L      cyl x y r h      sphere x y r
  wall  x y yaw sx sy sz           (tall, ignored by association: role 'ignore')
  tilt  rise-slope plate (slope_deg given on the cell)
rects = ground-truth footprints used for association/clearance: x y yaw sx sy h role('target'|'ignore')
kind: obstacle (must be detected before contact, must not be run over)
      climb    (low step the robot may cross: report detection + estimated height)
      trap     (nothing to detect: any gate stop is a false positive)
      tall     (LiDAR-visible negative control: detection expected too)
"""
import math

D = math.radians
SPEED = 0.2


def cell(name, cat, group, kind, prims, rects, thetas=None, lats=None, speeds=None, conds=None,
         floor_z=0.0, slope_deg=0.0, jitter_cond=None, note=''):
    held = group == 'heldout'
    return dict(name=name, cat=cat, group=group, kind=kind, prims=prims, rects=rects,
                thetas=thetas if thetas is not None else ([15, 45, -20] if held else [0, 30, 60]),
                lats=lats if lats is not None else ([-0.12, 0.04] if held else [-0.08, 0.08]),
                speeds=speeds or ([0.25] if held else [SPEED]), conds=conds or ['ideal'],
                floor_z=floor_z, slope_deg=slope_deg, note=note)


def R(x, y, yaw, sx, sy, h, role='target'):
    return dict(x=x, y=y, yaw=yaw, sx=sx, sy=sy, h=h, role=role)


def bevel_prim(x, y, yaw, w, h, k, top, back=True):
    """Bevelled step primitive: local frame origin at the foot of the leading ramp (x, y), +x_local along the nominal approach rotated by
    yaw.  Leading ramp rises h over a run of k*h (slope 1:k), flat top of length `top`, optional trailing ramp of the same slope (back);
    lateral width w.  Built by gen_scenarios (a tilted slab + a box), footprint rect = bevel_rect()."""
    return dict(t='bevel', x=x, y=y, yaw=yaw, w=w, h=h, k=k, top=top, back=back)


def bevel_rect(p):
    run = p['k'] * p['h']
    L = run + p['top'] + (run if p.get('back', True) else 0.0)
    c, s_ = math.cos(p['yaw']), math.sin(p['yaw'])
    return R(p['x'] + c * L / 2, p['y'] + s_ * L / 2, p['yaw'], L, p['w'], p['h'])


def _bevel_cell(name, cat, group, h, k, family, thetas, lats):
    """One bevelled climb cell: family 'plate' (carpet-like, yawed 12 deg, 0.9 m top), 'thresh' (door threshold between walls,
    0.05 m top) or 'ramp' (0.5 m top, no trailing ramp: ends in a square drop-off like the existing ramp cells)."""
    if family == 'plate':
        yw = D(12)
        bp = bevel_prim(0.2, 0.0, yw, 2.0, h, k, 0.9)
        return cell(name, cat, group, 'climb', [bp], [bevel_rect(bp)], thetas=thetas, lats=lats, speeds=[SPEED])
    if family == 'ramp':
        bp = bevel_prim(0.0, 0.0, 0.0, 0.8, h, k, 0.5, back=False)
        return cell(name, cat, group, 'climb', [bp], [bevel_rect(bp)], thetas=thetas, lats=lats, speeds=[SPEED])
    run = k * h
    bp = bevel_prim(-run - 0.025, 0.0, 0.0, 0.9, h, k, 0.05)
    walls = [dict(t='wall', x=0, y=0.85, yaw=0, sx=0.12, sy=0.8, sz=0.5), dict(t='wall', x=0, y=-0.85, yaw=0, sx=0.12, sy=0.8, sz=0.5), bp]
    return cell(name, cat, group, 'climb', walls,
                [bevel_rect(bp), R(0, 0.85, 0, 0.12, 0.8, 0.5, 'ignore'), R(0, -0.85, 0, 0.12, 0.8, 0.5, 'ignore')],
                thetas=thetas, lats=lats, speeds=[SPEED])


# Crossability probe (gate irrelevant: climbs are never halted).  Run once to choose the bevel of each height;
# NOT a scored set.  Group 'probe'.
PROBE_HEIGHTS_MM = (4, 6, 8, 10, 12)
PROBE_K = (1, 2, 3, 4, 6, 8)


def bevel_probe_cells(heights_mm=PROBE_HEIGHTS_MM, ks=PROBE_K, families=('plate', 'thresh')):
    C = []
    for fam in families:
        for hm in heights_mm:
            for k in ks:
                C.append(_bevel_cell(f'bp_{fam}_{hm}_k{k}', f'probe {fam} {hm} mm 1:{k}', 'probe', hm / 1000.0, k, fam,
                                     [0] if fam != 'plate' else [10], [0.03]))
    for c in C:
        c['variant'] = 'base'
    return C


# Bevel chosen per step height from the measured crossability table: the steepest bevel that crossed
# 3/3 at every probed slope is 1:1 (4 mm), 1:3 (6 mm), 1:4 (8 mm), 1:4 (10 mm); 12 mm never crossed up to 1:8.  The scored sets use a bevel
# at least as gentle as the minimum at the next probed height, with slopes that are NOT on the probe grid (1,2,3,4,6,8).
CLIMB2_BEVEL = {4.5: 3.5, 6.5: 4.5, 8.5: 5.5, 9.5: 5.5}              # step height mm -> run/height (bevel 1:k)


def climb2_cells():
    """CLIMB2: 24 BEVELLED, physically crossable climbs (4.5-9.5 mm) on NEW geometries (heights, slopes,
    yaw, wall spacing and lateral offsets are not in the dev or held-out sets and not on the crossability-probe grid), defined without touching
    the held-out spec.  Square edges of >= 5 mm stall the simulated robot, so every cell has a bevelled leading edge:
      c2_ramp_<h10>   straight plate 1.6 m wide, 0.6 m top, bevel both ends, two approach angles
      c2_edge_<h10>   yawed (9 deg) carpet-like plate, bevel both ends, two lateral offsets
      c2_thresh_<h10> door threshold between walls 0.8 m apart (0.8 m opening), 0.07 m top, bevel both sides, two lateral offsets
    h10 = height in tenths of a millimetre / 10 (45 = 4.5 mm).  Group 'climb2', kind 'climb'."""
    C = []
    for hm, k in CLIMB2_BEVEL.items():
        hh, tag = hm / 1000.0, f'{int(round(hm * 10))}'
        run = k * hh
        bp = bevel_prim(0.25 - run, 0.0, 0.0, 1.6, hh, k, 0.6)
        C.append(cell(f'c2_ramp_{tag}', f'climb2 bevelled plate {hm:g} mm 1:{k:g}', 'climb2', 'climb', [bp], [bevel_rect(bp)],
                      thetas=[0, 25], lats=[0.03], speeds=[SPEED]))
        yw = D(9)
        bp = bevel_prim(0.3, 0.0, yw, 2.4, hh, k, 0.9)
        C.append(cell(f'c2_edge_{tag}', f'climb2 yawed bevelled plate edge {hm:g} mm 1:{k:g}', 'climb2', 'climb', [bp], [bevel_rect(bp)],
                      thetas=[10], lats=[-0.08, 0.06], speeds=[SPEED]))
        bp = bevel_prim(-run - 0.035, 0.0, 0.0, 0.8, hh, k, 0.07)
        walls = [dict(t='wall', x=0, y=0.8, yaw=0, sx=0.12, sy=0.8, sz=0.5), dict(t='wall', x=0, y=-0.8, yaw=0, sx=0.12, sy=0.8, sz=0.5), bp]
        C.append(cell(f'c2_thresh_{tag}', f'climb2 bevelled threshold {hm:g} mm 1:{k:g}', 'climb2', 'climb', walls,
                      [bevel_rect(bp), R(0, 0.8, 0, 0.12, 0.8, 0.5, 'ignore'), R(0, -0.8, 0, 0.12, 0.8, 0.5, 'ignore')],
                      thetas=[0], lats=[-0.06, 0.06], speeds=[SPEED]))
    for c in C:
        c['variant'] = 'base'
    return C


def devbevel_cells():
    """DEVBEVEL: a clearly labelled subset of DEV climbs with a bevelled leading edge, so that dev climbs are measurable (the
    square-edged dev climbs stall the simulated robot).  Same heights, approach angles, lateral offsets, degradation conditions and wall
    geometry as the dev carpet-edge / door-threshold cells they stand for (names db_*); only the edge profile differs.  14 trials, group
    'devbevel', kind 'climb'.  12 mm carpet and the 15/20 mm thresholds are omitted: not crossable even with a bevel."""
    C = []
    # (name, plate height mm, bevel k, thetas, lats, pile condition): tuned-style (2 x 2) and held-out-style (1 x 2) approach sets
    for nm, hm, k, th, lt, jc in (('db_carpet_thin_5', 5.0, 4, [0, 20], [0.0, 0.1], 'pile_thin'),
                                  ('db_carpet_normal_10', 10.0, 6, [0, 20], [0.0, 0.1], 'pile_normal'),
                                  ('db_carpet_thin_7', 7.0, 4, [10], [-0.1, 0.05], 'pile_thin')):
        hh = hm / 1000.0
        bp = bevel_prim(0.2 - k * hh, 0.0, 0.0, 2.4, hh, k, 1.4)
        C.append(cell(nm, f'dev carpet edge {hm:g} mm, bevelled 1:{k}', 'devbevel', 'climb', [bp], [bevel_rect(bp)], thetas=th, lats=lt, conds=[jc]))
    for nm, hm, k, lt in (('db_door_6', 6.0, 4, [0.0, 0.08]), ('db_door_9', 9.0, 5, [-0.08, 0.04])):
        hh = hm / 1000.0
        bp = bevel_prim(-k * hh - 0.02, 0.0, 0.0, 0.9, hh, k, 0.04)
        walls = [dict(t='wall', x=0, y=0.85, yaw=0, sx=0.12, sy=0.8, sz=0.5), dict(t='wall', x=0, y=-0.85, yaw=0, sx=0.12, sy=0.8, sz=0.5), bp]
        C.append(cell(nm, f'dev door threshold {hm:g} mm, bevelled 1:{k}', 'devbevel', 'climb', walls,
                      [bevel_rect(bp), R(0, 0.85, 0, 0.12, 0.8, 0.5, 'ignore'), R(0, -0.85, 0, 0.12, 0.8, 0.5, 'ignore')], thetas=[0], lats=lt))
    for c in C:
        c['variant'] = 'base'
    return C


def build():
    C = []
    for g in ('tuned', 'heldout'):
        H = g == 'heldout'
        # --- cords and cables ------------------------------------------------------------
        r8, r4 = (0.0045, 0.0025) if H else (0.004, 0.002)
        yaw = D(17) if H else 0.0
        C.append(cell('cord8', 'cord 8-9 mm', g, 'obstacle', [dict(t='cable', x=0, y=0, yaw=yaw, r=r8, L=0.6)],
                      [R(0, 0, yaw, 2 * r8, 0.6, 2 * r8)]))
        C.append(cell('cord4', 'cord 4-5 mm (marginal)', g, 'obstacle', [dict(t='cable', x=0, y=0, yaw=yaw, r=r4, L=0.6)],
                      [R(0, 0, yaw, 2 * r4, 0.6, 2 * r4)]))
        py = D(90) if not H else D(80)
        C.append(cell('cord8_parallel', 'cord 8 mm parallel to path', g, 'obstacle',
                      [dict(t='cable', x=0, y=0, yaw=py, r=r8, L=0.7)], [R(0, 0, py, 2 * r8, 0.7, 2 * r8)],
                      thetas=[0] if not H else [10], lats=[0.0, 0.08] if not H else [0.04, -0.06]))
        rc, rw = (0.055, 0.006) if H else (0.065, 0.005)
        coil = [dict(t='cable', x=rc * math.cos(a), y=rc * math.sin(a), yaw=a + math.pi / 2, r=rw, L=2 * rc * math.sin(math.pi / 8) + 0.01)
                for a in [k * math.pi / 4 for k in range(8)]]
        C.append(cell('coil', 'coiled cable (10-12 mm)', g, 'obstacle', coil, [R(0, 0, 0, 2 * rc + 0.02, 2 * rc + 0.02, 2 * rw)]))
        # --- toys / small objects ---------------------------------------------------------
        rb = 0.03 if H else 0.025
        C.append(cell('ball', 'small ball (5-6 cm)', g, 'obstacle', [dict(t='sphere', x=0, y=0, r=rb)], [R(0, 0, 0, 2 * rb, 2 * rb, 2 * rb)]))
        bb = (0.04, 0.06, 0.04, D(25)) if H else (0.05, 0.05, 0.035, 0.0)
        C.append(cell('block', 'low block 3.5-4 cm', g, 'obstacle', [dict(t='box', x=0, y=0, yaw=bb[3], sx=bb[0], sy=bb[1], sz=bb[2])],
                      [R(0, 0, bb[3], bb[0], bb[1], bb[2])]))
        lg = (0.06, 0.10, 0.012, D(30)) if H else (0.08, 0.08, 0.010, 0.0)
        C.append(cell('lego_plate', 'flat plate 10-12 mm', g, 'obstacle', [dict(t='box', x=0, y=0, yaw=lg[3], sx=lg[0], sy=lg[1], sz=lg[2])],
                      [R(0, 0, lg[3], lg[0], lg[1], lg[2])]))
        bh = 0.03 if H else 0.025
        blob = [dict(t='cyl', x=0, y=0, r=0.045, h=bh), dict(t='cyl', x=0.03, y=0.02, r=0.03, h=bh * 0.8),
                dict(t='cyl', x=-0.03, y=0.03 if not H else -0.03, r=0.025, h=bh * 0.6)]
        C.append(cell('blob', 'pet-waste-like blob 2.5-3 cm', g, 'obstacle', blob, [R(0, 0, 0, 0.11, 0.10, bh)]))
        sk = (0.18, 0.09, 0.012, D(28)) if H else (0.20, 0.08, 0.015, 0.0)
        C.append(cell('sock_flat', 'flat clothing 12-15 mm', g, 'obstacle', [dict(t='box', x=0, y=0, yaw=sk[3], sx=sk[1], sy=sk[0], sz=sk[2])],
                      [R(0, 0, sk[3], sk[1], sk[0], sk[2])]))
        sk3 = (0.17, 0.08, 0.03, D(-30)) if H else (0.20, 0.08, 0.03, 0.0)
        C.append(cell('sock', 'sock 3 cm', g, 'obstacle', [dict(t='box', x=0, y=0, yaw=sk3[3], sx=sk3[1], sy=sk3[0], sz=sk3[2])],
                      [R(0, 0, sk3[3], sk3[1], sk3[0], sk3[2])]))
        for nm, yw in (('shoe_a', D(110) if H else 0.0), ('shoe_b', D(20) if H else D(45))):
            C.append(cell(nm, 'shoe 5-6 cm, other orientations', g, 'obstacle',
                          [dict(t='box', x=0, y=0, yaw=yw, sx=0.10 if not H else 0.09, sy=0.28 if not H else 0.25, sz=0.06 if not H else 0.05)],
                          [R(0, 0, yw, 0.10 if not H else 0.09, 0.28 if not H else 0.25, 0.06 if not H else 0.05)]))
        # --- thresholds / ramps (climbable) -------------------------------------------------
        for hh in ((0.015, 0.025) if H else (0.01, 0.02, 0.03)):
            C.append(cell(f'ramp_{int(hh*1000)}', f'ramp/threshold {int(hh*1000)} mm', g, 'climb',
                          [dict(t='ramp', x=0, y=0, h=hh)], [R(0.4, 0, 0, 0.8, 0.8, hh)], thetas=[0], lats=[0.0, 0.1] if not H else [-0.1, 0.05]))
        th = 0.02 if H else 0.015
        walls = [dict(t='wall', x=0, y=0.45 + 0.4, yaw=0, sx=0.12, sy=0.8, sz=0.5), dict(t='wall', x=0, y=-0.45 - 0.4, yaw=0, sx=0.12, sy=0.8, sz=0.5),
                 dict(t='box', x=0, y=0, yaw=0, sx=0.04, sy=0.9, sz=th)]
        C.append(cell('door_threshold', f'room-to-room threshold {int(th*1000)} mm', g, 'climb', walls,
                      [R(0, 0, 0, 0.04, 0.9, th), R(0, 0.85, 0, 0.12, 0.8, 0.5, 'ignore'), R(0, -0.85, 0, 0.12, 0.8, 0.5, 'ignore')],
                      thetas=[0], lats=[0.0, 0.08] if not H else [-0.08, 0.04]))
        # --- clutter -----------------------------------------------------------------------
        if not H:
            pr = [dict(t='box', x=0, y=-0.14, yaw=0, sx=0.08, sy=0.20, sz=0.03), dict(t='box', x=0.1, y=0.14, yaw=0, sx=0.10, sy=0.28, sz=0.06)]
            rr = [R(0, -0.14, 0, 0.08, 0.20, 0.03), R(0.1, 0.14, 0, 0.10, 0.28, 0.06)]
        else:
            pr = [dict(t='box', x=0, y=-0.12, yaw=D(10), sx=0.05, sy=0.05, sz=0.04), dict(t='box', x=0.08, y=0.12, yaw=D(-20), sx=0.08, sy=0.18, sz=0.03)]
            rr = [R(0, -0.12, D(10), 0.05, 0.05, 0.04), R(0.08, 0.12, D(-20), 0.08, 0.18, 0.03)]
        C.append(cell('pair', 'two obstacles close together', g, 'obstacle', pr, rr, lats=[0.0] if not H else [0.0, 0.03]))
        wk = (0.09, 0.25, 0.05, 0.0) if H else (0.08, 0.20, 0.03, 0.0)
        C.append(cell('wall_adjacent', 'obstacle against a wall', g, 'obstacle',
                      [dict(t='wall', x=0.22, y=0, yaw=0, sx=0.1, sy=1.6, sz=0.4), dict(t='box', x=0, y=0, yaw=0, sx=wk[0], sy=wk[1], sz=wk[2])],
                      [R(0, 0, 0, wk[0], wk[1], wk[2]), R(0.22, 0, 0, 0.1, 1.6, 0.4, 'ignore')]))
        sp, lr = (0.5, 0.03) if H else (0.38, 0.02)
        legs = [dict(t='cyl', x=a * sp / 2, y=b * sp / 2, r=lr, h=0.45) for a in (-1, 1) for b in (-1, 1)]
        C.append(cell('legs', 'chair/table legs (tall, LiDAR-visible control)', g, 'tall', legs, [R(0, 0, 0, sp + 2 * lr, sp + 2 * lr, 0.45)], thetas=[0, 30] if not H else [10, -25], lats=[0.0]))
        # --- surfaces -----------------------------------------------------------------------
        for nm, hh, jc in ((('carpet_thin', 0.007, 'pile_thin'), ('carpet_normal', 0.012, 'pile_normal'), ('carpet_thick', 0.016, 'pile_thick'))
                           if H else (('carpet_thin', 0.005, 'pile_thin'), ('carpet_normal', 0.010, 'pile_normal'), ('carpet_thick', 0.018, 'pile_thick'))):
            plate = dict(t='box', x=0.9, y=0, yaw=0, sx=1.4, sy=2.4, sz=hh)
            C.append(cell(nm + '_edge', f'{nm} step-up from hard floor ({int(hh*1000)} mm)', g, 'climb', [plate], [R(0.9, 0, 0, 1.4, 2.4, hh)],
                          thetas=[0, 20] if not H else [10], lats=[0.0, 0.1] if not H else [-0.1, 0.05], conds=[jc]))
            big = dict(t='box', x=0, y=0, yaw=0, sx=5.0, sy=5.0, sz=hh)
            C.append(cell(nm + '_sock', f'sock on {nm} ({int(hh*1000)} mm pile)', g, 'obstacle',
                          [big, dict(t='box', x=0, y=0, yaw=0, sx=0.08, sy=0.20, sz=0.03, z0=hh)],
                          [R(0, 0, 0, 0.08, 0.20, 0.03)], thetas=[0, 30] if not H else [15, -20], lats=[0.0, 0.08] if not H else [-0.1, 0.04],
                          floor_z=hh, conds=[jc]))
            C.append(cell(nm + '_cord', f'cord 8 mm on {nm}', g, 'obstacle',
                          [big, dict(t='cable', x=0, y=0, yaw=0, r=0.004, L=0.6, z0=hh)], [R(0, 0, 0, 0.008, 0.6, 0.008)],
                          thetas=[0, 30] if not H else [15, -20], lats=[0.0, 0.08] if not H else [-0.1, 0.04], floor_z=hh, conds=[jc]))
        gap, tt, pitch = (0.003, 0.002, 0.45) if H else (0.004, 0.003, 0.30)
        tiles = [dict(t='box', x=-1.2 + i * pitch, y=-0.6 + j * pitch, yaw=0, sx=pitch - gap, sy=pitch - gap, sz=tt)
                 for i in range(int(2.8 / pitch) + 1) for j in range(int(1.4 / pitch) + 1)]
        C.append(cell('tile_grout', f'tile floor, grout {int(gap*1000)} mm gaps, {int(tt*1000)} mm lips', g, 'trap', tiles,
                      [R(0, 0, 0, 2.8, 1.4, tt)], thetas=[0] if not H else [12], lats=[0.0, 0.1]))
        for a in ((0.7, 1.5) if H else (0.5, 1.0, 2.0)):
            C.append(cell(f'slope_{a}', f'floor slope {a} deg + sock', g, 'obstacle',
                          [dict(t='slopeplate', x=0, y=0, sx=6.0, sy=3.0), dict(t='box', x=0, y=0, yaw=0, sx=0.08, sy=0.20, sz=0.03, z0='slope')],
                          [R(0, 0, 0, 0.08, 0.20, 0.03)], thetas=[0], lats=[-0.06, 0.06], slope_deg=a))
        C.append(cell('slope_gradient', 'slow 2 deg gradient, nothing on it', g, 'trap', [dict(t='slopeplate', x=0, y=0, sx=6.0, sy=3.0)],
                      [R(0, 0, 0, 4.0, 1.0, 0.0)], thetas=[0], lats=[0.0], slope_deg=1.5 if H else 2.0))
    # --- situations on existing physical cells (no new geometry) ------------------------------
    extra = []
    for c in C:
        if c['name'] in ('sock', 'cord8', 'shoe_a'):
            held = c['group'] == 'heldout'
            c2 = dict(c)
            c2['conds'] = ['ideal']
            spd = [0.15, 0.35] if held else [0.1, 0.3, 0.4]
            c2['speeds'] = spd
            c2['thetas'] = [0, 30] if not held else [15, -20]
            c2['lats'] = [0.0] if not held else [-0.05]
            c2['variant'] = 'speed'
            extra.append(c2)
            conds = ['noise_2x', 'noise_range_1.5pct', 'dropout_5', 'dropout_10', 'dark_obj_50', 'mount_dz_+3mm', 'mount_dz_-3mm',
                     'mount_pitch_+2deg', 'mount_pitch_-2deg', 'mount_roll_+2deg', 'xtalk_4cols', 'dust_0.5', 'ambient_0.5',
                     'ambient_1.0', 'glossy_floor']
            c3 = dict(c)
            c3['conds'] = conds
            c3['speeds'] = [0.25] if held else [0.2]
            c3['thetas'] = [0, 30] if not held else [15, -20]
            c3['lats'] = [0.0] if not held else [-0.05]
            c3['variant'] = 'degraded'
            extra.append(c3)
    KEY = {'cord8', 'cord4', 'coil', 'ball', 'block', 'lego_plate', 'blob', 'sock_flat', 'sock', 'shoe_a', 'shoe_b', 'pair', 'wall_adjacent'}
    for c in C:
        c.setdefault('variant', 'base')
        if c['name'] not in KEY:                     # keep the matrix small: one approach angle
            c['thetas'] = c['thetas'][:1]
    # trimmed degradation / speed sets (time budget: a full closed-loop trial costs ~30 s wall)
    DEG = ['noise_range_1.5pct', 'dropout_10', 'dark_obj_50', 'mount_dz_+3mm', 'mount_pitch_-2deg',
           'xtalk_4cols', 'dust_0.5', 'ambient_1.0', 'glossy_floor']
    ex2 = []
    for c in extra:
        if c['name'] not in ('sock', 'cord8'):
            continue
        c = dict(c)
        c['thetas'] = c['thetas'][:1]
        if c['variant'] == 'degraded':
            c['conds'] = DEG
        else:
            c['speeds'] = [0.1, 0.4] if c['group'] == 'tuned' else [0.15, 0.35]
        ex2.append(c)
    return C + ex2          # climb2_cells() is deliberately NOT appended: the held-out generator derives from build()


if __name__ == '__main__':
    cs = build()
    n = 0
    for c in cs:
        k = len(c['thetas']) * len(c['lats']) * len(c['speeds']) * len(c['conds'])
        n += k
    print(len(cs), 'cells/variants,', n, 'trials')
    for g in ('tuned', 'heldout'):
        print(g, sum(len(c['thetas']) * len(c['lats']) * len(c['speeds']) * len(c['conds']) for c in cs if c['group'] == g))
