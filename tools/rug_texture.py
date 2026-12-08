"""Static (world-fixed) rug pile texture for the two-board zone sensor sim.  Exploration; default OFF.

Why: the degrade-layer pile conditions (degrade.py pile_*) redraw independent jitter every frame, so any "must persist" rule rejects them for
the wrong reason, and their floor mask assumes the old 46 mm mount (at 76 mm it also jitters low objects and hard floor).  Real pile is
spatially fixed tufts on the RUG only.

What: before zone aggregation, every dense sub-ray hit that lands on a rug footprint (world-json rects with role 'ignore' and 2-20 mm height,
i.e. the bevelled rug plates of the rug worlds) and is not inside a target object's footprint is raised by f(x, y) >= 0, a fixed smooth
random field (tufts) in WORLD coordinates: f = amp * max(0, n(x, y)), n = sum of `waves` cosines (random directions, wavelengths in
[lmin, lmax]) normalised to unit RMS.  Raising a hit by f shortens its range by f / sin(down angle).  Same field every frame and every run
(seed), so the texture moves with the world, not with the robot.

Env OOMWOO_RUG_TEXTURE: '' / off = disabled; 'amp=0.004,lmin=0.02,lmax=0.06,waves=8,seed=1' (amp in m; defaults shown).
Geometry: board b (right side=-1, left +1) sits in tof_front_link at (0, side*sep/2, 0) yawed side*yaw; tof_front_link in base at
(link_x, 0, link_z) pitched `pitch` (zone_world.launch.py); base on the floor 13 mm above it.  Robot pose = harness truth (x, y, yaw);
robot tilt and base height on the rug are ignored (texture is only needed to be static and on the rug).
"""
import math
import os

import numpy as np


def parse(s):
    s = (s or '').strip()
    if not s or s.lower() in ('0', 'off', 'none', 'false'):
        return None
    kv = dict(amp=0.004, lmin=0.02, lmax=0.06, waves=8, seed=1)
    if s.lower() not in ('1', 'on', 'true'):
        for part in s.split(','):
            k, _, v = part.partition('=')
            k = k.strip()
            if k not in kv:
                raise ValueError(f'OOMWOO_RUG_TEXTURE: unknown key {k!r}')
            kv[k] = int(v) if k in ('waves', 'seed') else float(v)
    return kv


class RugTexture:
    def __init__(self, spec, world, yaw_deg=30.0, sep=0.025, h_mm=76.0, pitch_deg=0.0, link_x=0.1745):
        self.s = spec
        rng = np.random.default_rng(int(spec['seed']))
        n = int(spec['waves'])
        ang = rng.uniform(0, math.pi, n)
        lam = rng.uniform(spec['lmin'], spec['lmax'], n)
        self.k = np.stack([np.cos(ang), np.sin(ang)], 1) * (2 * math.pi / lam)[:, None]
        self.ph = rng.uniform(0, 2 * math.pi, n)
        self.norm = math.sqrt(2.0 / n)
        self.rugs, self.items = [], []
        for c in (world or {}).get('cells', []):
            for r in c.get('rects', []):
                low = 0.002 <= r.get('h', 0) <= 0.020
                if low and (r.get('role') == 'ignore' or (r.get('role') == 'target' and min(r['sx'], r['sy']) >= 0.5)):
                    self.rugs.append(r)      # rugtex (empty-rug climb world) labels its rug 'target': a big low plate is a rug, not an item
                elif r.get('role') == 'target':
                    self.items.append(r)
        self.yaw, self.sep = math.radians(yaw_deg), sep
        self.link = np.array([link_x, 0.0, h_mm / 1000.0 - 0.013])
        p = math.radians(pitch_deg)
        self.Rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])

    def field(self, x, y):
        n = np.cos(np.outer(x, self.k[:, 0]) + np.outer(y, self.k[:, 1]) + self.ph).sum(1) * self.norm
        return self.s['amp'] * np.maximum(0.0, n)

    @staticmethod
    def _inside(x, y, r, pad=0.0):
        c, s = math.cos(r['yaw']), math.sin(r['yaw'])
        dx, dy = x - r['x'], y - r['y']
        a, b = c * dx + s * dy, -s * dx + c * dy
        return (np.abs(a) <= r['sx'] / 2 + pad) & (np.abs(b) <= r['sy'] / 2 + pad)

    def apply(self, dense, pose):
        """dense = (dense_right, dense_left), each (N,3) in its own board frame; pose = (x, y, yaw) truth -> modified copies (same shapes)."""
        if pose is None or not self.rugs:
            return dense
        px, py, pyaw = pose
        cyw, syw = math.cos(pyaw), math.sin(pyaw)
        out = []
        for side, d in ((-1, dense[0]), (1, dense[1])):
            d = np.array(d, float)
            r = np.linalg.norm(d, axis=1)
            ok = np.isfinite(r) & (r > 0)
            u = np.where(ok[:, None], d / np.where(ok, r, 1.0)[:, None], 0.0)
            by = side * self.yaw
            Rz = np.array([[math.cos(by), -math.sin(by), 0], [math.sin(by), math.cos(by), 0], [0, 0, 1]])
            R = self.Rp @ Rz
            o = self.link + self.Rp @ np.array([0.0, side * self.sep / 2, 0.0])
            ub = u @ R.T
            pb = o + ub * np.where(ok, r, 0.0)[:, None]
            wx = px + cyw * pb[:, 0] - syw * pb[:, 1]
            wy = py + syw * pb[:, 0] + cyw * pb[:, 1]
            near_floor = ok & (pb[:, 2] < -0.013 + 0.026) & (pb[:, 2] > -0.013 - 0.008)
            on = np.zeros(len(d), bool)
            for rr in self.rugs:
                on |= self._inside(wx, wy, rr)
            for it in self.items:
                on &= ~self._inside(wx, wy, it, 0.01)
            m = near_floor & on
            if m.any():
                down = np.maximum(-ub[m, 2], 0.05)
                f = self.field(wx[m], wy[m])
                d[m] = u[m] * np.maximum(0.02, r[m] - f / down)[:, None]      # only the textured hits change
            out.append(d)
        return tuple(out)


def from_env(world, zone_spec_env=None):
    s = parse(os.environ.get('OOMWOO_RUG_TEXTURE', ''))
    if s is None:
        return None
    import zone_sensor
    lay = zone_sensor.layout_from_env(zone_spec_env)
    kw = {}
    if lay:
        kw = dict(yaw_deg=lay['yaw'], sep=lay['sep'], h_mm=lay['h'], pitch_deg=lay['pitch'])
    return RugTexture(s, world, **kw)
