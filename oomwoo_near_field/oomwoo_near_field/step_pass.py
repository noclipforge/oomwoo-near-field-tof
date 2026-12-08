# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in 'climbable step' pass for the near-field detector.  Pure numpy, no ROS.

EXPLORATORY, default OFF (env OOMWOO_STEP_PASS; not a Params field, so the pinned profile hashes are untouched; core.py is not edited).

Problem: the stock detector stops in front of every rug edge and door threshold, even a bevelled 4.5 mm one (76 mm mount: 37 of 38
crossable climbs refused).  The marks come from the far rows, which read a low edge 3-5 mm too high, so no height threshold separates a
rug edge from a low obstacle.  The rows that measure floor height well (the steep rows) only reach ~0.1 m past an edge at the moment the
stock gate fires, so the decision cannot be made there.

Rule (hold, then confirm):
  * a LOW WIDE BAND = connected marked cells (links <= link) all <= h_cap high whose lateral span is >= band_w (a rug edge, a threshold,
    a cord lying across the path; a toy or a sock is narrower).  Cells taller than h_cap are never touched.
  * band cells farther than hold_clear (footprint clearance) are withheld from the reported cells / stop gate;
  * once a band cell is within hold_clear, the steep-row height map (odom grid, short memory) must show RAISED floor behind it
    (s0..s1 along the robot->cell direction, +-lat across; >= n_behind cells, median >= d_lo): then it is a step and is dropped, and
    its odom cell is latched as 'step' for latch_ttl (so it stays dropped while the robot climbs);  otherwise it is released to the gate
    (the robot stops at <= hold_clear instead of 0.25 m: a cord is still stopped for, later).
Nothing else changes: the floor fit, marking, clearing and memory are the core's.

Spec (env OOMWOO_STEP_PASS): '' / 0 / off = disabled; 'on' = defaults, or comma-separated k=v of the fields of StepSpec.
Parameters come from robot geometry / spec (footprint, climb limit, stop distance) and the steep-row noise, never from object outcomes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from .core import NearFieldDetector, Result


@dataclass
class StepSpec:
    h_cap: float = 0.020        # [m] band cells must all be <= this (marked height; far rows read a 10 mm edge up to ~20 mm)
    band_w: float = 0.25        # [m] lateral span that makes a band (~70 % of the 0.349 m footprint)
    link: float = 0.08          # [m] cells closer than this in range belong to one band ...
    link_deg: float = 10.0      # [deg] ... if their bearings differ by at most this (zone columns are 7.5 deg apart)
    absorb: float = 0.15        # [m] stray low cells this close to a band join it (withheld / confirmed like the band; never dropped without raised floor)
    hold_clear: float = 0.10    # [m] footprint clearance at which a band must be confirmed or released
    d_lo: float = 0.0015        # [m] median steep-row height behind the cell that counts as raised floor (steep-row noise ~1 mm)
    d_hi: float = 0.014         # [m] ... and at most this (higher = not a climbable step)
    s0: float = 0.03            # [m] look-behind window starts this far behind the cell (skip the object's own top)
    s1: float = 0.15            # [m] ... and ends here
    lat: float = 0.08           # [m] half-width of the look-behind strip
    n_behind: int = 3           # height-map cells needed in the window
    el_max: float = -8.0        # [deg] rays steeper than this feed the height map (rows 0-2 of a level 76 mm mount)
    r_max: float = 0.60         # [m] sensor range limit of those rays
    cell: float = 0.02          # [m] height-map grid
    ttl: float = 2.0            # [s] height-map memory
    latch_ttl: float = 3.0      # [s] a confirmed step cell stays dropped this long
    region_depth: float = 0.8   # [m] a confirmed step opens a RUG REGION from its edge this far onward ...
    region_margin: float = 0.005  # [m] ... inside which only cells within this of the confirmed rug level are rug surface (an object on the rug stands out)
    region_side: float = 0.3    # [m] ... and this far beyond the band's ends along the edge
    region_infl: float = 0.004  # [m] far-row reading of a flat raised surface above its steep-row level (measured on the design climbs: ~+4 mm)
    region_ttl: float = 6.0     # [s] ... for this long, counted from the confirmation
    depth_min: float = 0.04     # [m] raised height-map cells behind a band cell must span this much depth (floor continues; an object top does not)
    n_conf: int = 2             # band cells that must confirm (or all due cells if fewer)
    freeze_max: float = 3.0     # [s] the frozen floor reference expires after this (then the height map is cleared)
    att_jump_deg: float = 1.0   # [deg] attitude change while frozen that invalidates the height map (the robot started to climb)
    bump_r: float = 0.04        # [m] VETO: a cell is never dropped if the steep rows see a bump at it: a height-map cell within bump_r ...
    bump_h: float = 0.004       # [m] ... at least this above the local surface (median of the height map 0.06-0.16 m around it)


def parse_spec(s) -> Optional[StepSpec]:
    if isinstance(s, StepSpec):
        return s
    s = (s or '').strip()
    if s.lower() in ('', '0', 'off', 'none', 'false'):
        return None
    if s.lower() in ('1', 'on', 'true', 'default'):
        return StepSpec()
    names = {f.name for f in fields(StepSpec)}
    kw = {}
    for part in s.split(','):
        k, _, v = part.partition('=')
        k = k.strip()
        if k not in names:
            raise ValueError(f'OOMWOO_STEP_PASS: unknown key {k!r}; known: {sorted(names)}')
        kw[k] = int(v) if k in ('n_behind', 'n_conf') else float(v)
    return StepSpec(**kw)


def _bands(xy, link, link_deg=None):
    """connected components of points xy (n,2, base frame) -> label array.  Linked: |range diff| <= link and |bearing diff| <= link_deg
    (zone columns are an angular grid, so neighbours along an edge are farther apart the farther the edge); link_deg None = plain distance."""
    n = len(xy)
    lab = -np.ones(n, int)
    if link_deg is None:
        D2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1) <= link * link
    else:
        r = np.hypot(xy[:, 0], xy[:, 1])
        th = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        D2 = (np.abs(r[:, None] - r[None, :]) <= link) & (np.abs(th[:, None] - th[None, :]) <= link_deg)
    k = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = k
        while stack:
            j = stack.pop()
            for m in np.nonzero(D2[j] & (lab < 0))[0]:
                lab[m] = k
                stack.append(m)
        k += 1
    return lab


class StepPassMixin:
    """Mix in BEFORE a NearFieldDetector class: class X(StepPassMixin, NearFieldDetector)."""

    def _sp_init(self, step):
        self.ss = parse_spec(step)          # None = disabled: the mixin is a pass-through
        self._sp_clear()

    def _sp_clear(self):
        self._hm = {}
        self._latch = {}
        self._band = {}
        self._regions = []          # [ox, oy, ex, ey, nx, ny, a0, a1, t]: origin on the edge, edge unit vector, normal (away), along-edge extent
        self._c_ref = None          # floor height frozen while a band is in view (the fit climbs onto the rug before the robot does)
        self._band_active = False
        self._freeze = None         # (t0, a, b) while the floor reference is frozen
        self._sp_pose = None
        self._sp_pts = None
        self.step_info = {}

    def reset(self):
        super().reset()
        self._sp_clear()

    def _fit_floor(self, pb, el, rng):
        self._sp_pts = (pb, el, rng)
        return super()._fit_floor(pb, el, rng)

    def _hm_update(self, pose, t, fit_ok):
        ss = self.ss
        px, py, yaw = pose
        cy, sy = math.cos(yaw), math.sin(yaw)
        pb, el, rng = self._sp_pts
        self._sp_pts = None
        c, a, b = self.plane
        if self._c_ref is None or not self._band_active:
            self._c_ref, self._freeze = c, None
        else:
            if self._freeze is None:
                self._freeze = (t, a, b)
            tilt = math.degrees(max(abs(math.atan(a) - math.atan(self._freeze[1])), abs(math.atan(b) - math.atan(self._freeze[2]))))
            if t - self._freeze[0] > ss.freeze_max or tilt > ss.att_jump_deg:
                self._hm = {}                         # samples taken against a reference that no longer holds
                self._c_ref, self._freeze = c, (t, a, b)
        c = self._c_ref
        sel = (el < ss.el_max) & (rng < ss.r_max)
        if sel.any() and fit_ok:
            P = pb[sel]
            h = P[:, 2] - (c + a * P[:, 0] + b * P[:, 1])
            k = (h > -0.01) & (h < ss.d_hi + 0.006)          # floor-like returns only; a tall object is not floor
            P, h = P[k], h[k]
            ox = px + cy * P[:, 0] - sy * P[:, 1]
            oy = py + sy * P[:, 0] + cy * P[:, 1]
            for i, j, hh in zip(np.floor(ox / ss.cell).astype(int).tolist(), np.floor(oy / ss.cell).astype(int).tolist(), h.tolist()):
                v = self._hm.get((i, j))
                if v is None:
                    self._hm[(i, j)] = [hh, t]
                else:
                    v[0] = 0.5 * v[0] + 0.5 * hh
                    v[1] = t
        for kk in [kk for kk, v in self._hm.items() if t - v[1] > ss.ttl]:
            del self._hm[kk]
        for kk in [kk for kk, v in self._latch.items() if t - v > ss.latch_ttl]:
            del self._latch[kk]
        for kk in [kk for kk, v in self._band.items() if t - v > ss.latch_ttl]:
            del self._band[kk]
        self._regions = [g for g in self._regions if t - g[8] <= ss.region_ttl]

    def _add_region(self, bxo, byo, px, py, t, level):
        if len(bxo) < 2:
            return
        P = np.column_stack([bxo, byo])
        m = P.mean(axis=0)
        u, sv, vt = np.linalg.svd(P - m, full_matrices=False)
        e = vt[0]
        nrm = np.array([-e[1], e[0]])
        if np.dot(m - np.array([px, py]), nrm) < 0:
            nrm = -nrm                                  # normal points away from the robot (onto the step)
        al = (P - m) @ e
        nm0 = float(((P - m) @ nrm).min())              # the nearest band cell defines the edge
        o = m + nrm * nm0
        self._regions.append([o[0], o[1], e[0], e[1], nrm[0], nrm[1], float(al.min()), float(al.max()), t, level])
        self._regions = self._regions[-4:]

    def _finish(self, obs_live, floor_pts, pose, t, fit_info) -> Result:
        res = super()._finish(obs_live, floor_pts, pose, t, fit_info)
        if self.ss is None:
            return res
        self.step_info = {'withheld': 0, 'dropped': 0, 'released': 0}
        if pose is not None and self._sp_pose is not None and math.hypot(pose[0] - self._sp_pose[0], pose[1] - self._sp_pose[1]) > self.p.jump_dist:
            self._sp_clear()                          # odometry jump: the core cleared its memory, so must we
            self.step_info = {'withheld': 0, 'dropped': 0, 'released': 0, 'reset': 'odom_jump'}
        self._sp_pose = pose
        if res.health is not None and res.health.get('status') == 'degraded':
            self._sp_clear()                          # the core forgot its cells (blocked / dead sensor): forget the step state too
            return res
        if pose is None or self._sp_pts is None:
            return res
        ss = self.ss
        self._hm_update(pose, t, bool(fit_info.get('ok')))
        cells = res.cells
        if len(cells) == 0:
            self._band_active = False
            return res
        px, py, yaw = pose
        cy, sy = math.cos(yaw), math.sin(yaw)
        x, y, hc = cells[:, 0], cells[:, 1], cells[:, 3]
        ox = px + cy * x - sy * y
        oy = py + sy * x + cy * y
        okey = list(zip(np.floor(ox / ss.cell).astype(int).tolist(), np.floor(oy / ss.cell).astype(int).tolist()))
        keep = np.ones(len(cells), bool)
        wh = np.zeros(len(cells), bool)              # withheld (not dropped): never vetoed, they wait for the hold distance
        # cells of a confirmed band (exact odom cell, latched at confirmation, never inherited) and low cells in its edge strip
        latched = np.array([hc[n] <= ss.h_cap and k in self._latch for n, k in enumerate(okey)]) if self._latch else np.zeros(len(cells), bool)
        inreg = np.zeros(len(cells), bool)
        if self._regions:
            for g in self._regions:
                rx, ry = ox - g[0], oy - g[1]
                al, nm = rx * g[2] + ry * g[3], rx * g[4] + ry * g[5]
                inreg |= (hc <= min(ss.h_cap, g[9] + ss.region_margin + ss.region_infl)) & (al >= g[6] - ss.region_side) & (al <= g[7] + ss.region_side) & (nm >= -0.03) & (nm <= ss.region_depth)
        latched |= inreg
        keep[latched] = False
        self.step_info['latched'] = int(latched.sum())
        # ---- low wide bands among the remaining cells
        low = np.nonzero(keep & (hc <= ss.h_cap) & (x > 0))[0]
        if len(low) >= 2:
            lab = _bands(cells[low, :2], ss.link, ss.link_deg)
            if self._hm:
                K = np.array(list(self._hm.keys()), float)
                hv = np.array([v[0] for v in self._hm.values()], float)
                gx, gy = (K[:, 0] + 0.5) * ss.cell - px, (K[:, 1] + 0.5) * ss.cell - py
                bx, by = cy * gx + sy * gy, -sy * gx + cy * gy
            tall = np.nonzero(hc > ss.h_cap)[0]
            rl, tl = np.hypot(x[low], y[low]), np.degrees(np.arctan2(y[low], x[low]))
            inband = np.array([any((okey[n][0] + di, okey[n][1] + dj) in self._band for di in (-1, 0, 1) for dj in (-1, 0, 1)) for n in low])
            for L in range(lab.max() + 1):
                m = lab == L
                idx = low[m]
                # wide now, or (part of) a band that was wide in an earlier frame: the near end of an edge shows fewer columns
                if np.ptp(y[idx]) + ss.cell < ss.band_w and not inband[m].any():
                    continue
                # a band must not touch a taller cell (an object with low skirt cells is an object)
                if len(tall) and (((cells[tall, None, 0] - x[None, idx]) ** 2 + (cells[tall, None, 1] - y[None, idx]) ** 2).min(axis=0) <= ss.link ** 2).any():
                    continue
                # absorb stray low cells next to the band (the outer zone columns are sparse): same range band, within 2 x link_deg
                near = (~m) & ((((x[low, None] - x[None, idx]) ** 2 + (y[low, None] - y[None, idx]) ** 2) <= ss.absorb ** 2).any(axis=1)
                               | ((np.abs(rl[:, None] - rl[None, m]) <= ss.link) & (np.abs(tl[:, None] - tl[None, m]) <= 2 * ss.link_deg)).any(axis=1))
                # ... and low cells on the band's edge line extended sideways (the outer columns see the ends of an edge beside the robot)
                if len(idx) >= 3:
                    Q = cells[idx, :2]
                    mq = Q.mean(axis=0)
                    e = np.linalg.svd(Q - mq, full_matrices=False)[2][0]
                    nq = np.array([-e[1], e[0]])
                    alq = (Q - mq) @ e
                    R = cells[low, :2] - mq
                    online = (~m) & (~near) & (np.abs(R @ nq) <= ss.link) & (R @ e >= alq.min() - ss.region_side) & (R @ e <= alq.max() + ss.region_side)
                    near = near | online
                idx = np.concatenate([idx, low[near]])
                nq_ = None
                if len(idx) >= 3:
                    Q = cells[idx, :2]
                    e_ = np.linalg.svd(Q - Q.mean(axis=0), full_matrices=False)[2][0]
                    nq_ = np.array([-e_[1], e_[0]])
                    if np.dot(Q.mean(axis=0), nq_) < 0:
                        nq_ = -nq_                    # away from the robot
                # band-level confirmation: one confirmed cell (now, or latched earlier in this band) confirms the band; cells the steep
                # rows cannot see behind (beside the robot) inherit it.  Unconfirmed cells inside hold_clear are released to the gate.
                prior = any(okey[n] in self._latch for n in idx)        # this band was confirmed before (exact cells)
                n_ok = 0
                lv = []
                due = []
                for n in idx:
                    self._band[okey[n]] = t
                    if not keep[n]:
                        continue
                    d = math.hypot(x[n], y[n])
                    if d - self.p.base_radius > ss.hold_clear:
                        keep[n] = False
                        wh[n] = True
                        self.step_info['withheld'] += 1
                        continue
                    due.append(n)
                    if self._hm and fit_info.get('ok'):
                        ux, uy = (nq_[0], nq_[1]) if nq_ is not None else (x[n] / d, y[n] / d)     # look along the edge normal
                        sv = (bx - x[n]) * ux + (by - y[n]) * uy
                        l_ = np.abs(-(bx - x[n]) * uy + (by - y[n]) * ux)
                        w = (sv >= ss.s0) & (sv <= ss.s1) & (l_ <= ss.lat)
                        med = float(np.median(hv[w])) if w.any() else float('nan')
                        rw = w & (hv >= ss.d_lo) & (hv <= ss.d_hi)
                        deep = float(np.ptp(sv[rw])) if rw.sum() >= 2 else 0.0
                        if w.sum() >= ss.n_behind and ss.d_lo <= med <= ss.d_hi and deep >= ss.depth_min:
                            n_ok += 1
                            lv.append(float(np.percentile(hv[rw], 75)))
                        else:
                            self.step_info['last_release'] = (int(w.sum()), round(1000 * med, 2), round(float(x[n]), 3), round(float(y[n]), 3))
                conf = prior or (n_ok >= min(ss.n_conf, len(due)) and n_ok > 0)
                if conf and not prior:
                    for n in idx:
                        self._latch[okey[n]] = t          # the whole band is a step: its far, withheld cells too
                    self._add_region(ox[idx], oy[idx], px, py, t, float(np.median(lv)) if lv else ss.d_lo)
                for n in due:
                    if conf:
                        keep[n] = False
                        self._latch[okey[n]] = t
                        self.step_info['dropped'] += 1
                    else:
                        self.step_info['released'] += 1
        self._band_active = bool(self.step_info['withheld'] or self.step_info['dropped'] or latched.any())
        # ---- veto: a dropped cell comes back if the accurate steep rows see a local bump at it (a cord or a
        # low object on the floor or on the rug), or, outside a rug region, plain floor behind it (a cord in front of a rug edge)
        drop = np.nonzero(~keep & ~wh)[0]
        if len(drop) and self._hm:
            K = np.array(list(self._hm.keys()), float)
            hv = np.array([v[0] for v in self._hm.values()], float)
            gx, gy = (K[:, 0] + 0.5) * ss.cell - px, (K[:, 1] + 0.5) * ss.cell - py
            bx, by = cy * gx + sy * gy, -sy * gx + cy * gy
            nv = 0
            for n in drop:
                dd = np.hypot(bx - x[n], by - y[n])
                ring = (dd >= 0.06) & (dd <= 0.16)
                near = dd <= ss.bump_r
                veto = False
                if ring.sum() >= 3 and near.any():
                    veto = float(hv[near].max()) >= float(np.median(hv[ring])) + ss.bump_h
                if not veto and not inreg[n]:
                    d = math.hypot(x[n], y[n])
                    ux, uy = x[n] / d, y[n] / d
                    sv = (bx - x[n]) * ux + (by - y[n]) * uy
                    l_ = np.abs(-(bx - x[n]) * uy + (by - y[n]) * ux)
                    w = (sv >= ss.s0) & (sv <= ss.s1) & (l_ <= ss.lat)
                    veto = bool(w.sum() >= ss.n_behind and float(np.median(hv[w])) < ss.d_lo)
                if veto:
                    keep[n] = True
                    nv += 1
            self.step_info['vetoed'] = nv
        self.step_info['c_ref_mm'] = round(float(1000 * (self._c_ref - self.plane[0])), 2) if self._c_ref is not None else None
        if keep.all():
            return res
        cells = cells[keep]
        return Result(res.floor, res.obstacle_live, res.floor_pts, cells, self._nearest(cells), n_points=res.n_points, health=res.health)


class StepPassDetector(StepPassMixin, NearFieldDetector):
    def __init__(self, params=None, T_base_sensor=None, zone_model=None, step=None):
        super().__init__(params, T_base_sensor, zone_model)
        self._sp_init(step)


def make_step_class(base):
    """StepPass on top of another detector class (e.g. robust_floor.RobustFloorDetector): X(*args, step=<spec>, **base_kwargs)."""
    def __init__(self, *a, step=None, **k):
        base.__init__(self, *a, **k)
        self._sp_init(step)
    return type('StepPass' + base.__name__, (StepPassMixin, base), {'__init__': __init__})
