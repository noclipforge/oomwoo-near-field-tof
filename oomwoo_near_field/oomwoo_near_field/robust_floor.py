# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in robust floor / attitude self-calibration for the near-field detector.  Pure numpy, no ROS.

EXPLORATORY, default OFF (env OOMWOO_ROBUST_FLOOR; not a Params field, so the pinned profile hashes are untouched; core.py is not edited).

Problem: with an IMU the detector fits only the floor HEIGHT and takes the slopes from the IMU.  A fixed pitch / roll
error of 0.5 deg then tilts the plane by 3-4 mm at the wide, far zones (lever arm 0.3 m forward, 0.47 m sideways at the 76 mm mount), which
puts the marginal grazing-row zones above the 8-10 mm threshold: spurious obstacle cells that approach the stop gate as the robot drives.

What this adds (a subclass; nothing changes unless it is created):
  * floor-wide slope estimate: every frame a robust (Tukey, 6 mm scale) weighted regression of the floor-looking zones (rows 0-3) on [1, x, y],
    with a ridge prior toward the IMU slopes (prior_deg) and per-row noise weights (1/sigma_row^2, measured 1.7/1.3/1.05/2.1 mm incl. the
    per-zone offsets).  Objects >= 10 mm are outliers of this fit, not part of it.
  * the slope correction `self._off` (the same mechanism att_adapt uses; att_adapt must be off) tracks that estimate with gain `alpha`
    (slow: ~2 s, a steady-offset self-calibration; fast: re-fit within 1-2 frames), clipped to +-max_deg, frozen while an obstacle of
    >= freeze_h is in the live cloud, and (slow) while the IMU attitude changes quickly.
  * optional hold-off: a quick IMU attitude change (> hold_deg between frames) distrusts low evidence for `holdoff` seconds (the existing
    'unstable' state: only points >= h_unstable are used).
  * optional persistence: cells lower than gate_h need >= gate_hits hits before they may be the nearest obstacle (the stop gate).

Spec (env OOMWOO_ROBUST_FLOOR): '' / 0 / off = disabled; 'slow' | 'fast' | 'on' (= slow) or comma-separated k=v:
  mode=slow|fast|none, alpha=<gain per frame>, max_deg=1.5, prior_deg=1.0, gate=0.006, freeze_h=0.02, rate_deg=0.4 (slow-mode freeze),
  holdoff=<s, default 0 = off>, hold_deg=0.5, gate_hits=<int, default 0 = off>, gate_h=0.02,
  row3_h=<m, default 0 = off> (zones of the grazing row 3 may only mark obstacle points >= this height: the far row turns 0.5 deg of tilt error into
  ~4 mm and its 8 mm short-range check into a false mark; the steeper rows 0-2 keep the 8-10 mm sensitivity),
  clear_cells=<n, default 0 = off> (a floor point also clears the marked cells within +-n grid cells, not only its own 2 cm cell: core.py never
  clears a false mark that the floor point lands next to),
  zone_cal=1 (learn the fixed per-zone height offset of the floor-looking zones on clear floor: slow EMA, only from residuals < 5 mm with no
  candidate in view; subtracted before the fit),
  distinct=1 (a cell group is confirmed only by evidence from >= min_hits DISTINCT frames: core.py sums the hit counters of all cells within
  support_radius, so two neighbouring cells marked in ONE frame confirm each other and then live for ttl = 4 s; here the support is the number
  of distinct frames among them, and a clearing hit also drops the oldest frame id)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .core import NearFieldDetector

ROW_SIGMA = np.array([1.7e-3, 1.3e-3, 1.05e-3, 2.1e-3])      # per-row sigma of the floor height residual (noise + per-zone offset), rows 0-3


@dataclass
class RobustSpec:
    mode: str = 'slow'
    alpha: Optional[float] = None
    max_deg: float = 1.5
    prior_deg: float = 1.0
    gate: float = 0.006
    freeze_h: float = 0.02
    rate_deg: float = 0.4
    holdoff: float = 0.0
    hold_deg: float = 0.5
    gate_hits: int = 0
    gate_h: float = 0.02
    distinct: int = 0
    row3_h: float = 0.0
    clear_cells: int = 0
    zone_cal: int = 0
    zone_alpha: float = 0.02

    def gain(self):
        return self.alpha if self.alpha is not None else (0.04 if self.mode == 'slow' else 0.7)


def parse_spec(spec: str) -> Optional[RobustSpec]:
    s = (spec or '').strip().lower().replace(' ', '')
    if s in ('', '0', 'off', 'none'):
        return None
    if s in ('1', 'on'):
        return RobustSpec()
    kw = {}
    for part in s.split(','):
        if part in ('slow', 'fast'):
            kw['mode'] = part
            continue
        k, _, v = part.partition('=')
        if k == 'mode':
            kw['mode'] = v
        elif k in ('gate_hits', 'distinct', 'clear_cells', 'zone_cal'):
            kw[k] = int(v)
        elif k in ('alpha', 'max_deg', 'prior_deg', 'gate', 'freeze_h', 'rate_deg', 'holdoff', 'hold_deg', 'gate_h', 'row3_h', 'zone_alpha'):
            kw[k] = float(v)
        else:
            raise ValueError(f'robust_floor: unknown key {k!r}')
    return RobustSpec(**kw)


def slope_estimate(x, y, r, w, prior_deg, gate):
    """Robust ridge regression of residuals r (m, floor height minus the IMU plane) on [1, x, y].  Returns (c, da, db) or None.
    Tukey biweight with scale `gate`; ridge on the slopes only (sigma_pt ~ 1.5 mm vs a prior of tan(prior_deg))."""
    n = len(r)
    if n < 12 or np.ptp(y) < 0.2 or np.ptp(x) < 0.1:
        return None
    M = np.column_stack([np.ones(n), x, y])
    lam = np.diag([0.0] + [(1.5e-3 / math.tan(math.radians(prior_deg))) ** 2] * 2)
    th = np.array([float(np.median(r)), 0.0, 0.0])
    for _ in range(4):
        u = (r - M @ th) / gate
        tw = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
        ww = w * tw
        if ww.sum() < 8 * w.mean():
            return None
        A = M.T @ (M * ww[:, None]) + lam * ww.sum() / n
        th = np.linalg.solve(A, M.T @ (ww * r))
    return th


class RobustFloorDetector(NearFieldDetector):
    def __init__(self, params=None, T_base_sensor=None, zone_model=None, robust=None):
        super().__init__(params, T_base_sensor, zone_model)
        self.rs = robust if isinstance(robust, RobustSpec) else (parse_spec(robust or '') or RobustSpec(mode='none'))
        self._zi = None
        self._rf_att_prev = None
        self._rf_cand_h = 0.0
        self.rf_info = {}
        self._fid = 0
        self._fs = {}
        self._pb = None
        self._zoff = np.zeros(128)
        if self.zone is not None:                       # stash the zone index of each kept point (same order as the cloud the fit sees)
            _orig = self.zone.correct

            def _wrap(pts, T, plane, _o=_orig):
                pc, zi, zk = _o(pts, T, plane)
                if self.rs.zone_cal:                    # per-zone fixed offset: shift the zone return along the vertical (base frame) before the fit
                    m = zi >= 0
                    dz = np.where(m, self._zoff[np.where(m, zi, 0)], 0.0)
                    pc = pc - (self.T[:3, :3].T @ np.array([0.0, 0.0, 1.0]))[None, :] * dz[:, None]
                self._zi = zi[zk]
                self._pc = pc[zk]
                return pc, zi, zk
            self.zone.correct = _wrap

    def reset(self):
        super().reset()
        self._off = np.zeros(2)
        self._rf_att_prev = None
        self._rf_cand_h = 0.0
        self._fid = 0
        self._fs = {}
        self._zoff = np.zeros(128)

    def _fit_floor(self, pb, el, rng):
        p, rs = self.p, self.rs
        if self._att is not None:
            if rs.holdoff > 0 and self._rf_att_prev is not None:
                d = max(abs(self._att[0] - self._rf_att_prev[0]), abs(self._att[1] - self._rf_att_prev[1]))
                if d > math.radians(rs.hold_deg):
                    self._unstable_until = max(self._unstable_until, self._t + rs.holdoff)
            if rs.mode != 'none':
                self._rf_update(pb, el, rng)
            self._rf_att_prev = tuple(self._att)
        return super()._fit_floor(pb, el, rng)

    def _rf_update(self, pb, el, rng):
        p, rs = self.p, self.rs
        sel = (el < -1.0) & (rng < p.refine_max_range)
        self.rf_info = {'est_deg': None, 'frozen': False}
        if sel.sum() < 12:
            return
        P = pb[sel]
        a_i = math.tan(self._att[0] - math.radians(p.att_pitch_offset_deg))
        b_i = -math.tan(self._att[1] - math.radians(p.att_roll_offset_deg))
        c0 = float(self.plane[0])
        r = P[:, 2] - (c0 + a_i * P[:, 0] + b_i * P[:, 1])       # residual to the plane with IMU slopes and the LAST height
        # height of that plane: re-estimate c from the steep rows below inside the fit (median of all), so c0 only gates gross outliers
        keepg = np.abs(r - np.median(r)) < 0.03
        if self._zi is not None and len(self._zi) == len(pb):
            row = (self._zi[sel] // 16).astype(int)
            w = 1.0 / ROW_SIGMA[np.clip(row, 0, 3)] ** 2
        else:
            w = np.full(len(r), 1.0 / 1.5e-3 ** 2)
        est = slope_estimate(P[keepg, 0], P[keepg, 1], r[keepg], w[keepg] / w.max(), rs.prior_deg, rs.gate)
        if est is None:
            return
        tot = np.array([est[1], est[2]])
        lim = math.tan(math.radians(rs.max_deg))
        tot = np.clip(tot, -lim, lim)
        self.rf_info['est_deg'] = (math.degrees(math.atan(tot[0])), math.degrees(math.atan(tot[1])))
        frozen = self._rf_cand_h >= rs.freeze_h
        if rs.mode == 'slow' and self._rf_att_prev is not None:
            d = max(abs(self._att[0] - self._rf_att_prev[0]), abs(self._att[1] - self._rf_att_prev[1]))
            frozen = frozen or d > math.radians(rs.rate_deg)
        self.rf_info['frozen'] = bool(frozen)
        if not frozen:
            g = rs.gain()
            self._off = self._off + g * (tot - self._off)

    def _base_pts(self):
        if self.zone is None or getattr(self, '_pc', None) is None:
            return None
        return self._pc @ self.T[:3, :3].T + self.T[:3, 3]

    def _finish(self, obs_live, floor_pts, pose, t, fit_info):
        rs = self.rs
        if (rs.row3_h > 0 or rs.zone_cal) and self._zi is not None and self._base_pts() is not None:
            pb = self._base_pts()
            c, a, b = self.plane
            hz = pb[:, 2] - (c + a * pb[:, 0] + b * pb[:, 1])
            row = self._zi // 16
            if len(obs_live) and rs.row3_h > 0:
                idx = {(round(float(q[0]), 6), round(float(q[1]), 6), round(float(q[2]), 6)): j for j, q in enumerate(pb)}
                keep = np.ones(len(obs_live), bool)
                for n_, q in enumerate(obs_live):
                    j = idx.get((round(float(q[0]), 6), round(float(q[1]), 6), round(float(q[2]), 6)))
                    if j is not None and row[j] == 3 and q[3] < rs.row3_h:
                        keep[n_] = False
                obs_live = obs_live[keep]
            if rs.zone_cal and self._rf_cand_h < rs.freeze_h and not self.cells and fit_info.get('ok'):
                fl = (row <= 3) & (np.abs(hz) < 0.005)
                zi = self._zi[fl]
                self._zoff[zi] = np.clip(self._zoff[zi] + rs.zone_alpha * hz[fl], -0.006, 0.006)
        self._rf_cand_h = float(obs_live[:, 3].max()) if len(obs_live) else 0.0
        return super()._finish(obs_live, floor_pts, pose, t, fit_info)

    def _nearest(self, cells):
        rs = self.rs
        if rs.gate_hits > 0 and len(cells):
            cells = cells[(cells[:, 3] >= rs.gate_h) | (cells[:, 4] >= rs.gate_hits)]
        return super()._nearest(cells)

    def _update_memory(self, obs_live, floor_xy, pose, t):
        n = self.rs.clear_cells
        if n > 0 and len(floor_xy):                       # dilate the clearing floor points by +-n grid cells (2 cm each)
            g = np.arange(-n, n + 1) * self.p.cell
            floor_xy = (floor_xy[:, None, None, :] + np.stack(np.meshgrid(g, g), -1)[None]).reshape(-1, 2)
        super()._update_memory(obs_live, floor_xy, pose, t)
        if not self.rs.distinct:
            return
        self._fid += 1
        for k in [k for k in self._fs if k not in self.cells]:
            del self._fs[k]
        for k, v in self.cells.items():
            fs = self._fs.setdefault(k, [])
            if v[4] == t and (not fs or fs[-1] != self._fid):
                fs.append(self._fid)
            del fs[:max(0, len(fs) - int(v[3]))]                 # clearing hits (v[3] decrements) drop the oldest frame ids

    def _export(self, pose):
        if not self.rs.distinct:
            return super()._export(pose)
        p = self.p
        px, py, yaw = pose
        cy, sy = math.cos(yaw), math.sin(yaw)
        c, a, b = self.plane
        if not self.cells:
            return np.zeros((0, 5))
        keys = list(self.cells.keys())
        V = np.array([self.cells[k] for k in keys], float)
        D2 = (V[:, None, 0] - V[None, :, 0]) ** 2 + (V[:, None, 1] - V[None, :, 1]) ** 2
        near = D2 <= p.support_radius ** 2
        sets = [set(self._fs.get(k, ())) for k in keys]
        support = np.array([len(set().union(*[sets[j] for j in np.flatnonzero(near[i])])) for i in range(len(keys))], float)
        ok = (support >= p.min_hits) | (V[:, 2] >= p.h_instant)
        dx, dy = V[:, 0] - px, V[:, 1] - py
        bx, by = cy * dx + sy * dy, -sy * dx + cy * dy
        ok &= np.hypot(bx, by) <= p.out_range
        bx, by, hm, hits = bx[ok], by[ok], V[ok, 2], V[ok, 3]
        return np.column_stack([bx, by, c + a * bx + b * by + hm, hm, hits])
