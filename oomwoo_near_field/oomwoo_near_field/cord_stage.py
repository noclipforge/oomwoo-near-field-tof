# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in 'suspect cord' stage: wires cord_search.CordSearch next to the (unchanged) NearFieldDetector.  Pure numpy, no ROS.

EXPLORATORY, default OFF (env OOMWOO_CORD_SEARCH; not a Params field, so the pinned profile hashes are untouched; the detector core is not
edited).

What it consumes (all truth-free; exactly what the node already has):
  * the same raw zone cloud (sensor frame) the detector got,
  * the odom pose (x, y, yaw) of base_link (None -> the stage does nothing for that frame),
  * the floor plane the detector fitted for THIS frame (`det.plane`, which already includes the IMU attitude when one is available),
  * the detector's zone floor model (`det.zone`) for the zone index and the effective-ray re-aim of every zone return.
What it produces: a SOFT hit, i.e. a dict {state, score, threshold, hit: {...} | None, ...} that the node publishes on its own topic
(`/oomwoo/near_field/suspect_cord`) and as the clearly labelled summary field `cord_search`.  The hard output (`nearest`, `obstacle`,
the stop gate) is NOT changed unless the spec says `stop=1`; then the latched soft hit is merged into `nearest` with `soft: true`.

Spec (env OOMWOO_CORD_SEARCH): '' / 0 / off = disabled; '1' / 'on' = enabled with defaults; or comma-separated k=v:
  thr=<score threshold, default 7.4 (pooled 1 %/approach analytic threshold; NOT calibrated on this sim)>,
  stop=1 (merge the latched soft hit into `nearest`), latch=<s, default 1e9 = until reset> , offset_cal=1, row_fit=linear|median,
  classify=0|1 (default 1), kinds=all|cord (which classes may stop; default all),
  rows=a-b (zone rows fed to the search, 0 = steepest downward; default 0-7 = all; the upward rows only ever see walls / nothing).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .cord_search import CordSearch, CordSearchConfig

ROWS, COLS = 8, 16
DEFAULT_THR = 7.4


def parse_spec(spec: Optional[str]) -> Optional[dict]:
    """None = disabled."""
    s = (spec or '').strip()
    if s.lower() in ('', '0', 'off', 'none', 'false'):
        return None
    out = {'thr': DEFAULT_THR, 'stop': False, 'latch': 1e9, 'cfg': {}, 'kinds': 'all', 'rows': (0, ROWS - 1)}
    if s.lower() in ('1', 'on', 'true', 'yes'):
        return out
    for p in s.replace(' ', '').split(','):
        k, _, v = p.partition('=')
        if k == 'thr':
            out['thr'] = float(v)
        elif k == 'stop':
            out['stop'] = v in ('1', 'true', 'on')
        elif k == 'latch':
            out['latch'] = float(v)
        elif k == 'kinds':
            if v not in ('all', 'cord'):
                raise ValueError("cord_search kinds must be all|cord")
            out['kinds'] = v
        elif k == 'rows':
            a, _, b = v.partition('-')
            out['rows'] = (int(a), int(b or a))
            if not 0 <= out['rows'][0] <= out['rows'][1] <= ROWS - 1:
                raise ValueError('cord_search rows=a-b out of range')
        elif k == 'offset_cal':
            out['cfg']['offset_cal'] = v in ('1', 'true', 'on')
        elif k == 'row_fit':
            if v not in ('median', 'linear'):
                raise ValueError('row_fit must be median|linear')
            out['cfg']['row_fit'] = v
        elif k == 'classify':
            out['cfg']['classify'] = v in ('1', 'true', 'on')
        elif k in ('window_frames', 'search_every', 'calib_frames'):
            out['cfg'][k] = int(v)
        else:
            raise ValueError(f'cord_search: unknown key {k!r}')
    return out


class CordStage:
    """One instance per detector.  `update` once per ToF frame, after `det.process`."""

    def __init__(self, det, spec: dict):
        self.det = det
        self.spec = spec
        self.cs = CordSearch(CordSearchConfig(threshold=spec['thr'], **spec['cfg']))
        self._idx_model = None
        self.reset()

    def reset(self):
        self.cs.reset()
        self.cs.cfg.threshold = self.spec['thr']
        self.latched = None                # (t, hit dict with world coords)
        self.n_frames = 0
        self.n_skipped = 0

    # ---------------------------------------------------------------- inputs
    def _zones(self, pts_sensor):
        """-> (zone_xy (8,16,2) base frame, zone_h (8,16) above the detector's fitted plane), NaN where a zone has no usable return."""
        det, p = self.det, self.det.p
        pts = np.asarray(pts_sensor, float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        rng = np.linalg.norm(pts, axis=1)
        pts = pts[(rng >= p.min_range) & (rng <= p.max_range)]
        xy = np.full((ROWS, COLS, 2), np.nan)
        hh = np.full((ROWS, COLS), np.nan)
        if len(pts) == 0:
            return xy, hh
        zm = det.zone
        if zm is None:                     # thin cloud: index the zones with a model object that is used for indexing only
            if self._idx_model is None:
                from .zone_model import ZoneFloorModel
                self._idx_model = ZoneFloorModel(mode='closest', n=1)
            zm = self._idx_model
            pc, keep = pts, np.ones(len(pts), bool)
        else:
            pc, _, keep = zm.correct(pts, det.T, det.plane)
        zi = zm.zone_index(pts)
        sel = keep & (zi >= 0)
        if not sel.any():
            return xy, hh
        R, o = det.T[:3, :3], det.T[:3, 3]
        pb = pc[sel] @ R.T + o
        c, a, b = det.plane
        h = pb[:, 2] - (c + a * pb[:, 0] + b * pb[:, 1])
        z = zi[sel]
        r_, c_ = z // COLS, z % COLS
        xy[r_, c_, 0], xy[r_, c_, 1] = pb[:, 0], pb[:, 1]
        hh[r_, c_] = h
        r0, r1 = self.spec.get('rows', (0, ROWS - 1))
        if (r0, r1) != (0, ROWS - 1):
            hh[:r0] = np.nan
            hh[r1 + 1:] = np.nan
        return xy, hh

    # ---------------------------------------------------------------- per frame
    def update(self, pts_sensor, pose, t, fit_ok=True):
        """pose = (x, y, yaw) of base in odom or None.  Returns the soft-output dict (always a dict once enabled)."""
        self.n_frames += 1
        sp = self.spec
        out = {'enabled': True, 'state': self.cs.state, 'score': None, 'threshold': sp['thr'], 'stop_enabled': bool(sp['stop']),
               'hit': None, 'cand': None, 'skipped': None}
        if pose is None or not fit_ok:
            self.n_skipped += 1
            out['skipped'] = 'no_pose' if pose is None else 'no_floor_fit'
            return self._with_latch(out, pose, t)
        xy, hh = self._zones(pts_sensor)
        hits = self.cs.update(float(t), pose, xy, hh)
        out['state'] = self.cs.state
        sc = self.cs.last_score
        out['score'] = None if not np.isfinite(sc) else float(sc)
        lh = self.cs.last_hit
        if lh is not None:
            out['cand'] = self._pack(lh, pose)
        if hits:
            h = max(hits, key=lambda q: q.score)
            d = self._pack(h, pose)
            out['hit'] = d
            self.latched = (float(t), d)
        return self._with_latch(out, pose, t)

    @staticmethod
    def _pack(h, pose):
        x0, y0, yaw = pose
        dx, dy = h.x - x0, h.y - y0
        c, s = math.cos(yaw), math.sin(yaw)
        return {'x': float(c * dx + s * dy), 'y': float(-s * dx + c * dy),            # base frame, like summary['nearest']
                'wx': float(h.x), 'wy': float(h.y),                                    # odom frame
                'bearing_deg': float(math.degrees(h.bearing_rad)), 'range_m': float(h.range_m),
                'height_mm': float(1000 * h.height_m), 'score': float(h.score), 'n_segments': int(h.n_segments),
                'n_points': int(h.n_points), 'kind': h.kind}

    def _with_latch(self, out, pose, t):
        """Latched soft alarm (until reset / latch seconds), position re-expressed in the CURRENT base frame so the clearance shrinks as the
        robot approaches; used only when stop=1 (merge into `nearest`).  Always reported for inspection."""
        L = self.latched
        if L is None or t - L[0] > self.spec['latch'] or pose is None:
            out['latched'] = None
            out['soft_nearest'] = None
            return out
        d = dict(L[1])
        x0, y0, yaw = pose
        dx, dy = d['wx'] - x0, d['wy'] - y0
        c, s = math.cos(yaw), math.sin(yaw)
        d['x'], d['y'] = float(c * dx + s * dy), float(-s * dx + c * dy)
        d['range_m'] = float(math.hypot(d['x'], d['y']))
        d['bearing_deg'] = float(math.degrees(math.atan2(d['y'], d['x'])))
        d['age_s'] = float(t - L[0])
        out['latched'] = d
        ok_kind = self.spec['kinds'] == 'all' or d['kind'] in ('cord', 'unknown', 'unclassified')
        if self.spec['stop'] and ok_kind and d['x'] >= 0.0:
            out['soft_nearest'] = {'distance_m': d['range_m'], 'clearance_m': d['range_m'] - self.det.p.base_radius,
                                   'bearing_deg': d['bearing_deg'], 'x': d['x'], 'y': d['y'],
                                   'est_height_m': d['height_mm'] / 1000.0, 'hits': d['n_points'], 'soft': True,
                                   'kind': d['kind']}
        else:
            out['soft_nearest'] = None
        return out
