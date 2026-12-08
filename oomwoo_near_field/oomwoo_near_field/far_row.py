# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in stricter obstacle height for SHALLOW (grazing) rays.  EXPLORATORY, default OFF.

Why (bench data): the real VL53L7CX's shallowest floor zone row has
heavy-tailed, frame-to-frame independent depth jitter (calibrated height p99 ~13 mm, max ~18 mm on carpet) while the steep rows
are within ~2 mm.  With the 10 mm (and 8 mm short-range) obstacle thresholds and 2-hit memory, those spikes confirm phantom
obstacles on bare floor.  Everything still enters the obstacle memory (the rug pass recognises rugs from exactly these shallow low
marks), but a remembered cell may only DRIVE A STOP (Result.cells / Result.nearest) if its height is >= `h` metres OR a steep
ray (sensor-frame elevation <= `el` degrees) or a tall return has also marked that cell (or a neighbour) within the memory ttl.
Applied to the final Result, so it covers both triggers (h_obs and the short-range h_obs_low) and every subclass pass.  Not a Params field and core.py is not edited: the pinned profile hashes are unchanged.

Spec (env OOMWOO_FAR_ROW): '' / 0 / off = disabled; 'on' = defaults; or comma-separated k=v: h=<m> (default 0.020),
el=<deg> (default -16.0: rays shallower than 16 deg below the sensor's horizontal).
"""
import math
from typing import Optional

import numpy as np

DEFAULTS = {'h': 0.020, 'el': -16.0}


def parse_spec(spec: Optional[str]) -> Optional[dict]:
    s = (spec or '').replace(' ', '').lower()
    if s in ('', '0', 'off', 'none', 'false'):
        return None
    kw = dict(DEFAULTS)
    if s in ('1', 'on', 'true'):
        return kw
    for part in s.split(','):
        k, _, v = part.partition('=')
        if k not in DEFAULTS:
            raise ValueError(f'OOMWOO_FAR_ROW: unknown key {k!r}')
        kw[k] = float(v)
    return kw


def filter_obstacles(obs_live: np.ndarray, T: np.ndarray, h: float, el_deg: float) -> np.ndarray:
    """obs_live (N,4) base-frame x,y,z + height above plane -> rows kept (shallow rays below `h` removed)."""
    if len(obs_live) == 0:
        return obs_live
    R, o = T[:3, :3], T[:3, 3]
    ps = (obs_live[:, :3] - o) @ R                      # back to the sensor frame
    el = np.degrees(np.arctan2(ps[:, 2], np.hypot(ps[:, 0], ps[:, 1])))
    drop = (el > el_deg) & (obs_live[:, 3] < h)
    return obs_live[~drop]


def _keys(xy_base, pose, res):
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    ox = px + c * xy_base[:, 0] - s_ * xy_base[:, 1]
    oy = py + s_ * xy_base[:, 0] + c * xy_base[:, 1]
    return np.floor(np.column_stack([ox, oy]) / res).astype(int)


def apply(det, spec) -> object:
    """Enable on a detector instance (any NearFieldDetector subclass).  spec: dict from parse_spec or a spec string.
    Wraps the instance's outermost _finish: marks go into memory unchanged; the exported cells / nearest obstacle are filtered.
    A cell may drive a stop only if a steep-ray or tall (>= h) return marked it (or a neighbour) within the memory ttl - the
    cell's all-time maximum height is NOT used (one old spike must not license it for ever).  The confirmation memory is
    dropped whenever the core memory would be invalid (odometry jump, empty core memory, time going backwards).
    Without a pose (live-only mode) shallow low live obstacles are removed directly."""
    kw = parse_spec(spec) if isinstance(spec, str) or spec is None else spec
    if kw is None:
        return det
    orig = det._finish
    T = np.asarray(det.T, float)
    st = {'conf': {}, 'pose': None, 't': None}

    def _good(obs):
        ps = (obs[:, :3] - T[:3, 3]) @ T[:3, :3]
        el = np.degrees(np.arctan2(ps[:, 2], np.hypot(ps[:, 0], ps[:, 1])))
        return (el <= kw['el']) | (obs[:, 3] >= kw['h'])

    def _finish(obs_live, floor_pts, pose, t, fit_info):
        obs = np.asarray(obs_live)
        res = orig(obs_live, floor_pts, pose, t, fit_info)
        conf = st['conf']
        if pose is None:                                  # live-only mode: filter the live obstacles themselves
            C = res.cells
            if len(C):
                keep = _good(C[:, :4]) if C.shape[1] >= 4 else np.ones(len(C), bool)
                res.cells = C[keep]
                res.nearest = det._nearest(res.cells)
            return res
        lp = st['pose']
        if (st['t'] is not None and t < st['t']) or not det.cells or (
                lp is not None and math.hypot(pose[0] - lp[0], pose[1] - lp[1]) > det.p.jump_dist):
            conf.clear()
        st['pose'], st['t'] = pose, t
        rc = det.p.cell
        if len(obs):
            g = _good(obs)
            for k in map(tuple, _keys(obs[g, :2], pose, rc).tolist()):
                conf[k] = t
        for k in [k for k, tt in conf.items() if t - tt > det.p.ttl]:
            del conf[k]
        C = res.cells
        if len(C):
            K = _keys(C[:, :2], pose, rc)
            keep = np.array([any((a + da, b + db) in conf for da in (-1, 0, 1) for db in (-1, 0, 1)) for a, b in K.tolist()], bool)
            fit_info['far_row_held'] = int((~keep).sum())
            res.cells = C[keep]
            res.nearest = det._nearest(res.cells)
        return res

    det._finish = _finish
    det.far_row = kw
    return det
