# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Deliberately simple reference detector used as a yardstick (not for deployment).

Fixed flat floor at the nominal height (no plane fit, so pitch/roll are ignored), a
single height threshold, no persistence.  Same API as core.NearFieldDetector."""
from typing import Optional

import numpy as np

from .core import Params, Result, make_mount


class ReferenceDetector:
    def __init__(self, params: Optional[Params] = None, T_base_sensor=None, h_thresh=0.012):
        self.p = params or Params()
        self.T = make_mount() if T_base_sensor is None else np.asarray(T_base_sensor, float)
        self.h_thresh = h_thresh

    def reset(self):
        pass

    def process(self, pts_sensor, pose_odom_base=None, t=0.0) -> Result:
        p = self.p
        pts = np.asarray(pts_sensor, float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        rng = np.linalg.norm(pts, axis=1)
        pts = pts[(rng >= p.min_range) & (rng <= p.max_range)]
        pb = pts @ self.T[:3, :3].T + self.T[:3, 3]
        h = pb[:, 2] - p.floor_z_prior
        m = (h >= self.h_thresh) & (h <= p.h_max)
        cells = np.column_stack([pb[m], h[m], np.ones(m.sum())]) if m.any() else np.zeros((0, 5))
        near = None
        if len(cells):
            c = cells[cells[:, 0] >= 0]
            if len(c):
                d = np.hypot(c[:, 0], c[:, 1])
                i = int(np.argmin(d))
                near = {'distance_m': float(d[i]), 'clearance_m': float(d[i] - p.base_radius),
                        'bearing_deg': float(np.degrees(np.arctan2(c[i, 1], c[i, 0]))),
                        'x': float(c[i, 0]), 'y': float(c[i, 1]), 'est_height_m': float(c[i, 3]), 'hits': 1}
        return Result({'ok': False, 'n_fit': 0, 'rms': 0.0}, np.column_stack([pb[m], h[m]]),
                      pb[~m], cells, near, n_points=len(pts))
