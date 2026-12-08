# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Sensor degradation layer for tests (numpy only).

Applied to an organised 8x16 ToF cloud in the SENSOR frame (non-finite = no return) between the
simulator and the detector, so closed-loop runs see noise, dropouts, mount error, crosstalk, dust
and ambient-light effects that the ideal Gazebo ray sensor does not have.  These are *models* of
failure modes, not measurements of a real VL53L7CX: parameters are plausible guesses.

spec keys (all optional):
  noise_extra_m      extra gaussian range noise sigma [m]  (sim already has 5 mm)
  noise_range_k      extra sigma proportional to range (sigma += k * range)
  dropout            probability that a zone returns nothing, per frame
  dark_p, dark_h     zones whose point is >= dark_h above the nominal floor drop with prob dark_p
                     ("dark object": low reflectance)
  mount_dz, mount_pitch_deg, mount_roll_deg
                     the sensor is really mounted dz higher / tilted vs what the detector assumes
  xtalk_cols, xtalk_rows, xtalk_range, xtalk_p
                     zones in these columns/rows report a false near return at xtalk_range
                     (window crosstalk / glare) with probability xtalk_p per frame
  dust               0..1: dropout += 0.3*dust, max range limited to 1.5-1.0*dust m, noise += 8 mm*dust
  ambient            0..1: noise += 10 mm*ambient, dropout += 0.2*ambient
  pile_jitter_m      sigma of per-ray floor-height jitter of a carpet pile [m] (floor hits only)
  row_dropout        list of 8 per-row dropout probabilities (glossy floor: shallow rays lose returns)
"""
import math

import numpy as np

FLOOR_Z_S = -0.046            # nominal floor in sensor frame (sensor 46 mm above the floor)


class Degrader:
    def __init__(self, spec=None, seed=0, rows=8, cols=16):
        self.spec = dict(spec or {})
        self.rng = np.random.default_rng(seed)
        self.rows, self.cols = rows, cols

    def set_spec(self, spec, seed=None):
        self.spec = dict(spec or {})
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def __call__(self, pts):
        """pts (rows*cols, 3) float -> degraded copy."""
        s = self.spec
        p = np.array(pts, float).reshape(-1, 3)
        if not s:
            return p
        n = len(p)
        rng = self.rng
        # mount error: measured = R^T (p - t)
        dz, pit, rol = s.get('mount_dz', 0.0), s.get('mount_pitch_deg', 0.0), s.get('mount_roll_deg', 0.0)
        if dz or pit or rol:
            cp, sp, cr, sr = (math.cos(math.radians(pit)), math.sin(math.radians(pit)),
                              math.cos(math.radians(rol)), math.sin(math.radians(rol)))
            Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            R = Ry @ Rx
            with np.errstate(invalid='ignore'):
                p = (p - np.array([0.0, 0.0, dz])) @ R           # (R^T v) as row vectors
        r = np.linalg.norm(p, axis=1)
        valid = np.isfinite(r)
        dust, amb = s.get('dust', 0.0), s.get('ambient', 0.0)
        sigma = s.get('noise_extra_m', 0.0) + 0.008 * dust + 0.010 * amb
        drop = s.get('dropout', 0.0) + 0.3 * dust + 0.2 * amb
        with np.errstate(invalid='ignore', divide='ignore'):
            u = p / r[:, None]
            sig = sigma + s.get('noise_range_k', 0.0) * np.where(valid, r, 0.0)
            r2 = np.where(valid, r + rng.normal(0, 1, n) * sig, r)
            if s.get('pile_jitter_m', 0.0):
                fl = valid & (p[:, 2] < FLOOR_Z_S + 0.02)
                sin_el = np.maximum(np.abs(p[:, 2]) / np.where(valid, r, 1.0), 0.05)
                r2 = np.where(fl, r2 + rng.normal(0, 1, n) * s['pile_jitter_m'] / sin_el, r2)
            if s.get('row_dropout') is not None:
                rd = np.asarray(s['row_dropout'], float)[np.arange(n) // self.cols]
                r2 = np.where(rng.random(n) < rd, np.inf, r2)
            if dust:
                r2 = np.where(r2 > 1.5 - 1.0 * dust, np.inf, r2)
            if s.get('dark_p', 0.0):
                obj = valid & (p[:, 2] >= FLOOR_Z_S + s.get('dark_h', 0.006))
                r2 = np.where(obj & (rng.random(n) < s['dark_p']), np.inf, r2)
            if drop:
                r2 = np.where(rng.random(n) < drop, np.inf, r2)
            if s.get('xtalk_p', 0.0):
                cols = np.arange(n) % self.cols
                rows = np.arange(n) // self.cols
                m = np.isin(cols, s.get('xtalk_cols', [])) & np.isin(rows, s.get('xtalk_rows', range(self.rows)))
                m &= rng.random(n) < s['xtalk_p']
                r2 = np.where(m, s.get('xtalk_range', 0.1), r2)
            out = np.where(np.isfinite(r2)[:, None], u * r2[:, None], np.inf)
        return out


# named degradation conditions used by the scenario harness
CONDITIONS = {
    'ideal': {},
    'noise_2x': dict(noise_extra_m=0.005),
    'noise_range_1.5pct': dict(noise_range_k=0.015),
    'dropout_5': dict(dropout=0.05),
    'dropout_10': dict(dropout=0.10),
    'dark_obj_50': dict(dark_p=0.5),
    'mount_dz_+3mm': dict(mount_dz=0.003),
    'mount_dz_-3mm': dict(mount_dz=-0.003),
    'mount_pitch_+2deg': dict(mount_pitch_deg=2.0),
    'mount_pitch_-2deg': dict(mount_pitch_deg=-2.0),
    'mount_roll_+2deg': dict(mount_roll_deg=2.0),
    'xtalk_4cols': dict(xtalk_cols=[6, 7, 8, 9], xtalk_rows=[5, 6, 7], xtalk_range=0.10, xtalk_p=0.5),
    'dust_0.5': dict(dust=0.5),
    'ambient_0.5': dict(ambient=0.5),
    'ambient_1.0': dict(ambient=1.0),
}
CONDITIONS.update({
    'glossy_floor': dict(row_dropout=[0, 0, 0.2, 0.5, 0, 0, 0, 0]),
    'pile_thin': dict(pile_jitter_m=0.0007),
    'pile_normal': dict(pile_jitter_m=0.0015),
    'pile_thick': dict(pile_jitter_m=0.003),
    'pile_thick_dark': dict(pile_jitter_m=0.003, dropout=0.08),
})
