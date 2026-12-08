# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Expected-floor model for ZONE-AGGREGATED ToF clouds (exploration).  Pure numpy, no ROS.

Background.  The detector's floor model assumes every cloud point is a thin-ray hit: a range r along the zone's CENTRAL ray.  A zone
sensor (tools/zone_sensor.py; the real VL53L7CX) instead reports ONE aggregate (closest / mean / energy-weighted / two-target merge) of the
floor inside the zone footprint, still labelled with the central ray.  On a flat floor that aggregate is NOT the central-ray range
(grazing rows: 0.343 m instead of 0.613 m for `closest` at 46 mm mount height), so the point lands below the floor plane and the fit /
height test break.

The model.  For each zone the aggregate floor range R_agg is predicted from the geometry alone: the zone footprint is sampled with the
same n x n sub-ray grid the simulator casts, each sub-ray is intersected with the CURRENT floor plane (z = c + a x + b y in the base frame,
the previous frame's fit, mount T), rays that miss or exceed the sensor range drop out, and the mode's aggregator is applied (the same
formulas as tools/zone_sensor.aggregate; a unit test pins them equal).  The zone return is then re-expressed as a ray whose floor
intersection is exactly R_agg: the point is placed at the MEASURED range along that "effective" direction (same azimuth, elevation
solved from the plane).  A floor return therefore lands exactly on the plane (height 0) at any mount height / pitch; a nearer return
(an obstacle) keeps its measured range.  No fudge constants: inputs are the footprint, sub-ray count, mount and plane.

Zones are recognised from the point directions (snapped to the nominal 16 x 8 grid, tolerance `snap_deg`); points that are not on a
zone-centre ray are left untouched, as are zones with no predicted floor return.  'thin' (default) = this module is never used.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

COLS, ROWS = 16, 8
MODES = ('closest', 'mean', 'weighted', 'merge600')
MERGE_M = 0.600


def _wmean(r, w):
    s = w.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, (w * np.where(np.isfinite(r), r, 0)).sum(-1) / s, np.nan)


def aggregate(r, mode, gauss=0.0, merge_report='nearest', merge_m=MERGE_M):
    """Same statistic as tools/zone_sensor.aggregate with unit reflectivity.  r (Z, K) sub-ray ranges (non-finite / <= 0 = no return)."""
    r = np.asarray(r, float)
    ok = np.isfinite(r) & (r > 0)
    rr = np.where(ok, r, np.nan)
    w = np.ones_like(rr)
    if gauss and gauss > 0:
        n = int(round(math.sqrt(r.shape[1])))
        u = (np.arange(n) + 0.5) / n * 2 - 1
        g = np.exp(-0.5 * (u[:, None] ** 2 + u[None, :] ** 2) / gauss ** 2).reshape(-1)
        w = w * g[None, :]
    if mode == 'closest':
        with np.errstate(all='ignore'):
            out = np.min(np.where(ok, rr, np.inf), axis=1)
        return np.where(np.isfinite(out), out, np.nan)
    if mode == 'mean':
        return _wmean(rr, ok * w * 1.0) if gauss else _wmean(rr, ok.astype(float))
    e = np.where(ok, w / np.where(ok, rr, 1.0) ** 2, 0.0)
    if mode == 'weighted':
        return _wmean(rr, e)
    if mode == 'merge600':
        out = np.full(r.shape[0], np.nan)
        for z in range(r.shape[0]):
            v = np.flatnonzero(ok[z])
            if v.size == 0:
                continue
            peaks, rest = [], v
            while rest.size and len(peaks) < 2:
                r0 = rr[z, rest].min()
                inn = rest[rr[z, rest] <= r0 + merge_m]
                rest = rest[rr[z, rest] > r0 + merge_m]
                a = e[z, inn].sum()
                peaks.append((float((e[z, inn] * rr[z, inn]).sum() / a) if a > 0 else float(r0), float(a)))
            out[z] = (max(peaks, key=lambda p: p[1]) if merge_report == 'strongest' else peaks[0])[0]
        return out
    raise ValueError(f'unknown zone model {mode!r}')


def parse_spec(spec: str) -> Optional[dict]:
    """'thin' / '' / 'off' -> None.  'closest' | 'mean' | 'weighted' | 'merge600' [,n=5][,gauss=0.5][,merge_report=nearest][,max_range=4.0]
    [,az=8.0][,el=8.571][,sigma=0.005][,pitch_unc=0.4][,unc_tol=0.008][,layout=two,yaw=30,sep=0.025] -> kwargs of ZoneFloorModel (mode included)."""
    s = (spec or '').replace(' ', '')
    if not s or s.lower() in ('thin', 'off', '0', 'none'):
        return None
    parts = s.split(',')
    kw = {'mode': parts[0]}
    if parts[0] not in MODES:
        raise ValueError(f'zone_model {parts[0]!r} not in thin|{"|".join(MODES)}')
    num = {'n': int, 'gauss': float, 'max_range': float, 'az': float, 'el': float, 'merge_m': float, 'sigma': float, 'pitch_unc': float, 'unc_tol': float, 'yaw': float, 'sep': float}
    for p in parts[1:]:
        k, _, v = p.partition('=')
        if k in ('merge_report', 'layout'):
            kw[k] = v
        elif k in num:
            kw[{'az': 'az_pitch_deg', 'el': 'el_pitch_deg', 'pitch_unc': 'pitch_unc_deg', 'yaw': 'yaw_deg'}.get(k, k)] = num[k](v)
        else:
            raise ValueError(f'zone_model: unknown key {k!r}')
    return kw


class ZoneFloorModel:
    """Predict the aggregate floor range per zone and re-aim zone points onto the matching effective ray (see module doc)."""

    def __init__(self, mode='closest', n=5, az_pitch_deg=120.0 / (COLS - 1), el_pitch_deg=60.0 / (ROWS - 1), max_range=4.0,
                 gauss=0.0, merge_report='nearest', merge_m=MERGE_M, snap_deg=0.75, quant=(2e-4, 5e-4),
                 sigma=0.0, pitch_unc_deg=0.4, unc_tol=0.008, layout='merged', yaw_deg=30.0, sep=0.025):
        if mode not in MODES:
            raise ValueError(f'zone model {mode!r} not in {MODES}')
        if not 1 <= int(n) <= 15:
            raise ValueError('zone n must be 1..15')
        self.mode, self.n, self.gauss, self.merge_report, self.merge_m = mode, int(n), float(gauss), merge_report, float(merge_m)
        self.max_range, self.snap, self.quant = float(max_range), float(snap_deg), quant
        if layout not in ('merged', 'two'):
            raise ValueError("zone layout must be 'merged' or 'two'")
        self.layout, self.yaw, self.sep = layout, float(yaw_deg), float(sep)
        if layout == 'two':                        # real geometry: two 8 x 8 boards, 7.5 deg zones, yaw -+yaw, lenses -+sep/2 apart
            az_pitch_deg = el_pitch_deg = 7.5
        self.azp, self.elp = float(az_pitch_deg), float(el_pitch_deg)
        self.sigma, self.pitch_unc, self.unc_tol = float(sigma), float(pitch_unc_deg), float(unc_tol)
        _x = np.random.default_rng(12345).standard_normal((64, ROWS * COLS, int(n) * int(n))) if self.sigma > 0 and mode == 'closest' else np.zeros((0, 1, 1))
        self._xi = np.concatenate([_x, -_x])                                       # fixed antithetic draws: deterministic expectation of the noisy minimum
        self._ukey = None
        self._usable = None
        n = self.n
        off = (np.arange(n) + 0.5) / n - 0.5                      # sub-ray offsets as a fraction of the zone pitch (uniform, centred)
        az_c = np.radians((np.arange(COLS) - (COLS - 1) / 2) * self.azp)
        el_c = np.radians((np.arange(ROWS) - (ROWS - 1) / 2) * self.elp)
        EL, AZ = np.meshgrid(el_c, az_c, indexing='ij')           # (ROWS, COLS), rows = elevation ascending (the zone-cloud order)
        self.az_c, self.el_c = AZ.reshape(-1), EL.reshape(-1)     # (Z,)
        da = np.radians(off * self.azp)
        de = np.radians(off * self.elp)
        if layout == 'two':
            # local (board) angles -> common frame: yaw rotation about z (elevation is preserved), lens origin at y = -+sep/2
            side = np.where(np.arange(COLS) < COLS // 2, -1.0, 1.0)                     # right board = cols 0-7
            ysd = np.tile(side, ROWS)                                                    # (Z,)
            loc_az = (np.tile(np.arange(COLS), ROWS) % 8 - 3.5) * self.azp                 # board-local zone-centre azimuth [deg]
            sa = np.radians(loc_az)[:, None, None] + da[None, None, :]
            se = self.el_c[:, None, None] + de[None, :, None]
            sa, se = np.broadcast_arrays(sa, se)
            sa = sa + np.radians(ysd * self.yaw)[:, None, None]
            self.az_c = np.radians(loc_az + ysd * self.yaw)
            self.orig = np.stack([np.zeros(len(ysd)), ysd * self.sep / 2, np.zeros(len(ysd))], -1)
        else:
            sa = self.az_c[:, None, None] + da[None, None, :]         # (Z, n_el, n_az)
            se = self.el_c[:, None, None] + de[None, :, None]
            sa, se = np.broadcast_arrays(sa, se)
            self.orig = np.zeros((len(self.az_c), 3))
        self.sub = np.stack([np.cos(se) * np.cos(sa), np.cos(se) * np.sin(sa), np.sin(se)], -1).reshape(len(self.az_c), n * n, 3)
        self.cen = np.stack([np.cos(self.el_c) * np.cos(self.az_c), np.cos(self.el_c) * np.sin(self.az_c), np.sin(self.el_c)], -1)
        self._key = None
        self._eff = None

    # ----------------------------------------------------------------- geometry
    @staticmethod
    def _plane_sensor(T, plane):
        """Plane in the sensor frame: n_s . x = d (floor is below the sensor: d < 0)."""
        c, a, b = plane
        nb = np.array([-a, -b, 1.0])
        R, o = T[:3, :3], T[:3, 3]
        return R.T @ nb, float(c - nb @ o)

    def expected_ranges(self, T, plane):
        """(Z,) aggregate floor range per zone for the plane (NaN = no floor return predicted)."""
        ns, d = self._plane_sensor(T, plane)
        den = self.sub @ ns                                        # (Z, K)
        dz = (d - self.orig @ ns)[:, None]                         # plane offset seen from each zone's lens (0 offset for the merged layout)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(den < -1e-6, dz / den, np.nan)
        t = np.where((t > 0) & (t <= self.max_range), t, np.nan)
        if self.sigma > 0 and self.mode == 'closest':      # E[min of noisy sub-ray ranges] (the minimum of K noisy draws is biased short)
            tn = t[None] + self.sigma * self._xi           # (M, Z, K) independent draws per sub-ray
            with np.errstate(all='ignore'):
                mn = np.nanmin(np.where(np.isfinite(tn), tn, np.inf), axis=2)
            mn = np.where(np.isfinite(mn), mn, np.nan)
            with np.errstate(all='ignore'):
                out = np.mean(mn, axis=0)                  # NaN where any draw has no return (zones with no floor at all)
            return out
        return aggregate(t, self.mode, self.gauss, self.merge_report, self.merge_m)

    def effective_dirs(self, T, plane):
        """(Z,3) unit vectors: for each zone the direction (same azimuth as its centre ray) whose floor intersection is exactly the predicted
        aggregate range; the zone-centre ray where no floor return is predicted.  Cached on the (quantised) plane."""
        key = (round(float(plane[0]) / self.quant[0]), round(float(plane[1]) / self.quant[1]), round(float(plane[2]) / self.quant[1]),
               tuple(np.round(np.asarray(T, float).ravel(), 6)))
        if key == self._key:
            return self._eff
        R = self.expected_ranges(T, plane)
        ns, d = self._plane_sensor(T, plane)
        A = ns[0] * np.cos(self.az_c) + ns[1] * np.sin(self.az_c)
        B = ns[2]
        s = np.hypot(A, B)
        phi = np.arctan2(B, A)
        with np.errstate(divide='ignore', invalid='ignore'):
            q = np.clip((d - self.orig @ ns) / (R * s), -1.0, 1.0)
        ac = np.arccos(q)
        e1, e2 = phi + ac, phi - ac
        wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
        e = np.where(np.abs(wrap(e1 - self.el_c)) < np.abs(wrap(e2 - self.el_c)), e1, e2)
        e = wrap(e)
        eff = np.stack([np.cos(e) * np.cos(self.az_c), np.cos(e) * np.sin(self.az_c), np.sin(e)], -1)
        eff = np.where(np.isfinite(R)[:, None] & np.isfinite(eff).all(-1)[:, None], eff, self.cen)
        self._key, self._eff = key, eff
        return eff

    def usable(self, T, plane):
        """(Z,) bool: the predicted floor range of the zone is robust to the plane uncertainty.  The aggregate is re-predicted with the floor
        pitched +-pitch_unc_deg (the IMU / slope-estimate quality); a zone whose floor HEIGHT estimate (range change x sin of the effective
        elevation) moves by more than unc_tol [m] is dropped.  Reason: a zone that spans sub-rays near the sensor range limit (`mean` on the
        grazing row: a 0.86 deg sub-ray flips in and out of range at 4 m) has a floor aggregate that jumps by 0.1-0.3 m for 0.3 deg of pitch,
        so no plane can predict it.  Zones with no predicted floor return are kept."""
        key = (round(float(plane[0]) / 0.002), round(float(plane[1]) / 0.004), round(float(plane[2]) / 0.004),
               tuple(np.round(np.asarray(T, float).ravel(), 6)))
        if key == self._ukey:
            return self._usable
        R0 = self.expected_ranges(T, plane)
        eff = self.effective_dirs(T, plane)
        sin_e = np.abs(eff[:, 2])
        bad = np.zeros(len(R0), bool)
        if self.pitch_unc > 0 and self.unc_tol > 0:
            for sgn in (-1.0, 1.0):
                pl = np.array([plane[0], plane[1] + math.tan(math.radians(sgn * self.pitch_unc)), plane[2]])
                R1 = self.expected_ranges(T, pl)
                with np.errstate(invalid='ignore'):
                    unc = np.abs(R1 - R0) * sin_e
                bad |= np.where(np.isfinite(R0), np.where(np.isfinite(R1), unc > self.unc_tol, True), False)
        self._ukey, self._usable = key, ~bad
        return self._usable

    # ----------------------------------------------------------------- cloud correction
    def zone_index(self, pts):
        """(N,) zone index of each sensor-frame point from its direction, -1 if it is not on a zone-centre ray (tolerance snap_deg)."""
        r = np.linalg.norm(pts, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
            el = np.degrees(np.arcsin(np.clip(pts[:, 2] / r, -1, 1)))
        ia = np.rint(az / self.azp + (COLS - 1) / 2)
        ie = np.rint(el / self.elp + (ROWS - 1) / 2)
        ok = (np.isfinite(ia) & np.isfinite(ie) & (ia >= 0) & (ia < COLS) & (ie >= 0) & (ie < ROWS))
        ia, ie = np.where(ok, ia, 0).astype(int), np.where(ok, ie, 0).astype(int)
        # an exact zone-centre ray has |d az|, |d el| ~ 0; sim / sensor jitter is range-only
        ok &= (np.abs(az - (ia - (COLS - 1) / 2) * self.azp) <= self.snap) & (np.abs(el - (ie - (ROWS - 1) / 2) * self.elp) <= self.snap)
        return np.where(ok, ie * COLS + ia, -1)

    def correct(self, pts, T, plane):
        """pts (N,3) sensor-frame zone cloud (finite, any order) -> same range, effective direction.  Returns (pts', zone_idx, keep): keep is False
        for points of zones whose floor prediction is not robust (usable()); the caller drops them."""
        pts = np.asarray(pts, float)
        zi = self.zone_index(pts)
        m = zi >= 0
        keep = np.ones(len(pts), bool)
        if not m.any():
            return pts, zi, keep
        r = np.linalg.norm(pts[m], axis=1)
        eff = self.effective_dirs(T, plane)
        out = pts.copy()
        out[m] = self.orig[zi[m]] + eff[zi[m]] * r[:, None]
        if self.unc_tol > 0:
            keep[m] = self.usable(T, plane)[zi[m]]
        return out, zi, keep
