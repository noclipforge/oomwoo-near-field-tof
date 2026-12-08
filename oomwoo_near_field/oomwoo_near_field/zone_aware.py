# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in ZONE-AWARE input handling for an 8x8 ToF zone cloud.  EXPLORATORY, default OFF (env OOMWOO_ZONE_AWARE).

Needs the input cloud to keep ZONE IDENTITY: row i of pts_sensor = zone i (64 rows, NaN = no return), as the bench replay feeds it.
Two independent options:

fitx=1    "12x": points the caller marks with `fit_exclude` (e.g. VL53L7CX status-12 returns, which count as obstacle
          evidence only) still count as obstacle evidence but are kept OUT of the floor fit.  The mask is aligned to the points the core keeps
          (finite, min/max range); a misalignment is counted in fit_info['fitx_misaligned'] and that frame is fitted unmasked.
zp=<n>    SAME-ZONE PERSISTENCE for grazing rays ('zp2' = the two-target variant): a return from a zone whose ray is
          shallower than zp_el degrees (sensor frame; the far floor row) that stands >= zp_h above the CURRENT floor plane is dropped from
          the frame unless the SAME zone also stood >= zp_h in each of the previous n frames.  Rationale (bench data): single far-row
          spikes come from near-row crosstalk on a grazing ray; neighbouring far-row zones are ~4 cm apart, so a spatial gate (flicker_gate,
          r 5 cm) lets their independent flickers confirm each other, while a real object stays in the same zone.  Steeper rows untouched.
          Known cost: a real low object must persist n+1 frames in one far-row zone (motion moves objects between zones: untested).
zp12=<n> the same same-zone persistence for the points the caller flags with `fit_exclude` (status 12) in ANY row: one bench take had a
          single status-12 return reading 36 mm in a steep-row zone, which h_instant (30 mm) confirmed on one hit and memory held for 4 s.
History rules: a history frame counts only if it follows the previous frame within `gap` s (default 0.3 s), the
clock did not go back or repeat, odometry did not jump (> jump_dist), and (zp12) the caller supplied the flags that frame; otherwise the
history restarts.  Only in-range returns (min/max range) set history flags.  Yaw differences are wrapped to +-pi.
Semantics: the height test uses the PREVIOUS frame's plane (the core fits after this pre-filter), and a dropped return is removed from
the whole frame (obstacle evidence, floor fit and clearing), not only from obstacle evidence.
fitx alignment: excluded points are matched by base-frame position inside _fit_floor (robust to health drops / float32 rounding).
Spec: '' / off = disabled; 'on' = fitx=1,zp=2,zp12=2; or k=v list: fitx=0|1, zp=<frames>, zp_h=<m, 0.006>, zp_el=<deg, -15>.
Wraps the instance's process / _fit_floor / reset; core.py and Params untouched (pinned profile hashes unchanged).
"""
import math
from typing import Optional

import numpy as np

DEFAULTS = {'fitx': 1.0, 'zp': 2.0, 'zp_h': 0.006, 'zp_el': -15.0, 'zp12': 2.0, 'gap': 0.30}


def parse_spec(spec: Optional[str]) -> Optional[dict]:
    s = (spec or '').replace(' ', '').lower()
    if s in ('', '0', 'off', 'none', 'false'):
        return None
    kw = dict(DEFAULTS)
    if s in ('1', 'on', 'true'):
        return kw
    kw['fitx'], kw['zp'], kw['zp12'] = 0.0, 0.0, 0.0      # explicit list: only what is named is on
    for part in s.split(','):
        k, _, v = part.partition('=')
        if k not in DEFAULTS:
            raise ValueError(f'OOMWOO_ZONE_AWARE: unknown key {k!r}')
        kw[k] = float(v)
    if kw['fitx'] not in (0.0, 1.0) or kw['zp'] < 0 or kw['zp'] != int(kw['zp']) or kw['zp12'] < 0 or kw['zp12'] != int(kw['zp12']) or not math.isfinite(kw['zp_h']) or kw['zp_h'] <= 0 or not math.isfinite(kw['gap']) or kw['gap'] <= 0:
        raise ValueError(f'OOMWOO_ZONE_AWARE: bad values {kw}')
    return kw


def apply(det, spec, zone_az=None, zone_el=None) -> object:
    """zone_az / zone_el (64, rad, sensor frame): fixed zone directions.  With them and a pose, the same-zone history is YAW-COMPENSATED:
    a previous frame's flag is taken from the zone that pointed at the same world bearing then (turning moves an object across zones)."""
    kw = parse_spec(spec) if isinstance(spec, str) or spec is None else spec
    if kw is None:
        return det
    if getattr(det, 'zone', None) is not None:
        raise ValueError('zone_aware needs the thin-ray layout (zone_model off): the zone model reorders/drops points')
    orig_process, orig_fit, orig_reset = det.process, det._fit_floor, det.reset
    n = int(kw['zp']); n12 = int(kw['zp12'])
    st = {'ex_pb': None, 'hist': [], 'hist12': [], 'mis': 0, 'dropped': 0, 'dropped12': 0, 'last': None}
    comp = None
    if zone_az is not None and zone_el is not None:
        az_ = np.asarray(zone_az, float).reshape(64); el_ = np.round(np.degrees(np.asarray(zone_el, float).reshape(64)), 1)
        groups = [np.flatnonzero(el_ == e) for e in np.unique(el_)]
        step = float(np.median(np.diff(np.sort(az_[groups[0]])))) if len(groups[0]) > 1 else np.radians(7.5)
        comp = (az_, groups, step)

    def _mapped(m, dy):
        """flags m of a frame dy radians of yaw ago, re-indexed to the zones that now point at the same world bearings"""
        dy = math.atan2(math.sin(dy), math.cos(dy))
        if comp is None or abs(dy) < 1e-9:
            return m
        az_, groups, step = comp
        out = np.zeros(64, bool)
        for g in groups:
            tgt = az_[g] + dy
            j = np.abs(az_[g][None, :] - tgt[:, None]).argmin(1)
            ok = np.abs(az_[g][j] - tgt) <= 0.5 * step
            out[g[ok]] = m[g[j[ok]]]
        return out

    def process(pts_sensor, pose_odom_base=None, t=0.0, attitude=None, fit_exclude=None):
        P = np.array(pts_sensor, float).reshape(-1, 3)
        ex_in = None if fit_exclude is None else np.asarray(fit_exclude, bool).reshape(-1)
        if ex_in is not None and len(ex_in) != len(P):
            raise ValueError('fit_exclude must align with pts_sensor rows')
        lt = st['last']                                         # (t, pose) of the previous frame
        if lt is not None and (t <= lt[0] or t - lt[0] > kw['gap'] or (pose_odom_base is not None and lt[1] is not None and
                               math.hypot(pose_odom_base[0] - lt[1][0], pose_odom_base[1] - lt[1][1]) > det.p.jump_dist)):
            st['hist'], st['hist12'] = [], []
        st['last'] = (float(t), None if pose_odom_base is None else tuple(float(x) for x in pose_odom_base))
        if ex_in is None:
            st['hist12'] = []
        if n > 0 or (n12 > 0 and ex_in is not None):
            if len(P) != 64:
                raise ValueError('zone_aware zp needs 64 rows (row = zone)')
            R, o = det.T[:3, :3], det.T[:3, 3]
            fin = np.isfinite(P).all(1)
            el = np.degrees(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1])))
            pb = P @ R.T + o
            c, a, b = det.plane
            h = pb[:, 2] - (c + a * pb[:, 0] + b * pb[:, 1])
            rr = np.linalg.norm(np.where(fin[:, None], P, 0.0), axis=1)
            inr = fin & (rr >= det.p.min_range) & (rr <= det.p.max_range)
            hz = inr & (h >= kw['zp_h'])                      # zone stands above the previous plane this frame (raw, pre-filter)
            yaw = None if pose_odom_base is None else float(pose_odom_base[2])
            def persist(hist, k):
                ok = np.ones(64, bool)
                if len(hist) >= k:
                    for prev, yp in hist[-k:]:
                        ok &= prev if (yaw is None or yp is None) else _mapped(prev, yaw - yp)
                else:
                    ok[:] = False
                return ok
            drop = np.zeros(64, bool)
            if n > 0:
                grazing = el > kw['zp_el']
                drop |= grazing & hz & ~persist(st['hist'], n)
                st['hist'] = (st['hist'] + [(hz, yaw)])[-n:]
            if n12 > 0 and ex_in is not None:
                d12 = ex_in & hz & ~persist(st['hist12'], n12)
                st['dropped12'] += int(d12.sum())
                drop |= d12
                st['hist12'] = (st['hist12'] + [(hz, yaw)])[-n12:]
            st['dropped'] += int(drop.sum())
            P[drop] = np.nan
        if kw['fitx'] and ex_in is not None:
            sel = ex_in & np.isfinite(P).all(1)
            R, o = det.T[:3, :3], det.T[:3, 3]
            st['ex_pb'] = (P[sel] @ R.T + o) if sel.any() else None
        else:
            st['ex_pb'] = None
        res = orig_process(P, pose_odom_base, t, attitude)
        res.floor['zp_dropped'] = st['dropped']
        res.floor['zp12_dropped'] = st['dropped12']
        res.floor['fitx_misaligned'] = st['mis']
        return res

    def _fit_floor(pb, el, rng):
        X = st['ex_pb']
        if X is None or len(pb) == 0:
            return orig_fit(pb, el, rng)
        d2 = ((np.asarray(pb, float)[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        if not (d2.min(0) <= 1e-6).all():
            st['mis'] += 1                                      # an excluded point is not in the fit input (health / range drop): harmless
        k = ~(d2.min(1) <= 1e-6)                                # 1 mm match: float32 / health safe
        return orig_fit(pb[k], el[k], rng[k])

    def reset():
        st['ex_pb'], st['hist'], st['hist12'], st['last'] = None, [], [], None
        return orig_reset()

    det.process, det._fit_floor, det.reset = process, _fit_floor, reset
    det.zone_aware = kw
    det._zone_aware_state = st
    return det
