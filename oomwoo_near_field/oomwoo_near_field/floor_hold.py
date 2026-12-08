# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in bounded "hold the last good floor" on a failed floor fit.  EXPLORATORY, default OFF.

Why (bench data): with a flat sock ~6 in ahead the steep floor rows are partly covered, the floor
fit fails ('too few inliers'), and the core then (a) relaxes the plane toward the nominal prior and (b) declares the floor unstable
for unstable_hold, during which only points >= h_unstable (25 mm) count - so the ~15 mm sock vanishes exactly when it is closest.
Turning the stability gate off fixes the sock but trusts a possibly wrong plane (a 5 mm prior error plus brief fit
loss gave 2-26 % false stops).  This variant distinguishes INSUFFICIENT floor support from evidence that the floor CHANGED:

On a failed fit whose reason is 'too few inliers' or 'too few steep-ray points' (NOT 'fit out of bounds', which is affirmative
evidence of a step/tilt), keep the current plane and do not renew the unstable hold - but only while ALL of:
  * a good fit was accepted within the last `s` seconds (with finite IMU attitude and pose at that frame),
  * a finite IMU attitude is supplied now and pitch/roll changed by at most `att` degrees since that fit,
  * a finite pose is supplied now and the base travelled (path length) at most `travel` m and turned at most `yaw` deg since.
Otherwise the core behaviour is unchanged (relax toward the prior, unstable hold).  An earlier jump-triggered unstable interval
is never shortened.  Wraps the instance's _blend / process / reset (like far_row.py); core.py and Params are not edited, so the
pinned profile hashes are unchanged.

Spec (env OOMWOO_FLOOR_HOLD): '' / 0 / off = disabled; 'on' = defaults; or comma-separated k=v:
s=<seconds> (default 0.5), att=<deg> (default 0.3), travel=<m> (default 0.10, path length), yaw=<deg> (default 10, accumulated turn).
Any fallback (a non-held failure, a guard violation, non-finite IMU/pose, a degraded-health frame, clock rewind) clears the
anchor; holding re-arms only after a new accepted fit with finite IMU and pose.
Round 29 options (all default off):
  tol=<mm>   CLEAN ANCHOR (with a sock at 6 in the accepted fits are already pulled up 5-10 mm).  An accepted fit
             becomes the anchor only if its height c is within tol of a floor reference; the reference starts at the first
             accepted fit, then stays fixed; it is re-acquired after `reacq` s of mutually consistent non-clean fits (no gap > 0.5 s, no
             fallback in between).
             While holding, the plane is set to the anchor's plane (not the current, possibly pulled, plane).
  still=<s>  a longer hold limit used while the base has not moved (path <= 1 cm, turn <= 1 deg since the anchor).
  imu=1      (only when the detector uses attitude) while holding, re-derive the plane slopes from the CURRENT IMU attitude (core formula, incl. the learned offset), so
             the att guard can be looser; the height c stays the anchor's.
Known limit: the guards cannot see a real vertical floor change during the loss (e.g. a 3-10 mm rise gives the same
false stops as stability off) - bench data must decide whether that matters.
"""
import math
from typing import Optional

import numpy as np

DEFAULTS = {'s': 0.5, 'att': 0.3, 'travel': 0.10, 'yaw': 10.0, 'tol': 0.0, 'reacq': 3.0, 'still': 0.0, 'imu': 0.0}
OPTIONAL0 = ('tol', 'still', 'imu')          # 0 = feature off
HOLD_REASONS = ('too few inliers', 'too few steep-ray points')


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
            raise ValueError(f'OOMWOO_FLOOR_HOLD: unknown key {k!r}')
        kw[k] = float(v)
    if not all(math.isfinite(x) and (x >= 0 if k in OPTIONAL0 else x > 0) for k, x in kw.items()):
        raise ValueError(f'OOMWOO_FLOOR_HOLD: values must be finite and > 0 (tol/still/imu >= 0): {kw}')
    if kw['imu'] not in (0.0, 1.0):
        raise ValueError(f'OOMWOO_FLOOR_HOLD: imu must be 0 or 1: {kw}')
    return kw


def apply(det, spec) -> object:
    """Enable on a detector instance (any NearFieldDetector subclass).  spec: dict from parse_spec or a spec string."""
    kw = parse_spec(spec) if isinstance(spec, str) or spec is None else spec
    if kw is None:
        return det
    orig_blend, orig_process, orig_reset = det._blend, det.process, det.reset
    # good: (t, pitch, roll) of the last accepted fit; path / turn: travel [m] and |yaw| [rad] accumulated since that fit
    st = {'pose': None, 'att': None, 'good': None, 'path': 0.0, 'turn': 0.0, 'prev': None, 'held': 0,
          'plane': None, 'ref': None, 'tref': None, 'cand': None}     # cand: (c, t_first, t_last) of a consistent non-clean run

    def _finite(v):
        return v is not None and all(math.isfinite(float(x)) for x in v)

    def _invalidate():
        st['good'], st['path'], st['turn'], st['cand'] = None, 0.0, 0.0, None

    def process(pts_sensor, pose_odom_base=None, t=0.0, attitude=None):
        pose = tuple(float(x) for x in pose_odom_base) if _finite(pose_odom_base) else None
        att = tuple(float(x) for x in attitude) if _finite(attitude) else None
        st['pose'], st['att'] = pose, att
        pv = st['prev']
        if pose is not None and pv is not None:
            st['path'] += math.hypot(pose[0] - pv[0], pose[1] - pv[1])
            st['turn'] += abs(math.atan2(math.sin(pose[2] - pv[2]), math.cos(pose[2] - pv[2])))
        st['prev'] = pose
        if st['good'] is not None and t < st['good'][0]:            # clock rewind: forget the anchor
            _invalidate()
        res = orig_process(pts_sensor, pose_odom_base, t, attitude)
        h = getattr(res, 'health', None)
        if h is not None and h.get('status') == 'degraded':          # a blocked/dead sensor frame is never a trusted anchor
            _invalidate()
            if st['tref'] is not None and st['tref'] == float(det._t):  # nor a floor reference
                st['ref'] = st['tref'] = None
        return res

    def _can_hold(info):
        g = st['good']
        if info.get('reason') not in HOLD_REASONS or g is None:
            return False
        t = det._t
        lim = kw['s']
        if kw['still'] > 0 and st['path'] <= 0.01 and st['turn'] <= math.radians(1.0):
            lim = max(lim, kw['still'])
        if t - g[0] > lim or t < g[0]:
            return False
        a1, p1 = st['att'], st['pose']
        if a1 is None or p1 is None:
            return False
        if max(abs(a1[0] - g[1]), abs(a1[1] - g[2])) > math.radians(kw['att']):
            return False
        return st['path'] <= kw['travel'] and st['turn'] <= math.radians(kw['yaw'])

    def _blend(th, info, direct=False):
        if th is None and not direct:
            if _can_hold(info):
                st['held'] += 1
                info['floor_held'] = True                 # plane kept, unstable hold NOT renewed
                if kw['tol'] > 0 and st['plane'] is not None:
                    det.plane = st['plane'].copy()       # the clean anchor's plane, not the possibly pulled current one
                if kw['imu'] and det.p.use_attitude and det._att is not None and st['att'] is not None:
                    pp = det.p
                    det.plane[1] = math.tan(st['att'][0] - math.radians(pp.att_pitch_offset_deg)) + det._off[0]
                    det.plane[2] = -math.tan(st['att'][1] - math.radians(pp.att_roll_offset_deg)) + det._off[1]
                c, a, b = det.plane
                info['height'] = float(-c)
                info['pitch_deg'] = float(math.degrees(math.atan(-a)))
                info['roll_deg'] = float(math.degrees(math.atan(b)))
                return None
            _invalidate()                                 # any fallback re-arms only after a NEW accepted fit
            return orig_blend(th, info, direct)
        r = orig_blend(th, info, direct)
        if th is not None and st['att'] is not None and st['pose'] is not None:
            if kw['tol'] > 0 and not _clean(th):
                return r                                  # accepted but not clean: keep the older anchor (it ages out)
            st['good'] = (float(det._t), st['att'][0], st['att'][1])
            st['plane'] = np.array(det.plane, float).copy()   # the working (smoothed) plane of this clean frame
            st['path'] = st['turn'] = 0.0
        elif th is not None:
            _invalidate()
        return r

    def _clean(th):
        """Reference: the first accepted fit, then FIXED (no slow follow: it crept into the contaminated band).
        Re-acquired only after `reacq` s of non-clean accepted fits that agree with each other within tol, without gaps > 0.5 s
        and without any fallback in between .  Even then a persistent object cannot be told from a new floor."""
        c, t, tol = float(th[0]), float(det._t), kw['tol'] / 1000.0
        if st['ref'] is None:
            st['ref'], st['tref'], st['cand'] = c, t, None
            return True
        if abs(c - st['ref']) <= tol:
            st['cand'] = None
            return True
        cd = st['cand']
        if cd is None or abs(c - cd[0]) > tol or t - cd[2] > 0.5:
            st['cand'] = (c, t, t)
            return False
        st['cand'] = (cd[0], cd[1], t)
        if t - cd[1] >= kw['reacq']:                      # a consistent new floor height (rug, ramp) - or a persistent object
            st['ref'], st['tref'], st['cand'] = c, t, None
            return True
        return False

    def reset():
        _invalidate()
        st['held'], st['prev'], st['plane'], st['ref'], st['tref'] = 0, None, None, None, None
        return orig_reset()

    det._blend, det.process, det.reset = _blend, process, reset
    det.floor_hold = kw
    det._floor_hold_state = st
    return det
