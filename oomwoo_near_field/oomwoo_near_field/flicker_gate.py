# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in temporal gate on MARGINAL obstacle evidence.  EXPLORATORY, default OFF.

Why (bench data): on empty carpet a far-row zone
occasionally reads ~45 mm short, i.e. a lone ~11 mm "obstacle" ~0.40 m ahead.  No floor endpoint ever lands in that 20 mm memory
cell, so it is never cleared, and the 4 s ttl is renewed by the next rare flicker: the detector confirms a phantom obstacle on a
stationary (or slowly moving / rotating) robot.  Real low objects (flat socks, domes) are seen in consecutive frames at the same
place; the flickers are isolated in time.

Rule: a live obstacle point whose height above the fitted floor is below `h` may enter the obstacle memory only if
some live obstacle point (any height) from an EARLIER frame, at most `dt` seconds old, lies within `r` metres of it (odom frame when
a pose is given, so robot motion is accounted for; base frame in live-only mode).  Stronger evidence (>= h) is never gated; floor
fitting, clearing and the memory itself are untouched.  Applied after classification, before memory marking, by wrapping the
instance's _finish (like far_row.py).  Not a Params field and core.py is not edited: the pinned profile hashes are unchanged.

Spec (env OOMWOO_FLICKER_GATE): '' / 0 / off = disabled; 'on' = defaults; or comma-separated k=v:
h=<m> (default 0.015), dt=<s> (default 0.20), r=<m> (default 0.10), k=<n> (default 1): the number of DISTINCT earlier frames
within dt that must each hold a live point within r (k=1 turns a per-frame flicker rate p into ~p^2 only).
"""
import math
from typing import Optional

import numpy as np

DEFAULTS = {'h': 0.015, 'dt': 0.20, 'r': 0.10, 'k': 1.0}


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
            raise ValueError(f'OOMWOO_FLICKER_GATE: unknown key {k!r}')
        kw[k] = float(v)
    if not all(math.isfinite(x) and x > 0 for x in kw.values()):
        raise ValueError(f'OOMWOO_FLICKER_GATE: values must be finite and > 0: {kw}')
    if kw['k'] != int(kw['k']):
        raise ValueError(f'OOMWOO_FLICKER_GATE: k must be a whole number: {kw}')
    return kw


def _to_odom(xy, pose):
    if pose is None:
        return np.asarray(xy, float)
    px, py, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    return np.column_stack([px + c * xy[:, 0] - s_ * xy[:, 1], py + s_ * xy[:, 0] + c * xy[:, 1]])


def apply(det, spec) -> object:
    """Enable on a detector instance (any NearFieldDetector subclass).  spec: dict from parse_spec or a spec string.
    History of earlier frames' live obstacle points is dropped on odometry jump, time going backwards, or pose/no-pose switch."""
    kw = parse_spec(spec) if isinstance(spec, str) or spec is None else spec
    if kw is None:
        return det
    orig = det._finish
    st = {'hist': [], 't': None, 'pose': None, 'mode': None}     # hist: list of (t, (N,2) xy) from earlier frames

    def _finish(obs_live, floor_pts, pose, t, fit_info):
        obs = np.asarray(obs_live, float).reshape(-1, 4)
        mode = pose is not None
        lp = st['pose']
        if (st['t'] is not None and t < st['t']) or st['mode'] is not None and st['mode'] != mode or (
                mode and lp is not None and math.hypot(pose[0] - lp[0], pose[1] - lp[1]) > det.p.jump_dist):
            st['hist'].clear()
        st['t'], st['pose'], st['mode'] = t, pose, mode
        st['hist'] = [(tt, xy) for tt, xy in st['hist'] if t - tt <= kw['dt'] and tt < t]
        held = 0
        xy_now = _to_odom(obs[:, :2], pose) if len(obs) else np.zeros((0, 2))
        if len(obs):
            low = obs[:, 3] < kw['h']
            if low.any():
                q = xy_now[low]
                n_sup = np.zeros(len(q), int)               # distinct earlier frames supporting each low point
                for _, P in st['hist']:
                    if len(P):
                        n_sup += (((q[:, None, :] - P[None, :, :]) ** 2).sum(-1) <= kw['r'] ** 2).any(axis=1)
                ok_low = n_sup >= kw['k']
                keep = np.ones(len(obs), bool)
                keep[np.flatnonzero(low)] = ok_low
                held = int((~keep).sum())
                obs_in = obs[keep]
            else:
                obs_in = obs
        else:
            obs_in = obs
        if len(xy_now):
            st['hist'].append((t, xy_now))           # every live point (gated or not) is evidence for later frames
        fit_info['flicker_held'] = held
        return orig(obs_in, floor_pts, pose, t, fit_info)

    orig_reset = det.reset

    def reset():                                     # a detector reset also forgets the gate history
        st['hist'].clear()
        st['t'] = st['pose'] = st['mode'] = None
        return orig_reset()

    det._finish = _finish
    det.reset = reset
    det.flicker_gate = kw
    return det
