# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Tiny numpy ray-caster that mimics the 16x8 ToF so the core can be tested
without Gazebo.  Scene: floor z=0, oriented boxes, horizontal cylinders."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

H_SAMPLES, V_SAMPLES = 16, 8
HFOV, VFOV = 120.0, 60.0
RANGE_MAX = 4.0
BASE_Z = 0.013          # base_link height above floor
MOUNT = (0.1745, 0.0, 0.033)


def nominal_dirs(h_samples=H_SAMPLES, v_samples=V_SAMPLES, hfov=HFOV, vfov=VFOV):
    az = np.radians(np.linspace(-hfov / 2, hfov / 2, h_samples))
    el = np.radians(np.linspace(-vfov / 2, vfov / 2, v_samples))
    A, E = np.meshgrid(az, el)            # rows = elevation (ring), cols = azimuth
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    return d.reshape(-1, 3), np.degrees(E).reshape(-1)


@dataclass
class Box:
    x: float; y: float; yaw: float       # centre on floor, yaw of the long axis
    sx: float; sy: float; sz: float      # size along local x, y, z

@dataclass
class Cylinder:
    x: float; y: float; yaw: float       # axis direction = yaw
    radius: float; length: float


def rot_zyx(yaw, pitch=0.0, roll=0.0):
    cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch),
                              math.sin(pitch), math.cos(roll), math.sin(roll))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _hit_box(o, d, b: Box):
    R = rot_zyx(b.yaw)
    ol = R.T @ (o - np.array([b.x, b.y, 0.0]))
    dl = d @ R                                    # (N,3) local dirs
    lo = np.array([-b.sx / 2, -b.sy / 2, 0.0]); hi = np.array([b.sx / 2, b.sy / 2, b.sz])
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (lo - ol) / dl
        t2 = (hi - ol) / dl
    tmin = np.minimum(t1, t2); tmax = np.maximum(t1, t2)
    tmin = np.where(np.isnan(tmin), -np.inf, tmin); tmax = np.where(np.isnan(tmax), np.inf, tmax)
    # parallel rays: inside slab check
    par = np.abs(dl) < 1e-12
    inside = (ol >= lo) & (ol <= hi)
    tmin = np.where(par, np.where(inside, -np.inf, np.inf), tmin)
    tmax = np.where(par, np.where(inside, np.inf, -np.inf), tmax)
    t0 = tmin.max(axis=1); t1_ = tmax.min(axis=1)
    return np.where((t0 <= t1_) & (t1_ > 0), np.maximum(t0, 1e-6), np.inf)


def _hit_cyl(o, d, c: Cylinder):
    R = rot_zyx(c.yaw)
    ol = R.T @ (o - np.array([c.x, c.y, 0.0]))
    dl = d @ R
    # circle in local (y, z) about (0, radius)
    oy, oz = ol[1], ol[2] - c.radius
    a = dl[:, 1] ** 2 + dl[:, 2] ** 2
    bq = 2 * (oy * dl[:, 1] + oz * dl[:, 2])
    cq = oy ** 2 + oz ** 2 - c.radius ** 2
    disc = bq ** 2 - 4 * a * cq
    with np.errstate(invalid='ignore', divide='ignore'):
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        t = (-bq - sq) / (2 * a)
    xloc = ol[0] + t * dl[:, 0]
    ok = (disc >= 0) & (t > 0) & (np.abs(xloc) <= c.length / 2)
    return np.where(ok, t, np.inf)


def scan(x, y, yaw, objects: List = (), pitch=0.0, roll=0.0, base_z=BASE_Z,
         rng: Optional[np.random.Generator] = None, sigma=0.005, floor_tilt=None):
    """Return (pts_sensor (N,3) with inf for no-return, elevations_deg).
    pitch>0 = nose UP.  floor_tilt: unused (tilt the robot instead)."""
    dirs_s, el = nominal_dirs()
    # robot rotation (nose-up pitch is a rotation about -y in REP-103 -> use -pitch)
    Rb = rot_zyx(yaw, -pitch, roll)
    pos_b = np.array([x, y, base_z])
    o = pos_b + Rb @ np.array(MOUNT)
    d = dirs_s @ Rb.T
    t = np.full(len(d), np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        tf = np.where(d[:, 2] < -1e-9, -o[2] / d[:, 2], np.inf)
    t = np.minimum(t, tf)
    for ob in objects:
        t = np.minimum(t, _hit_box(o, d, ob) if isinstance(ob, Box) else _hit_cyl(o, d, ob))
    if rng is not None:
        t = t + rng.normal(0, sigma, size=t.shape)
    t = np.where((t > RANGE_MAX) | (t < 0.02), np.inf, t)
    return dirs_s * t[:, None], el
