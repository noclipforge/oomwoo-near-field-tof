# Copyright 2026 OOMWOO contributors; Apache-2.0.
"""High-fidelity ToF 'zone sensor' (exploration, default OFF).  numpy only.

The sim casts ONE thin ray per zone (16 x 8 gpu_lidar).  Zone mode asks Gazebo for an N x N grid of sub-rays per zone (one denser gpu_lidar,
see dense_params / tools/zone_world.launch.py) and `ZoneSensor` collapses each zone's sub-rays into ONE range, placed on the zone's CENTRAL ray, so
the output is the usual 128-point organised cloud (rows = elevation ascending, cols = azimuth ascending) and the detector runs unmodified.

Zone footprint = the sim's zone pitch (8.0 deg az x 60/7 deg el) so that the dense grid is uniform; the real zone is 7.5 x 7.5 deg.

Modes: closest | mean | weighted | merge600.   Env: ZONE_SENSOR="mode=closest,n=5,sigma=0.002,offset=0.003,drift=0.002,drift_period=30,seed=1,gauss=0.5,merge_report=nearest"
(unset / empty / off = zone mode OFF).
"""
import math
import os

import numpy as np

COLS, ROWS = 16, 8
HPITCH = 120.0 / (COLS - 1)          # 8.0 deg between zone centres
VPITCH = 60.0 / (ROWS - 1)           # 8.571 deg
TPITCH = 7.5                          # real VL53L7CX zone pitch [deg] (8 x 8 zones, 60 deg FoV)
MODES = ('closest', 'mean', 'weighted', 'merge600')
MODES_ALL = MODES + ('thin',)          # 'thin' = the centre sub-ray of the zone (n odd): the thin-ray reference in the SAME layout / mount, for A/B runs
MERGE_M = 0.600                       # ST UM3038 sec 4.10: ~600 mm minimum separation to resolve two targets (assumption: taken from a secondary note, the manual was not checked)


def dense_params(n, layout='merged'):
    """gpu_lidar sample counts / angle limits [rad] of the dense sensor: N sub-rays per zone per axis, uniform, zone centres exactly on the old rays.
    layout 'two': ONE of the two real-geometry sensors (8 x 8 zones, 7.5 deg pitch, 60 x 60 deg), see TwoSensor."""
    if not 3 <= n <= 9:
        raise ValueError('zone n must be 3..9')
    if layout == 'two':
        h = math.radians(30.0 - TPITCH / (2 * n))
        return dict(h_samples=8 * n, v_samples=8 * n, h_half=h, v_half=h)
    hh = math.radians(60.0 + HPITCH / 2 - HPITCH / (2 * n))
    vv = math.radians(30.0 + VPITCH / 2 - VPITCH / (2 * n))
    return dict(h_samples=COLS * n, v_samples=ROWS * n, h_half=hh, v_half=vv)


def centre_dirs():
    az = np.radians(np.linspace(-60, 60, COLS))
    el = np.radians(np.linspace(-30, 30, ROWS))
    A, E = np.meshgrid(az, el)
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)


def _wmean(r, w):
    s = w.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, (w * np.where(np.isfinite(r), r, 0)).sum(-1) / s, np.nan)


def aggregate(r, mode='closest', refl=None, gauss=0.0, merge_report='nearest', merge_m=MERGE_M):
    """r (Z, K) sub-ray ranges per zone (non-finite = no return); refl (Z,K) per-sub-ray reflectivity weight (default 1);
    gauss = sigma of a gaussian weight across the zone as a fraction of the half width (0 = flat); K = n*n sub-rays row-major (el, az).
    -> (Z,) one range per zone, NaN = no return."""
    r = np.asarray(r, float)
    ok = np.isfinite(r) & (r > 0)
    rr = np.where(ok, r, np.nan)
    w = np.ones_like(rr) if refl is None else np.asarray(refl, float)
    if gauss and gauss > 0:
        n = int(round(math.sqrt(r.shape[1])))
        u = (np.arange(n) + 0.5) / n * 2 - 1                          # -1..1 across the zone
        g = np.exp(-0.5 * (u[:, None] ** 2 + u[None, :] ** 2) / gauss ** 2).reshape(-1)
        w = w * g[None, :]
    if mode == 'thin':
        K = r.shape[1]
        if K % 2 == 0:
            raise ValueError('thin needs an odd sub-ray count (n odd)')
        return rr[:, K // 2]
    if mode == 'closest':
        with np.errstate(all='ignore'):
            out = np.nanmin(np.where(ok, rr, np.inf), axis=1)
        return np.where(np.isfinite(out), out, np.nan)
    if mode == 'mean':
        return _wmean(rr, ok * w * 1.0) if gauss else _wmean(rr, ok.astype(float))
    e = np.where(ok, w / np.where(ok, rr, 1.0) ** 2, 0.0)             # return energy ~ refl / r^2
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
    raise ValueError(f'unknown zone mode {mode}')


class ZoneSensor:
    def __init__(self, mode='closest', n=5, sigma=0.0, offset=0.0, drift=0.0, drift_period=30.0, seed=0, gauss=0.0,
                 merge_report='nearest'):
        if mode not in MODES_ALL:
            raise ValueError(f'zone mode {mode!r} not in {MODES_ALL}')
        dense_params(n)
        self.mode, self.n, self.sigma, self.gauss, self.merge_report = mode, int(n), float(sigma), float(gauss), merge_report
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.offset = rng.normal(0.0, float(offset), ROWS * COLS) if offset else np.zeros(ROWS * COLS)   # fixed pattern [m], per zone
        self.drift, self.drift_period = float(drift), float(drift_period)
        self.phase = rng.uniform(0, 2 * math.pi, ROWS * COLS)
        self.dirs = centre_dirs()
        self.t0 = None

    def ranges(self, dense, refl=None):
        """dense (8n*16n, 3) xyz or (8n*16n,) ranges in the sensor frame, row-major rows=elevation ascending -> (128,) zone ranges."""
        n = self.n
        d = np.asarray(dense, float)
        r = np.linalg.norm(d, axis=-1) if d.ndim == 2 else d
        r = np.where(np.isfinite(d).all(axis=-1) if d.ndim == 2 else np.isfinite(d), r, np.nan)
        if r.size != ROWS * n * COLS * n:
            raise ValueError(f'zone mode n={n} expects {ROWS * n * COLS * n} points, got {r.size} (sim launched with tools/zone_world.launch.py ZONE_N={n}?)')
        sub = r.reshape(ROWS, n, COLS, n).transpose(0, 2, 1, 3).reshape(ROWS * COLS, n * n)
        w = None
        if refl is not None:
            w = np.asarray(refl, float).reshape(ROWS, n, COLS, n).transpose(0, 2, 1, 3).reshape(ROWS * COLS, n * n)
        return aggregate(sub, self.mode, w, self.gauss, self.merge_report)

    def __call__(self, dense, stamp=0.0, refl=None):
        """-> (128, 3) float64 zone cloud (NaN = no return) on the zone-centre rays."""
        z = self.ranges(dense, refl)
        if self.sigma:
            z = z + self.rng.normal(0.0, self.sigma, z.shape)
        z = z + self.offset
        if self.drift:
            if self.t0 is None:
                self.t0 = stamp
            z = z + self.drift * np.sin(2 * math.pi * (stamp - self.t0) / self.drift_period + self.phase)
        return self.dirs * z[:, None]


def two_centre_dirs(yaw_deg=30.0):
    """(128, 3) zone-centre unit vectors in the COMMON (tof_front_link) frame of the two-sensor layout, rows = elevation ascending, cols = azimuth ascending
    (cols 0-7 = right sensor at -yaw, cols 8-15 = left sensor at +yaw); same shape / order as centre_dirs()."""
    off = (np.arange(8) - 3.5) * TPITCH
    out = np.zeros((ROWS, COLS, 3))
    for side, yaw in ((0, -yaw_deg), (1, yaw_deg)):
        el = np.radians(off)[:, None]
        az = np.radians(off + yaw)[None, :]
        E, A = np.broadcast_arrays(el, az)
        out[:, side * 8:(side + 1) * 8] = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    return out.reshape(-1, 3)


class TwoSensor(ZoneSensor):
    """Two VL53L7CX-like boards: 8 x 8 zones each, 7.5 deg pitch, yaw -+`yaw` deg, lenses `sep` m apart (y = -+sep/2 in the link frame).  Each board is one dense
    gpu_lidar (dense_params(n, 'two')); call with (dense_right, dense_left), each (8n*8n,3) xyz or ranges in ITS OWN sensor frame, rows = elevation ascending.
    Output (128,3): zone c's range placed on the zone-centre direction of the COMMON frame from the common origin (r * d_c).  The true lens origin differs by sep/2
    (12.5 mm): detector-side `ZoneFloorModel(layout='two')` knows the lens positions and rebuilds the exact point from range + zone (adapter contract)."""

    def __init__(self, mode='closest', n=5, yaw=30.0, sep=0.025, **kw):
        super().__init__(mode, n, **kw)
        self.yaw, self.sep = float(yaw), float(sep)
        self.dirs = two_centre_dirs(self.yaw)

    def ranges(self, dense, refl=None):
        n = self.n
        if len(dense) != 2:
            raise ValueError('TwoSensor needs (dense_right, dense_left)')
        z = []
        for d in dense:
            d = np.asarray(d, float)
            r = np.linalg.norm(d, axis=-1) if d.ndim == 2 else d
            r = np.where(np.isfinite(d).all(axis=-1) if d.ndim == 2 else np.isfinite(d), r, np.nan)
            if r.size != 64 * n * n:
                raise ValueError(f'two-sensor n={n} expects {64 * n * n} points per board, got {r.size}')
            sub = r.reshape(8, n, 8, n).transpose(0, 2, 1, 3).reshape(64, n * n)
            z.append(aggregate(sub, self.mode, None, self.gauss, self.merge_report).reshape(8, 8))
        return np.concatenate(z, axis=1).reshape(-1)          # (8 rows, 16 cols): right board cols 0-7, left 8-15


def parse_spec(s):
    kv = {}
    for part in (s or '').replace(' ', '').split(','):
        if part:
            k, _, v = part.partition('=')
            kv[k] = v
    return kv


def from_env(env=None):
    """ZoneSensor from ZONE_SENSOR (None = OFF: nothing is created, current behaviour)."""
    s = (env if env is not None else os.environ).get('ZONE_SENSOR', '').strip()
    if not s or s.lower() in ('off', '0', 'none'):
        return None
    kv = parse_spec(s)
    num = {'n': int, 'sigma': float, 'offset': float, 'drift': float, 'drift_period': float, 'seed': int, 'gauss': float}
    two = {'yaw': float, 'sep': float}
    kw = {k: num[k](v) for k, v in kv.items() if k in num}
    unk = set(kv) - set(num) - {'mode', 'merge_report', 'layout', 'yaw', 'sep', 'h', 'pitch'}
    if unk:
        raise ValueError(f'ZONE_SENSOR: unknown keys {sorted(unk)}')
    if 'merge_report' in kv:
        kw['merge_report'] = kv['merge_report']
    if kv.get('layout', 'merged') == 'two':
        return TwoSensor(kv.get('mode', 'closest'), yaw=float(kv.get('yaw', 30.0)), sep=float(kv.get('sep', 0.025)), **kw)
    return ZoneSensor(kv.get('mode', 'closest'), **kw)


def layout_from_env(env=None):
    """None (merged 16 x 8, current behaviour) or dict(yaw, sep [m], h [mm sensor height above the floor], pitch [deg, + = nose down]) for ZONE_SENSOR layout=two."""
    s = (env if env is not None else os.environ).get('ZONE_SENSOR', '').strip()
    if not s or s.lower() in ('off', '0', 'none'):
        return None
    kv = parse_spec(s)
    if kv.get('layout', 'merged') != 'two':
        return None
    return dict(yaw=float(kv.get('yaw', 30.0)), sep=float(kv.get('sep', 0.025)), h=float(kv.get('h', 46.0)), pitch=float(kv.get('pitch', 0.0)))


def zone_n_from_env(env=None):
    z = from_env(env)
    return None if z is None else z.n
