# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Pure-numpy core of the near-field obstacle detector (no ROS imports).

Pipeline per depth frame (points in the SENSOR frame, any organisation):

1. transform to base frame (static mount),
2. fit a floor plane  z = c + a*x + b*y  from the steep downward rays only
   (sensor-frame elevation < ``fit_el_max_deg``), robustly (gated, ridge-
   regularised toward the nominal flat floor),
3. classify every point by HEIGHT above that plane (+ an optional secondary
   range-shortening gate on floor-bound rays),
4. keep obstacle evidence in a short-lived odom-frame grid memory (mark from
   obstacle points, decay from floor hits in the same cell) so that an
   obstacle seen by one row survives the blind band between rows,
5. report nearest obstacle (distance, bearing, estimated height).

Base frame: x forward, y left, z up (REP-103).  Heights are metres above the
fitted floor plane.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Dict, Optional, Tuple

import numpy as np


# Named parameter profiles (overrides on top of the Params defaults).  The YAML files in config/ must agree
# with these (tests/test_core_profiles.py checks it).
#   baseline_u3: the early core, i.e. BEFORE slope adaptation and roughness-
#   adaptive thresholds, sensor health off.  Used as the frozen comparison profile.
#   final: the shipped detector: slope adaptation + roughness-adaptive thresholds (capped), health off.
#   Pins the feature flags so that a later change of a default cannot silently change the arm.
#   final_noslope: final with slope adaptation off (arm to decide on the parked-obstacle absorption).
#   final_noimu: final without the IMU attitude input (cloud-only floor fit; node: imu_topic '').
#   Each profile has a yaml (config/near_field_<name>.yaml; launch profile:=<name>, stacks in oomwoo_near_field.profiles)
#   and a pinned hash of the fully resolved parameter set (config/PROFILES_HASHES.json, tests/test_core_profiles.py).
PROFILES: Dict[str, Dict] = {
    'default': {},
    'final': dict(att_adapt=True, rough_adapt=True, health=False, rough_max=0.010),
    'baseline_u3': dict(att_adapt=False, rough_adapt=False, health=False),
    'final_noslope': dict(att_adapt=False, rough_adapt=True, health=False, rough_max=0.010),
    'final_noimu': dict(att_adapt=True, rough_adapt=True, health=False, rough_max=0.010, use_attitude=False),
}


@dataclass
class Params:
    # --- geometry / ranges -------------------------------------------------
    min_range: float = 0.04          # [m] sensor-frame range window
    max_range: float = 1.2           # [m] ignore everything farther
    base_radius: float = 0.1745      # [m] robot footprint radius (for clearance)
    floor_z_prior: float = -0.013    # [m] nominal floor z in base_link
    # --- floor plane fit ---------------------------------------------------
    fit_el_max_deg: float = -10.0    # rays steeper than this feed the fit
    fit_max_range: float = 0.5
    refine_gate: float = 0.004       # [m] stage 2: add any floor-bound ray within this
    refine_max_range: float = 1.0
    min_fit_pts: int = 10
    sigma_range: float = 0.005       # assumed range noise (ridge weighting)
    prior_sigma_c: float = 0.02      # [m] prior std of floor height offset
    prior_sigma_slope: float = 0.05  # [rad] prior std of pitch/roll (~3 deg)
    fit_gates: Tuple[float, ...] = (0.03, 0.012, 0.008)  # residual gates [m] (cloud-only fit path)
    imu_fit_gates: Tuple[float, ...] = (0.03, 0.012, 0.006)  # residual gates [m] of the IMU (height-only) fit path
    max_fit_offset: float = 0.04     # reject fits farther than this from prior
    max_fit_slope: float = 0.12      # [rad] reject steeper planes
    plane_ema: float = 0.5           # smoothing of (c, a, b); 1 = none
    # --- fit stability (step / rug edge / robot rocking) -------------------
    stability_gate: bool = True      # distrust short, low obstacle evidence while the fit moves
    fit_jump_z: float = 0.004        # [m] frame-to-frame change of the fitted floor height at x=0.3/0.7 m
    fit_jump_deg: float = 1.0        # ... or of the fitted roll [deg] that counts as a jump
    att_pitch_offset_deg: float = 0.0  # IMU mounting bias to subtract (calibrate on a flat floor!)
    att_roll_offset_deg: float = 0.0
    use_attitude: bool = True        # take pitch/roll from the IMU when the node supplies it
    unstable_hold: float = 0.6       # [s] stay distrustful this long after a jump or failed fit
    h_unstable: float = 0.025        # [m] while unstable only points at least this tall are used
    # --- classification ----------------------------------------------------
    h_obs: float = 0.010             # [m] height above plane => obstacle
    h_obs_low: float = 0.008          # [m] lower height allowed if range-shortened
    short_gate: float = 0.04         # [m] ray hit this much closer than floor
    use_short_gate: bool = True
    h_clear: float = 0.003           # [m] below this => floor (clearing) hit
    h_max: float = 0.5               # [m] ignore points higher than this
    # --- memory ------------------------------------------------------------
    cell: float = 0.02               # [m] grid resolution
    ttl: float = 4.0                 # [s] memory lifetime of a cell
    min_hits: int = 2                # hits (summed over cells within support_radius) to confirm ...
    support_radius: float = 0.10     # [m] neighbourhood for the hit sum (a cable seen by a
                                     #     different column each frame never re-hits one cell)
    h_instant: float = 0.03          # ... unless it is at least this tall
    max_hits: int = 8
    clear_dec: int = 1               # hits removed per frame with a floor hit
    prune_range: float = 1.6         # [m] drop cells farther than this
    out_range: float = 1.2           # [m] only report cells within this
    jump_dist: float = 0.5           # [m] odom jump => reset memory
    use_memory: bool = True
    # --- resource knobs; outputs must stay equal to the defaults
    lean: bool = False               # sort-based median / sum-based mean+std instead of np.median/mean/std
    fast_empty: bool = False         # skip memory bookkeeping while the memory is empty and nothing is marked
    float32: bool = False            # float32 point math
    # --- slope adaptation + floor roughness (added after the broad scenario tests; off = old behaviour)
    att_adapt: bool = True           # IMU pitch is NOT floor slope: learn the slope offset from the far floor
    far_tol: float = 0.005           # [m] median far-floor residual that signals a slope / bad IMU plane
    far_agree: float = 0.75          # fraction of the grazing rays that must agree (slope, not an obstacle)
    far_n: int = 6                   # frames of disagreement before the slope offset is re-learned
    far_hold: float = 0.3            # [s] low evidence is distrusted while the far floor disagrees
    rough_adapt: bool = True         # raise the thresholds when the floor itself is rough (carpet pile)
    rough_sigma0: float = 0.0025     # [m] steep-row residual sigma of a normal floor (no raise below this)
    rough_k: float = 8.0             # threshold raise per metre of excess sigma
    rough_alpha: float = 0.1         # EMA of the sigma estimate
    rough_max: float = 0.010         # [m] cap of the roughness raise (an obstacle in the steep rows inflates sigma too;
                                     #     dev replay: pile_thick 9.8 mm, a sock 6 cm away 17-18 mm = above h_obs of a sock)
    # --- sensor health (blocked window / dropout): flag instead of reporting phantom obstacles
    health: bool = False             # off by default: no measurable gain in the scenario ablation
    blocked_range: float = 0.10      # [m] returns closer than this count as 'close'
    blocked_frac: float = 0.30       # fraction of all rays that are close
    blocked_static_tol: float = 0.004  # [m] a close ray whose range moved less than this is 'static'
    blocked_hold: float = 1.0        # [s] condition must persist this long ...
    blocked_move: float = 0.15       # [m] ... while the robot moved at least this far (a wall that
                                     #     is really there changes range when the robot moves)
    dropout_frac: float = 0.15       # valid-return fraction below this = no_returns
    dropout_hold: float = 1.5        # [s]

    @classmethod
    def profile(cls, name: str, **overrides) -> "Params":
        """Params for a named profile (see PROFILES), plus optional keyword overrides."""
        if name not in PROFILES:
            raise KeyError(f'unknown profile {name!r}; known: {sorted(PROFILES)}')
        return cls.from_dict({**PROFILES[name], **overrides})

    @classmethod
    def from_dict(cls, d: Dict) -> "Params":
        names = {f.name for f in fields(cls)}
        kw = {}
        for k, v in d.items():
            if k in names:
                kw[k] = tuple(v) if isinstance(v, (list, tuple)) else v
        return cls(**kw)


@dataclass
class Result:
    floor: Dict
    obstacle_live: np.ndarray        # (M,4) x y z h   base frame, this frame
    floor_pts: np.ndarray            # (K,3) base frame
    cells: np.ndarray                # (L,5) x y z h hits   base frame, confirmed
    nearest: Optional[Dict]
    n_points: int = 0
    health: Optional[Dict] = None    # sensor health, see SensorHealth


def make_mount(xyz=(0.1745, 0.0, 0.033), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 T_base_sensor from translation + roll/pitch/yaw."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                  [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                  [-sp, cp * sr, cp * cr]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


class SensorHealth:
    """Detects a blocked/smudged window (many rays returning a constant, very close range while the
    robot drives) and a dead sensor (almost no returns).  Needs the same ray order every frame
    (organised cloud).  update() returns (status dict, mask of rays to ignore or None)."""

    def __init__(self, p: Params):
        self.p = p
        self.reset()

    def reset(self):
        self._prev_r = None
        self._block_t0 = None
        self._block_pose = None
        self._drop_t0 = None
        self.status = 'ok'

    def update(self, pts, pose, t):
        p = self.p
        r = np.linalg.norm(pts, axis=1)
        valid = np.isfinite(r)
        n = max(len(r), 1)
        info = {'status': 'ok', 'reason': '', 'close_frac': 0.0, 'valid_frac': float(valid.sum() / n)}
        drop = None
        with np.errstate(invalid='ignore'):
            close = valid & (r < p.blocked_range)
            static = np.zeros(len(r), bool)
            if self._prev_r is not None and len(self._prev_r) == len(r):
                static = close & (np.abs(r - self._prev_r) < p.blocked_static_tol)
        self._prev_r = r
        frac = float(static.sum() / n)
        info['close_frac'] = frac
        if frac >= p.blocked_frac:
            if self._block_t0 is None:
                self._block_t0, self._block_pose = t, pose
            moved = (math.hypot(pose[0] - self._block_pose[0], pose[1] - self._block_pose[1])
                     if pose is not None and self._block_pose is not None else 0.0)
            if t - self._block_t0 >= p.blocked_hold and moved >= p.blocked_move:
                info.update(status='degraded', reason='blocked_window')
                drop = static | close
        else:
            self._block_t0 = None
        if valid.sum() / n < p.dropout_frac:
            if self._drop_t0 is None:
                self._drop_t0 = t
            if t - self._drop_t0 >= p.dropout_hold:
                info.update(status='degraded', reason='no_returns')
        else:
            self._drop_t0 = None
        self.status = info['status']
        return info, drop


class NearFieldDetector:
    def __init__(self, params: Optional[Params] = None,
                 T_base_sensor: Optional[np.ndarray] = None, zone_model=None):
        self.p = params or Params()
        # opt-in floor model for zone-aggregated ToF clouds (zone_model.py): None / 'thin' = off
        # (thin-ray geometry, behaviour unchanged).  Deliberately NOT a Params field: Params fields enter the pinned profile hashes.
        self.zone = self._make_zone(zone_model)
        self.T = make_mount() if T_base_sensor is None else np.asarray(T_base_sensor, float)
        self.plane = np.array([self.p.floor_z_prior, 0.0, 0.0])  # c, a, b
        self.cells: Dict[Tuple[int, int], list] = {}  # key -> [x,y,hmax,hits,t_last]
        self._last_pose = None
        self._have_fit = False
        self._raw_prev = None
        self._unstable_until = -1e9
        self._t = 0.0
        self._att = None
        self._health = SensorHealth(self.p)
        self._off = np.zeros(2)       # learned floor slope minus IMU-level assumption (pitch, roll slopes)
        self._far_bad = 0
        self._roll_slope = 0.0
        self._sig_f = self.p.rough_sigma0

    @staticmethod
    def _make_zone(zm):
        if zm is None or (isinstance(zm, str) and zm.strip().lower() in ('', 'thin', 'off', 'none', '0')):
            return None
        from .zone_model import ZoneFloorModel, parse_spec
        if isinstance(zm, str):
            return ZoneFloorModel(**parse_spec(zm))
        return zm

    # ------------------------------------------------------------------ API
    def reset(self):
        self.cells.clear()
        self._last_pose = None
        self._have_fit = False
        self._raw_prev = None
        self._unstable_until = -1e9
        self.plane = np.array([self.p.floor_z_prior, 0.0, 0.0])
        self._health.reset()
        self._off = np.zeros(2)
        self._far_bad = 0
        self._roll_slope = 0.0        # was leaked across trials: results depended on trial order
        self._sig_f = self.p.rough_sigma0

    def process(self, pts_sensor: np.ndarray,
                pose_odom_base: Optional[Tuple[float, float, float]] = None,
                t: float = 0.0,
                attitude: Optional[Tuple[float, float]] = None) -> Result:
        """pts_sensor (N,3) in sensor frame (non-finite = no return, dropped).
        pose_odom_base: (x, y, yaw) of base_link in odom, or None (no memory).
        attitude: optional (pitch, roll) [rad] of base_link from an IMU, REP-103 signs
        (positive pitch = nose down).  Fixes the floor slope; only the height is fitted.
        """
        p = self.p
        health = None
        if p.health:
            raw = np.asarray(pts_sensor, float).reshape(-1, 3)
            health, drop = self._health.update(raw, pose_odom_base, t)
            if drop is not None:
                pts_sensor = raw.copy()
                pts_sensor[drop] = np.nan
        res = self._process(pts_sensor, pose_odom_base, t, attitude)
        res.health = health
        if health is not None and health['status'] == 'degraded':
            # a sensor that is blocked / dead is not evidence about the floor: publish the flag,
            # not obstacles, and forget what it told us
            self.cells.clear()
            res.cells, res.nearest = np.zeros((0, 5)), None
            res.obstacle_live = np.zeros((0, 4))
        return res

    def _process(self, pts_sensor, pose_odom_base, t, attitude):
        p = self.p
        self._t = t
        self._att = attitude if (attitude is not None and p.use_attitude) else None
        pts_s = np.asarray(pts_sensor, np.float32 if p.float32 else float).reshape(-1, 3)
        pts_s = pts_s[np.isfinite(pts_s).all(axis=1)]
        rng = np.linalg.norm(pts_s, axis=1)
        keep = (rng >= p.min_range) & (rng <= p.max_range)
        pts_s, rng = pts_s[keep], rng[keep]
        if len(pts_s) == 0:
            info = {'ok': False, 'n_fit': 0, 'rms': 0.0, 'reason': 'no points'}
            self._blend(None, info)
            return self._finish(np.zeros((0, 4)), np.zeros((0, 3)), pose_odom_base,
                                t, info)
        if self.zone is not None:           # zone-aggregated cloud: put each zone return on the ray whose floor hit is the aggregate (range kept)
            pc, _, zk = self.zone.correct(pts_s.astype(float), self.T, self.plane)
            pts_s = pc[zk].astype(pts_s.dtype)
            rng = np.linalg.norm(pts_s, axis=1)          # range from the detector's origin (equals the measured range for the merged layout; lens offset for 'two')
        R, o = self.T[:3, :3], self.T[:3, 3]
        if p.float32:
            R, o = R.astype(np.float32), o.astype(np.float32)
        pb = pts_s @ R.T + o
        horiz = np.hypot(pts_s[:, 0], pts_s[:, 1])
        el = np.degrees(np.arctan2(pts_s[:, 2], horiz))

        fit_info = self._fit_floor(pb, el, rng)
        c, a, b = self.plane
        h = pb[:, 2] - (c + a * pb[:, 0] + b * pb[:, 1])

        unstable = p.stability_gate and t < self._unstable_until
        fit_info['unstable'] = bool(unstable)
        ex = self.thr_raise()
        fit_info['thr_raise_mm'] = round(1000 * ex, 2)
        h_obs = p.h_unstable if unstable else p.h_obs + ex
        obs = (h >= h_obs) & (h <= p.h_max)
        if p.use_short_gate:
            u = (pb - o) / rng[:, None]
            den = u[:, 2] - a * u[:, 0] - b * u[:, 1]
            num = c + a * o[0] + b * o[1] - o[2]
            with np.errstate(divide='ignore', invalid='ignore'):
                tstar = np.where(den < -1e-3, num / den, np.inf)
            short = tstar - rng
            if not unstable:
                obs |= ((h >= p.h_obs_low + ex) & (h <= p.h_max) & (short >= p.short_gate)
                        & np.isfinite(short))
        flo = (h < p.h_clear) & (h > -0.03)
        obs_live = np.column_stack([pb[obs], h[obs]])
        return self._finish(obs_live, pb[flo], pose_odom_base, t, fit_info)

    # ------------------------------------------------------- read-only views (node summary / tests)
    def rough_sigma(self) -> float:
        """[m] current EMA of the steep-row residual sigma (the published floor roughness)."""
        return float(self._sig_f)

    def thr_raise(self) -> float:
        """[m] current roughness-adaptive threshold raise (0 when rough_adapt is off), capped at rough_max."""
        p = self.p
        return min(max(0.0, self._sig_f - p.rough_sigma0) * p.rough_k, p.rough_max) if p.rough_adapt else 0.0

    def slope_off_deg(self) -> Tuple[float, float]:
        """(pitch, roll) [deg] learned floor slope minus the IMU-level assumption (0, 0 without slope adaptation)."""
        return (float(math.degrees(math.atan(self._off[0]))), float(math.degrees(math.atan(self._off[1]))))

    # ------------------------------------------------------------- internals
    def _fit_floor(self, pb, el, rng) -> Dict:
        p = self.p
        c0 = p.floor_z_prior
        sel = (el < p.fit_el_max_deg) & (rng < p.fit_max_range)
        info = {'ok': False, 'n_fit': int(sel.sum()), 'rms': 0.0, 'reason': ''}
        if sel.sum() < p.min_fit_pts:
            info['reason'] = 'too few steep-ray points'
            self._blend(None, info)
            return info
        P = pb[sel]
        if self._att is not None:           # IMU attitude: slopes known, fit the height only
            a_i = math.tan(self._att[0] - math.radians(p.att_pitch_offset_deg))
            b_i = -math.tan(self._att[1] - math.radians(p.att_roll_offset_deg))
            a_, b_ = a_i + self._off[0], b_i + self._off[1]
            r0 = P[:, 2] - a_ * P[:, 0] - b_ * P[:, 1]
            if p.lean:
                srt = np.sort(r0)
                m_ = len(srt)
                c_ = float(srt[m_ // 2]) if m_ % 2 else float(0.5 * (srt[m_ // 2 - 1] + srt[m_ // 2]))
            else:
                c_ = float(np.median(r0))
            for g in p.imu_fit_gates:
                inl = np.abs(r0 - c_) < g
                if inl.sum() < p.min_fit_pts:
                    info['reason'] = 'too few inliers'
                    self._blend(None, info)
                    return info
                c_ = float(r0[inl].sum() / inl.sum()) if p.lean else float(np.mean(r0[inl]))
            th = np.array([c_, a_, b_])
            info.update(ok=abs(c_ - c0) <= p.max_fit_offset and max(abs(a_), abs(b_)) <= p.max_fit_slope,
                        n_fit=int(inl.sum()), rms=(float(math.sqrt(max(0.0, (r0[inl] ** 2).sum() / inl.sum() - c_ * c_))) if p.lean else float(np.std(r0[inl]))), source='imu')
            if not info['ok']:
                info['reason'] = 'fit out of bounds'
                self._blend(None, info)
                return info
            if p.rough_adapt:
                self._rough_update(r0[inl])
            if p.att_adapt:
                farm = (el > -8.0) & (el < -1.0) & (rng < p.refine_max_range)      # was a literal 1.0 = the default refine_max_range (identical by default)
                if farm.sum() >= 6:
                    Pf = pb[farm]
                    rf = Pf[:, 2] - (c_ + a_ * Pf[:, 0] + b_ * Pf[:, 1])
                    med = float(np.median(rf))
                    # a slope shifts (almost) every grazing ray the same way; an obstacle (a wide bar, a rug)
                    # only a subset of the columns -> require broad agreement before calling it a slope
                    agree = float(np.mean((np.abs(rf) > 0.5 * p.far_tol) & (np.sign(rf) == np.sign(med))))
                    roll_bad = False
                    if len(Pf) >= 8 and np.ptp(Pf[:, 1]) > 0.3:     # roll: residual linear in y, antisymmetric
                        sb, ib = np.polyfit(Pf[:, 1], rf, 1)
                        res_after = rf - (sb * Pf[:, 1] + ib)
                        roll_bad = (abs(sb) * 0.4 > p.far_tol and float(np.std(res_after)) < 0.6 * p.far_tol
                                    and agree < p.far_agree)
                    if (abs(med) > p.far_tol and agree >= p.far_agree) or roll_bad:
                        self._far_bad += 1
                        self._unstable_until = max(self._unstable_until, self._t + p.far_hold)
                        if roll_bad:
                            self._roll_slope = sb
                        else:
                            self._roll_slope = 0.0
                    else:
                        self._far_bad = max(0, self._far_bad - 1)
                    if self._far_bad >= p.far_n:
                        thc = self._cloud_theta(pb, el, rng)
                        if thc is not None:
                            self._off = np.array([thc[1] - a_i, thc[2] - b_i])
                        if self._roll_slope:
                            self._off[1] += self._roll_slope        # the grazing row measures roll better than the steep rows
                        self._far_bad = 0
            self._raw_prev = None
            self.plane = th
            self._have_fit = True
            self._blend(th, info, direct=True)
            return info
        M = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]])
        z = P[:, 2]
        th0 = np.array([c0, 0.0, 0.0])
        lam = np.diag([(p.sigma_range / p.prior_sigma_c) ** 2,
                       (p.sigma_range / p.prior_sigma_slope) ** 2,
                       (p.sigma_range / p.prior_sigma_slope) ** 2])
        th = th0.copy()
        inl = np.ones(len(P), bool)
        for g in p.fit_gates:
            inl = np.abs(z - M @ th) < g
            if inl.sum() < p.min_fit_pts:
                info['reason'] = 'too few inliers'
                self._blend(None, info)
                return info
            Mi = M[inl]
            th = np.linalg.solve(Mi.T @ Mi + lam, Mi.T @ z[inl] + lam @ th0)
        th1 = th.copy()          # steep-row-only fit: immune to obstacles in the grazing row
        rough_res = z[inl] - M[inl] @ th1   # steep-row residuals after the 3-gate fit (same estimator as the IMU path)
        if p.refine_gate > 0:   # stage 2: lever arm from the grazing row(s), outlier-gated
            sel2 = (el < -1.0) & (rng < p.refine_max_range)
            P2 = pb[sel2]
            M2 = np.column_stack([np.ones(len(P2)), P2[:, 0], P2[:, 1]])
            z2 = P2[:, 2]
            for _ in range(2):
                in2 = np.abs(z2 - M2 @ th) < p.refine_gate
                if in2.sum() < p.min_fit_pts:
                    break
                Mi = M2[in2]
                th = np.linalg.solve(Mi.T @ Mi + lam, Mi.T @ z2[in2] + lam @ th0)
            M, z, inl = M2, z2, np.abs(z2 - M2 @ th) < p.refine_gate
        res = z[inl] - M[inl] @ th
        info['rms'] = float(np.sqrt(np.mean(res ** 2)))
        info['n_fit'] = int(inl.sum())
        if p.rough_adapt:
            self._rough_update(rough_res)
        if abs(th[0] - c0) > p.max_fit_offset or max(abs(th[1]), abs(th[2])) > p.max_fit_slope:
            info['reason'] = 'fit out of bounds'
            self._blend(None, info)
            return info
        info['ok'] = True
        if self._raw_prev is not None:
            d = th - self._raw_prev
            dz = max(abs(d[0] + d[1] * 0.3), abs(d[0] + d[1] * 0.7))
            if dz > p.fit_jump_z or abs(math.degrees(math.atan(d[2]))) > p.fit_jump_deg:
                self._unstable_until = self._t + p.unstable_hold
        self._raw_prev = th.copy()
        self._blend(th, info)
        return info

    def _rough_update(self, ri):
        """EMA of the floor roughness sigma from the steep-row inlier residuals (MAD; one estimator for the IMU and
        the cloud-only fit path, so the roughness-adaptive raise works without an IMU too)."""
        sg = 1.4826 * float(np.median(np.abs(ri - np.median(ri))))
        self._sig_f += self.p.rough_alpha * (sg - self._sig_f)

    def _cloud_theta(self, pb, el, rng):
        """Cloud-only plane (c, a, b) from the steep rows + gated grazing refinement, or None."""
        p = self.p
        sel = (el < p.fit_el_max_deg) & (rng < p.fit_max_range)
        if sel.sum() < p.min_fit_pts:
            return None
        P = pb[sel]
        M = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]])
        z = P[:, 2]
        th0 = np.array([p.floor_z_prior, 0.0, 0.0])
        lam = np.diag([(p.sigma_range / p.prior_sigma_c) ** 2, (p.sigma_range / p.prior_sigma_slope) ** 2,
                       (p.sigma_range / p.prior_sigma_slope) ** 2])
        th = th0.copy()
        for g in p.fit_gates:
            inl = np.abs(z - M @ th) < g
            if inl.sum() < p.min_fit_pts:
                return None
            Mi = M[inl]
            th = np.linalg.solve(Mi.T @ Mi + lam, Mi.T @ z[inl] + lam @ th0)
        sel2 = (el < -1.0) & (rng < p.refine_max_range)
        P2 = pb[sel2]
        M2 = np.column_stack([np.ones(len(P2)), P2[:, 0], P2[:, 1]])
        z2 = P2[:, 2]
        for _ in range(2):
            in2 = np.abs(z2 - M2 @ th) < p.refine_gate
            if in2.sum() < p.min_fit_pts:
                break
            Mi = M2[in2]
            th = np.linalg.solve(Mi.T @ Mi + lam, Mi.T @ z2[in2] + lam @ th0)
        if abs(th[0] - p.floor_z_prior) > p.max_fit_offset or max(abs(th[1]), abs(th[2])) > p.max_fit_slope:
            return None                  # same bounds as an accepted fit: never learn a slope from an implausible plane
        return th

    def _blend(self, th, info, direct=False):
        p = self.p
        if direct:
            pass
        elif th is None:
            self._raw_prev = None
            self._unstable_until = self._t + p.unstable_hold  # relax toward the nominal flat floor
            self.plane = 0.8 * self.plane + 0.2 * np.array([p.floor_z_prior, 0.0, 0.0])
        elif not self._have_fit:   # first good fit: adopt directly
            self.plane = th.copy()
            self._have_fit = True
        else:
            self.plane = p.plane_ema * th + (1 - p.plane_ema) * self.plane
        c, a, b = self.plane
        info['height'] = float(-c)                                # floor depth below base_link
        info['pitch_deg'] = float(math.degrees(math.atan(-a)))    # + = nose up w.r.t. floor
        info['roll_deg'] = float(math.degrees(math.atan(b)))

    def _finish(self, obs_live, floor_pts, pose, t, fit_info) -> Result:
        p = self.p
        if p.use_memory and pose is not None:
            self._update_memory(obs_live, floor_pts[:, :2], pose, t)
            cells = self._export(pose)
        elif len(obs_live):   # live-only mode
            cells = np.column_stack([obs_live, np.ones(len(obs_live))])
        else:
            cells = np.zeros((0, 5))
        return Result(fit_info, obs_live, floor_pts, cells, self._nearest(cells),
                      n_points=len(obs_live) + len(floor_pts))

    def _update_memory(self, obs_live, floor_xy, pose, t):
        p = self.p
        px, py, yaw = pose
        if self._last_pose is not None and math.hypot(
                px - self._last_pose[0], py - self._last_pose[1]) > p.jump_dist:
            self.cells.clear()
        self._last_pose = pose
        if p.fast_empty and not self.cells and not len(obs_live):
            return                              # nothing to expire, clear or mark
        cy, sy = math.cos(yaw), math.sin(yaw)

        def to_odom(xy):
            return np.column_stack([px + cy * xy[:, 0] - sy * xy[:, 1],
                                    py + sy * xy[:, 0] + cy * xy[:, 1]])
        for k in [k for k, v in self.cells.items()
                  if t - v[4] > p.ttl or math.hypot(v[0] - px, v[1] - py) > p.prune_range]:
            del self.cells[k]
        res = p.cell
        if len(floor_xy):                      # clearing: one decrement per cell/frame
            fo = to_odom(floor_xy)
            for k in set(map(tuple, np.floor(fo / res).astype(int).tolist())):
                v = self.cells.get(k)
                if v is not None:
                    v[3] -= p.clear_dec
                    if v[3] <= 0:
                        del self.cells[k]
        if len(obs_live):                      # marking: one increment per cell/frame
            oo = to_odom(obs_live[:, :2])
            ij = np.floor(oo / res).astype(int)
            frame: Dict[Tuple[int, int], list] = {}
            for (i, j), pt, hh in zip(ij.tolist(), oo, obs_live[:, 3]):
                f = frame.get((i, j))
                if f is None:
                    frame[(i, j)] = [pt[0], pt[1], hh, 1]
                else:
                    f[0] += pt[0]; f[1] += pt[1]; f[2] = max(f[2], hh); f[3] += 1
            for k, (sx, sy_, hh, cnt) in frame.items():
                x, y = sx / cnt, sy_ / cnt
                v = self.cells.get(k)
                if v is None:
                    self.cells[k] = [x, y, hh, 1, t]
                else:
                    v[0], v[1] = x, y
                    v[2] = max(v[2], hh)
                    v[3] = min(p.max_hits, v[3] + 1)
                    v[4] = t

    def _export(self, pose) -> np.ndarray:
        p = self.p
        px, py, yaw = pose
        cy, sy = math.cos(yaw), math.sin(yaw)
        c, a, b = self.plane
        if not self.cells:
            return np.zeros((0, 5))
        V = np.array(list(self.cells.values()), float)      # x y hmax hits t
        D2 = (V[:, None, 0] - V[None, :, 0]) ** 2 + (V[:, None, 1] - V[None, :, 1]) ** 2
        support = (D2 <= p.support_radius ** 2).astype(float) @ V[:, 3]
        ok = (support >= p.min_hits) | (V[:, 2] >= p.h_instant)
        dx, dy = V[:, 0] - px, V[:, 1] - py
        bx, by = cy * dx + sy * dy, -sy * dx + cy * dy
        ok &= np.hypot(bx, by) <= p.out_range
        bx, by, hm, hits = bx[ok], by[ok], V[ok, 2], V[ok, 3]
        return np.column_stack([bx, by, c + a * bx + b * by + hm, hm, hits])

    def _nearest(self, cells) -> Optional[Dict]:
        if len(cells) == 0:
            return None
        C = cells[cells[:, 0] >= 0.0]               # forward half-plane only
        if len(C) == 0:
            return None
        d = np.hypot(C[:, 0], C[:, 1])
        i = int(np.argmin(d))
        x, y = C[i, 0], C[i, 1]
        return {'distance_m': float(d[i]),
                'clearance_m': float(d[i] - self.p.base_radius),
                'bearing_deg': float(math.degrees(math.atan2(y, x))),
                'x': float(x), 'y': float(y),
                'est_height_m': float(C[i, 3]), 'hits': int(C[i, 4])}
