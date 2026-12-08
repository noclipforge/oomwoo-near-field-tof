# Copyright 2026 OOMWOO contributors; Apache-2.0.
"""Cord search: opt-in, standalone near-field thin-cord detector (EXPLORATORY; not wired into core.py or any profile).

Pure numpy, no ROS.  Method:

  1. Per-zone baseline.  Every ToF zone (row, col) has a static offset of a few mm.  The baseline of a zone is the median, over the
     recent window, of its position-binned mean height residual (bins of robot travel, so dwell frames collapse into one bin); a
     cord passes through a zone only briefly, so the median is the floor offset.  A startup calibration phase fixes a long-term
     baseline from the first frames; a slow-drift guard compares the window baselines to it and holds detection while the zone
     offsets move too much or too fast.
  2. Search.  The baseline-removed residuals are placed on the floor in world coordinates with the given pose and searched for a
     2.5 cm wide strip (5 deg x 5 mm line grid) that is higher than the neighbours 3-8 cm to each side, or for a connected chain of
     2-3 such segments (curved, looped or crossing cords).  Score = Z of the best line / best chain (sum z / sqrt(m)).
  3. Threshold.  The score is the maximum over ~1e3-1e4 candidate lines, so a fixed 'Z' means nothing: the threshold must be
     calibrated as a quantile of the approach-maximum score on cord-free data of the same sensor/floor/zone model
     (calibrate_threshold).  That calibration includes the look-elsewhere effect and fixes the false-alarm rate per approach.

Input contract (one call per ToF frame):
    update(t, pose_xyyaw, zone_xy, zone_h, valid=None)
      t          timestamp [s]
      pose       (x, y, yaw) of the robot base in the world/odom frame (odometry/IMU pose as given)
      zone_xy    (R, C, 2) floor position of each zone's REPORTED return in the base frame [m] (range placed on the central ray)
      zone_h     (R, C) height of that return above the fitted floor plane [m] (NaN or valid=False -> no return)
Output: list[CordHit] (empty unless state is 'ready' and the score reaches the threshold).  Always available: .last_score,
.state, .drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ['CordSearchConfig', 'CordHit', 'CordSearch', 'ThresholdFit', 'calibrate_threshold', 'fa_per_metre', 'zone_points_from_ranges']


@dataclass
class CordSearchConfig:
    # window / geometry
    window_frames: int = 100          # history searched (frames); 100 frames = 6.6 s at 15 Hz
    pose_bin_m: float = 0.015         # robot-travel bin used for the baseline (dwell frames collapse into one bin)
    search_every: int = 3             # run the search every n-th frame
    min_points: int = 120             # points needed in the window to search
    min_bins: int = 8                 # distinct travel bins a zone needs for its own window baseline
    max_abs_h: float = 0.05           # residuals beyond this are not floor evidence (tall obstacle: other detector's job)
    row_median: bool = True           # remove each row's per-frame median (common-mode pitch/plane error)
    # line search
    angle_step_deg: float = 5.0
    cell_m: float = 0.005             # offset grid of the line search
    strip_half_cells: int = 2         # strip = 2*2+1 cells = 2.5 cm
    nb_near_cells: int = 7            # neighbours start 7 cells (3.5 cm) from the strip centre ...
    nb_far_cells: int = 16            # ... and end 16 cells (8 cm) away, on each side
    min_strip_pts: int = 4
    min_nb_pts: int = 5
    n_candidates: int = 60            # strongest line candidates kept for chaining
    line_min_span_m: float = 0.12     # a stand-alone line must span this and cross >= 3 columns
    line_min_cols: int = 3
    seg_min_span_m: float = 0.06      # a chain segment must span this and cross >= 2 columns
    seg_min_cols: int = 2
    chain_max_segments: int = 3       # 1 = straight line only
    chain_gap_m: float = 0.10         # segments of a chain must have endpoints this close
    chain_overlap: float = 0.3        # max share of a segment's points already used by the chain
    chain_seeds: int = 12
    # calibration / drift guard
    calib_frames: int = 30
    lt_alpha: float = 0.005           # long-term baseline follows the window baseline this fast per search
    drift_limit_m: float = 0.004      # median |window baseline - long-term baseline| over zones above this -> hold
    drift_rate_limit_mps: float = 0.0005   # median |change of window baseline| per second over zones above this -> hold
    drift_lag_searches: int = 10
    drift_release_searches: int = 5
    # level-aware classification of a candidate (cord / step / bar / unknown); evidence = the perpendicular height profile
    classify: bool = True
    cls_half_m: float = 0.15          # profile half-width around the candidate line
    cls_cell_m: float = 0.005
    cls_excl_pad_m: float = 0.04      # along-line padding of the candidate band excluded from the per-zone baseline
    cls_min_points: int = 25
    cls_min_side_pts: int = 8         # points needed on EACH outer side (|q| > cls_side_m) else the far side is 'unseen' -> unknown
    cls_side_m: float = 0.06
    cls_ridge_w_m: tuple = (0.01, 0.02, 0.03, 0.04)   # observed full widths of a narrow ridge (cord blurred by the zone footprint)
    cls_bar_w_m: tuple = (0.06, 0.08, 0.10, 0.12)     # observed widths of a wide bar / threshold
    cls_margin_bic: float = 6.0       # a priori margin between the best and the second-best structured model; else 'unknown'
    cls_extra_sigma_m: float = 0.0003  # per-cell baseline uncertainty added to the point noise
    # opt-in per-zone offset calibration (round 4); default off = the round-1..3 behaviour
    offset_cal: bool = False          # per-zone offset by slow EMA of confidently clear observations; the search then uses the calibrated residual
    cal_tau_s: float = 3.0            # EMA time constant [s]
    cal_min_speed_mps: float = 0.05   # no update while (almost) stationary: a dwelling robot must not absorb a cord into the offsets
    cal_freeze_score: float = 6.0     # updates are frozen while the best candidate scores at least this (a candidate/alarm is active) ...
    cal_freeze_s: float = 1.0         # ... and for this long afterwards
    cal_clip_sigma: float = 3.0       # innovations are clipped to +-this many robust sigma (a cord is an outlier, not a new offset)
    row_fit: str = 'median'           # 'median' = per-frame row median removed (pitch-like); 'linear' = also a per-row linear trend over the columns (roll-like)
    # decision
    threshold: float | None = None    # score threshold from calibrate_threshold(); None = never report hits
    min_clearance_m: float = 0.0      # ignore hits whose nearest point is closer than this to the robot reference point


@dataclass
class CordHit:
    t: float
    x: float                  # world position of the hit point nearest to the robot [m]
    y: float
    bearing_rad: float        # direction of that point in the robot frame (+ = left / counter-clockwise from the heading)
    range_m: float            # distance robot reference point -> that point
    height_m: float           # mean of the elevated strip points minus the neighbour median; UNCALIBRATED (zone model decides the bias)
    score: float
    n_segments: int
    n_points: int
    segments: list = field(default_factory=list)   # [((x0, y0), (x1, y1)), ...] world coordinates
    kind: str = 'unclassified'    # 'cord' | 'step' | 'bar' | 'unknown' (level-aware profile test; 'unknown' = alternatives indistinguishable)
    kind_detail: dict = field(default_factory=dict)  # BIC per model, levels each side, point counts
    _prim: tuple = field(default=None, repr=False)   # (phi, p_centre, a_lo, a_hi) of the strongest segment


@dataclass
class ThresholdFit:
    threshold: float
    fa_rate: float
    n_null: int
    method: str               # 'empirical' (>= min_exceed expected exceedances) or 'extrapolated' (exponential tail fit)
    reliable: bool
    note: str = ''


def calibrate_threshold(null_scores, fa_rate: float, min_exceed: int = 10) -> ThresholdFit:
    """Threshold such that a cord-free approach reaches it with probability fa_rate.  null_scores = the approach MAXIMUM of
    CordSearch.last_score on independent cord-free approaches (NaN dropped).  With fewer than min_exceed expected exceedances the
    empirical quantile is meaningless: an exponential tail is fitted to the top ~10% (>=30 values) and the result is flagged
    'extrapolated' / reliable=False -- it is a model, not a measurement."""
    x = np.sort(np.asarray([v for v in null_scores if np.isfinite(v)], float))
    n = len(x)
    if n < 20:
        raise ValueError('need at least 20 cord-free approaches')
    if not 0.0 < fa_rate < 1.0:
        raise ValueError('fa_rate must be in (0, 1)')
    if n * fa_rate >= min_exceed:
        return ThresholdFit(float(np.quantile(x, 1.0 - fa_rate)), fa_rate, n, 'empirical', True)
    k = max(30, int(0.1 * n)); k = min(k, n - 1)
    u = x[-k - 1]; y = x[-k:] - u; beta = float(np.mean(y)) + 1e-12; q0 = k / n
    thr = float(u + beta * math.log(q0 / fa_rate))
    return ThresholdFit(thr, fa_rate, n, 'extrapolated', False,
                        f'{n * fa_rate:.1f} expected exceedances: exponential tail fit on the top {k}, not a measured quantile')


def fa_per_metre(fa_per_approach: float, approach_m: float) -> float:
    """False alarms per metre of travel for an approach-level rate (an 'approach' = one pass over approach_m metres of floor)."""
    return float(fa_per_approach) / float(approach_m)


def zone_points_from_ranges(ranges, ray_dirs, sensor_xyz, plane, sensor_R=None):
    """Helper for an adapter.  ranges (R,C) along ray_dirs (R,C,3) unit vectors in the sensor frame; sensor pose in the base frame
    = rotation sensor_R (3,3, default identity) and position sensor_xyz (3,); floor plane z = c + a*x + b*y in the base frame
    (plane = (c, a, b)).  Returns zone_xy (R,C,2) base-frame position of each return and zone_h (R,C) height above the plane."""
    R_ = np.eye(3) if sensor_R is None else np.asarray(sensor_R, float)
    d = np.asarray(ray_dirs, float) @ R_.T
    p = np.asarray(sensor_xyz, float) + np.asarray(ranges, float)[..., None] * d
    c, a, b = plane
    return p[..., :2], p[..., 2] - (c + a * p[..., 0] + b * p[..., 1])


_BIG = 1 << 40


def _bin_median(zi, pb, h, nz, need):
    """per-zone median over travel bins of the bin means; NaN where a zone has fewer than `need` bins."""
    base = np.full(nz, np.nan)
    if len(h) == 0:
        return base
    code = zi.astype(np.int64) * _BIG + (pb % _BIG)
    u, inv = np.unique(code, return_inverse=True)
    mu = np.bincount(inv, h) / np.bincount(inv)
    uz = u // _BIG
    o = np.argsort(uz, kind='stable'); uzs = uz[o]; mus = mu[o]
    cuts = np.r_[0, np.nonzero(np.diff(uzs))[0] + 1, len(uzs)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= need:
            base[int(uzs[a])] = float(np.median(mus[a:b]))
    return base


def classify_profile(q, r, cfg):
    """Competing-model test on a perpendicular height profile.  q = signed offset from the candidate line [m], r = height residual
    [m] relative to a per-zone baseline that EXCLUDED the candidate's neighbourhood (so a sustained level change is preserved).
    Models are two-level partitions: floor (one level), step (half-line, any sign, 3 params), narrow ridge / wide bar (interior
    interval of an observed width from cfg.cls_ridge_w_m / cls_bar_w_m, higher than the level on BOTH sides, 4 params).
    Returns dict(kind, bic, ...).  Unseen evidence is no evidence: if either outer side has too few points the models are not
    identifiable and the answer is 'unknown'; so it is when the best structured model does not beat the second by cfg.cls_margin_bic.
    Nothing here uses a truth label; the margin is a fixed a-priori value."""
    out = dict(kind='unknown', why='', bic={}, n=int(len(q)))
    half, cell = cfg.cls_half_m, cfg.cls_cell_m
    K = int(round(2 * half / cell))
    if len(q) < cfg.cls_min_points:
        out['why'] = 'few points'
        return out
    nl = int(np.sum(q < -cfg.cls_side_m)); nr = int(np.sum(q > cfg.cls_side_m))
    out['n_left'], out['n_right'] = nl, nr
    if nl < cfg.cls_min_side_pts or nr < cfg.cls_min_side_pts:
        out['why'] = 'one side unseen'
        return out
    k = np.clip(np.floor((q + half) / cell).astype(int), 0, K - 1)
    n = np.bincount(k, minlength=K).astype(float); m = np.bincount(k, r, minlength=K)
    far = np.abs(q) >= cfg.cls_side_m
    sig = max(1.4826 * float(np.median(np.abs(r[far] - np.median(r[far])))) if far.sum() >= 15 else float(np.std(r)), 2e-4)
    nz = n > 0
    mean = np.where(nz, m / np.maximum(n, 1), 0.0)
    w = np.where(nz, 1.0 / (sig ** 2 / np.maximum(n, 1) + cfg.cls_extra_sigma_m ** 2), 0.0)
    S0 = np.r_[0, np.cumsum(w)]; S1 = np.r_[0, np.cumsum(w * mean)]; S2 = np.r_[0, np.cumsum(w * mean ** 2)]
    Nc = int(nz.sum()); lnN = math.log(max(Nc, 2))

    def part(i0, i1):                      # weighted level and chi2 of the cells [i0, i1)
        a, b, c = S0[i1] - S0[i0], S1[i1] - S1[i0], S2[i1] - S2[i0]
        with np.errstate(divide='ignore', invalid='ignore'):
            lev = np.where(a > 0, b / a, 0.0); chi = np.where(a > 0, c - b * b / a, 0.0)
        return a, lev, chi

    a0, l0, c0 = part(0, K)
    bic = {'floor': float(c0 + 1 * lnN)}
    e = np.arange(2, K - 1)
    aL, lL, cL = part(0, e); aR, lR, cR = part(e, K)
    st = np.where((aL > 0) & (aR > 0), cL + cR, np.inf); j = int(np.argmin(st))
    bic['step'] = float(st[j] + 3 * lnN) if np.isfinite(st[j]) else float('inf')
    out['step_levels'] = (float(lL[j]), float(lR[j])); out['step_edge_q'] = float(e[j] * cell - half)

    def best_bump(widths):
        best = (np.inf, None)
        for wd in widths:
            hw = max(1, int(round(wd / cell)) // 2)
            c = np.arange(hw + 2, K - hw - 2)
            i0, i1 = c - hw, c + hw + 1
            ai, li, ci = part(i0, i1)
            ao = S0[-1] - ai; ao_l = S0[i0]; ao_r = S0[-1] - S0[i1]
            with np.errstate(divide='ignore', invalid='ignore'):
                lo = np.where(ao > 0, ((S1[-1] - S1[i1]) + S1[i0]) / np.maximum(ao, 1e-30), 0.0)
            co = (S2[-1] - S2[i1] + S2[i0]) - lo * lo * ao
            tot = np.where((ai > 0) & (ao_l > 0) & (ao_r > 0) & (li > lo), ci + co, np.inf); jj = int(np.argmin(tot))
            if tot[jj] < best[0]:
                best = (float(tot[jj]), dict(w=float(wd), c=float(c[jj] * cell - half), A=float(li[jj] - lo[jj])))
        return best

    br, rinfo = best_bump(cfg.cls_ridge_w_m); bb, binfo = best_bump(cfg.cls_bar_w_m)
    bic['ridge'] = br + 4 * lnN; bic['bar'] = bb + 4 * lnN
    out['bic'] = bic; out['ridge'] = rinfo; out['bar'] = binfo; out['sigma'] = sig
    sk = sorted((bic[nm], nm) for nm in ('step', 'ridge', 'bar'))
    best, second = sk[0], sk[1]
    if not np.isfinite(best[0]):
        out['why'] = 'no structured fit'
        return out
    if bic['floor'] <= best[0]:
        out['why'] = 'floor explains it'
        return out
    if second[0] - best[0] < cfg.cls_margin_bic:
        out['why'] = best[1] + ' vs ' + second[1] + ' indistinguishable'
        return out
    out['kind'] = {'ridge': 'cord', 'step': 'step', 'bar': 'bar'}[best[1]]
    return out


class CordSearch:
    def __init__(self, cfg: CordSearchConfig | None = None):
        self.cfg = cfg or CordSearchConfig()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self._hist = []                # per frame: (x, y, h, zone_idx, col, pose_bin, frame)
        self._frame = 0
        self._shape = None
        self.state = 'calibrating'     # 'calibrating' | 'ready' | 'drift_hold'
        self.base_lt = None            # long-term per-zone baseline (n_zones,)
        self.last_score = float('nan')
        self.last_hit = None           # best candidate (CordHit or None) of the last search, even below threshold
        self.drift = 0.0               # median |window baseline - long-term baseline|
        self.drift_rate = 0.0          # median |change of window baseline| per second
        self._wb_hist = []             # (t, window baseline) of recent searches
        self._release = 0
        self._last_t = None
        self.n_searches = 0
        self._cal_off = None           # per-zone calibrated offset (offset_cal)
        self._cal_buf = []
        self._cal_prev = None          # (t, x, y) for the speed gate
        self._freeze_until = -1.0

    @property
    def threshold(self):
        return self.cfg.threshold

    @threshold.setter
    def threshold(self, v):
        self.cfg.threshold = v

    # ------------------------------------------------------------------ per frame
    def update(self, t, pose, zone_xy, zone_h, valid=None):
        cfg = self.cfg
        zone_xy = np.asarray(zone_xy, float); zone_h = np.asarray(zone_h, float)
        R, C = zone_h.shape
        if self._shape is None:
            self._shape = (R, C)
        elif self._shape != (R, C):
            raise ValueError('zone grid changed shape')
        ok = np.isfinite(zone_h) & np.isfinite(zone_xy).all(-1)
        if valid is not None:
            ok &= np.asarray(valid, bool)
        h = zone_h.copy()
        if cfg.row_median:
            for r in range(R):
                g = ok[r]
                if g.sum() >= 6:
                    h[r] = h[r] - np.median(h[r][g])
                    if cfg.row_fit == 'linear' and g.sum() >= 8:
                        cidx = np.nonzero(g)[0].astype(float) - (C - 1) / 2.0; v = h[r][g]
                        A = np.c_[np.ones(len(v)), cidx]; coef = np.linalg.lstsq(A, v, rcond=None)[0]
                        res = v - A @ coef; keep = np.abs(res) < 3.0 * (1.4826 * np.median(np.abs(res)) + 1e-5)      # second pass without outliers (a cord)
                        if keep.sum() >= 6:
                            coef = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
                        h[r][g] = v - A @ coef
        ok &= np.abs(h) < cfg.max_abs_h
        hraw = zone_h
        hc = h
        if cfg.offset_cal:
            hz = np.where(ok, h, np.nan).ravel()
            if self._cal_off is not None:
                hc = (hz - self._cal_off).reshape(R, C)
                self._cal_update(float(t), pose, hz, self._cal_off)
            else:
                self._cal_buf.append(hz)
        x0, y0, yaw = (float(v) for v in pose)
        cy, sy = math.cos(yaw), math.sin(yaw)
        bx = zone_xy[..., 0][ok]; by = zone_xy[..., 1][ok]
        wx = x0 + cy * bx - sy * by; wy = y0 + sy * bx + cy * by
        zi = np.nonzero(ok.ravel())[0]
        pb = int(math.floor(x0 / cfg.pose_bin_m)) * 100003 + int(math.floor(y0 / cfg.pose_bin_m))
        self._hist.append((wx, wy, h[ok], zi, (zi % C), np.full(len(zi), pb, np.int64), np.full(len(zi), self._frame, np.int64),
                           hraw[ok], hc[ok]))
        if len(self._hist) > cfg.window_frames:
            self._hist.pop(0)
        self._frame += 1; self._last_t = float(t)
        out = []
        if self.state == 'calibrating':
            if self._frame >= cfg.calib_frames:
                wb = self._window_baseline(R * C, need_bins=1)[0]
                if np.isfinite(wb).sum() >= max(8, R * C // 4):
                    self.base_lt = wb; self.state = 'ready'
                    if cfg.offset_cal:               # startup calibration: per-zone median over the startup frames (may be contaminated!)
                        B = np.array(self._cal_buf); cnt = np.isfinite(B).sum(0)
                        with np.errstate(all='ignore'):
                            off = np.where(cnt >= max(3, len(B) // 2), np.nanmedian(B, axis=0), 0.0)
                        self._cal_off = np.nan_to_num(off)
                        for k, e in enumerate(self._hist):          # re-reference the startup points to the calibrated offsets
                            self._hist[k] = e[:8] + (e[2] - self._cal_off[e[3]],)
            return out
        if self._frame % cfg.search_every:
            return out
        return self._search(t, (x0, y0, yaw), R * C)

    # ------------------------------------------------------------------ offset calibration
    def _cal_update(self, t, pose, hz, off):
        cfg = self.cfg
        prev = self._cal_prev; self._cal_prev = (t, pose[0], pose[1])
        if prev is None or t <= prev[0] or t < self._freeze_until:
            return
        speed = math.hypot(pose[0] - prev[1], pose[1] - prev[2]) / (t - prev[0])
        if speed < cfg.cal_min_speed_mps:
            return
        e = hz - off; v = np.isfinite(e)
        if v.sum() < 8:
            return
        sg = max(1.4826 * float(np.median(np.abs(e[v] - np.median(e[v])))), 2e-4)
        a = 1.0 - math.exp(-(t - prev[0]) / cfg.cal_tau_s)
        off[v] += a * np.clip(e[v], -cfg.cal_clip_sigma * sg, cfg.cal_clip_sigma * sg)

    # ------------------------------------------------------------------ baseline / drift
    def _cat(self):
        return [np.concatenate(a) if a else np.zeros(0) for a in zip(*self._hist)]

    def _window_baseline(self, nz, need_bins=None):
        """per-zone median over travel bins of the bin means; NaN where a zone has too few bins."""
        need = self.cfg.min_bins if need_bins is None else need_bins
        x, y, h, zi, col, pb, fr, hraw, hcal = self._cat()
        if len(h) == 0:
            return np.full(nz, np.nan), None
        return _bin_median(zi, pb, h, nz, need), (x, y, h, zi, col, fr, pb, hraw, hcal)

    def _guard(self, t, wb):
        cfg = self.cfg
        m = np.isfinite(wb) & np.isfinite(self.base_lt)
        if m.sum() < 8:
            return
        d = wb[m] - self.base_lt[m]
        self.drift = float(np.median(np.abs(d)))
        self._wb_hist.append((t, wb.copy()))
        if len(self._wb_hist) > cfg.drift_lag_searches + 1:
            self._wb_hist.pop(0)
        self.drift_rate = 0.0
        if len(self._wb_hist) == cfg.drift_lag_searches + 1:
            t0, w0 = self._wb_hist[0]; mm = np.isfinite(w0) & np.isfinite(wb)
            if mm.sum() >= 8 and t > t0:
                self.drift_rate = float(np.median(np.abs(wb[mm] - w0[mm])) / (t - t0))
        bad = self.drift > cfg.drift_limit_m or self.drift_rate > cfg.drift_rate_limit_mps
        if bad:
            self.state = 'drift_hold'; self._release = cfg.drift_release_searches
        elif self.state == 'drift_hold':
            self._release -= 1
            if self._release <= 0:
                self.state = 'ready'
        if not bad:       # follow slow drift only while the guard is quiet
            self.base_lt[m] += cfg.lt_alpha * np.clip(d, -cfg.drift_limit_m, cfg.drift_limit_m)

    # ------------------------------------------------------------------ search
    def _search(self, t, pose, nz):
        cfg = self.cfg
        wb, cat = self._window_baseline(nz)
        self.n_searches += 1
        if cat is None:
            return []
        self._guard(t, wb)
        x, y, h, zi, col, fr, pb_all, hraw_all, hcal_all = cat
        allx, ally = x, y
        base = np.where(np.isfinite(wb), wb, np.nan)
        b0 = base[zi]
        if cfg.offset_cal and self._cal_off is not None:
            use = np.isfinite(hcal_all); hh = hcal_all
        else:
            use = np.isfinite(b0); hh = h - b0
        if use.sum() < cfg.min_points:
            self.last_score = float('nan'); self.last_hit = None
            return []
        x, y, h, col = x[use], y[use], hh[use], col[use]
        sig = 1.4826 * np.median(np.abs(h - np.median(h))) + 1e-5
        score, hit = self._chain(x, y, h, col, sig, t, pose)
        self.last_score = score; self.last_hit = hit
        if cfg.offset_cal and score >= cfg.cal_freeze_score:
            self._freeze_until = float(t) + cfg.cal_freeze_s
        thr = cfg.threshold
        if self.state != 'ready' or thr is None or hit is None or score < thr or hit.range_m < cfg.min_clearance_m:
            return []
        if cfg.classify and hit._prim is not None:
            self._classify(hit, allx, ally, hraw_all, zi, pb_all, nz)
        return [hit]

    def profile_for(self, hit):
        """(q, r) of the perpendicular profile the classifier uses for `hit` (inspection / plotting): q = offset from the candidate line [m],
        r = raw height minus the per-zone baseline that excludes the candidate band.  None if there is no candidate."""
        if hit is None or hit._prim is None or not self._hist:
            return None
        cfg = self.cfg
        x, y, h, zi, col, pb, fr, hraw, _hc = self._cat()
        ph, pc, a_lo, a_hi = hit._prim
        u = np.array([math.cos(ph), math.sin(ph)]); nv = np.array([-math.sin(ph), math.cos(ph)])
        P = np.c_[x, y]; a = P @ u; p = P @ nv - pc
        band = (a >= a_lo - cfg.cls_excl_pad_m) & (a <= a_hi + cfg.cls_excl_pad_m) & (np.abs(p) <= cfg.cls_half_m)
        base = _bin_median(zi[~band], pb[~band], hraw[~band], self._shape[0] * self._shape[1], cfg.min_bins)
        b0 = base[zi[band]]; good = np.isfinite(b0)
        return p[band][good], hraw[band][good] - b0[good]

    def _classify(self, hit, x, y, hraw, zi, pb, nz):
        cfg = self.cfg
        ph, pc, a_lo, a_hi = hit._prim
        u = np.array([math.cos(ph), math.sin(ph)]); nv = np.array([-math.sin(ph), math.cos(ph)])
        P = np.c_[x, y]; a = P @ u; p = P @ nv - pc
        along = (a >= a_lo - cfg.cls_excl_pad_m) & (a <= a_hi + cfg.cls_excl_pad_m)
        band = along & (np.abs(p) <= cfg.cls_half_m)
        base = _bin_median(zi[~band], pb[~band], hraw[~band], nz, cfg.min_bins)
        b0 = base[zi[band]]; good = np.isfinite(b0)
        res = classify_profile(p[band][good], hraw[band][good] - b0[good], cfg)
        hit.kind = res['kind']; hit.kind_detail = res

    def _chain(self, x, y, h, col, sig, t, pose):
        cfg = self.cfg
        P = np.c_[x, y]; cands = []
        sc, nn_, nf = cfg.strip_half_cells, cfg.nb_near_cells, cfg.nb_far_cells
        for ph in np.radians(np.arange(0.0, 180.0, cfg.angle_step_deg)):
            nv = np.array([-math.sin(ph), math.cos(ph)])
            b = np.floor(P @ nv / cfg.cell_m).astype(int); b -= b.min() - (nf + 4)
            nb = b.max() + nf + 5
            cnt = np.r_[0, np.cumsum(np.bincount(b, minlength=nb))]; sm = np.r_[0, np.cumsum(np.bincount(b, h, minlength=nb))]
            i = np.arange(nf + 4, nb - nf - 4)
            rg = lambda lo, hi: (cnt[hi] - cnt[lo], sm[hi] - sm[lo])
            ns, ss = rg(i - sc, i + sc + 1); nl, sl = rg(i - nf, i - nn_ + 1); nr, sr = rg(i + nn_, i + nf + 1)
            ok = (ns >= cfg.min_strip_pts) & (nl >= cfg.min_nb_pts) & (nr >= cfg.min_nb_pts)
            nn = nl + nr
            with np.errstate(divide='ignore', invalid='ignore'):
                zz = np.where(ok, (ss / np.maximum(ns, 1) - (sl + sr) / np.maximum(nn, 1)) /
                              (sig * np.sqrt(1 / np.maximum(ns, 1) + 1 / np.maximum(nn, 1))), -9.0)
            for j in np.argsort(-zz)[:4]:
                if zz[j] > 0:
                    cands.append((zz[j], ph, int(i[j]), b))
        cands.sort(key=lambda q: -q[0]); segs = []; best_line = 0.0; line_seg = None
        for zz, ph, i0, b in cands[:cfg.n_candidates]:
            s = (b >= i0 - sc) & (b <= i0 + sc)
            u = np.array([math.cos(ph), math.sin(ph)]); al = P[s] @ u
            span = al.max() - al.min(); ncol = len(np.unique(col[s]))
            if ncol < cfg.seg_min_cols or span < cfg.seg_min_span_m:
                continue
            nbm = ((b >= i0 - nf) & (b <= i0 - nn_)) | ((b >= i0 + nn_) & (b <= i0 + nf))
            hs, hn = h[s], h[nbm]
            if len(hn) < 2 * cfg.min_nb_pts:
                continue
            hnm = float(np.median(hn))
            z = (hs.mean() - hnm) / (sig * math.sqrt(1 / len(hs) + 1.57 / len(hn)))
            e0 = P[s][np.argmin(al)]; e1 = P[s][np.argmax(al)]
            # location of the hit = the ELEVATED points of the strip (a strip also contains ordinary floor points)
            hi = s & (h > hnm + max(2.0 * sig, 0.5 * float(hs.mean() - hnm)))
            if hi.sum() < 2:
                hi = s
            alh = P[hi] @ u
            seg = (z, s, e0, e1, float(hs.mean() - hnm), int(s.sum()), hi, P[hi][np.argmin(alh)], P[hi][np.argmax(alh)], float(h[hi].mean() - hnm), ph)
            if span >= cfg.line_min_span_m and ncol >= cfg.line_min_cols and z > best_line:
                best_line = z; line_seg = seg
            segs.append(seg)
        best_chain = 0.0; chain_best = None
        if cfg.chain_max_segments >= 2:
            for a in range(min(len(segs), cfg.chain_seeds)):
                chain = [segs[a]]
                for bq in range(len(segs)):
                    if len(chain) >= cfg.chain_max_segments:
                        break
                    cand = segs[bq]
                    if any((cand[1] & q[1]).sum() > cfg.chain_overlap * cand[1].sum() for q in chain):
                        continue
                    if min(np.hypot(*(p - q)) for p in (cand[2], cand[3]) for ch in chain for q in (ch[2], ch[3])) > cfg.chain_gap_m:
                        continue
                    chain.append(cand)
                if len(chain) >= 2:
                    v = sum(q[0] for q in chain) / math.sqrt(len(chain))
                    if v > best_chain:
                        best_chain = v; chain_best = chain
        if best_line <= 0.0 and best_chain <= 0.0:
            return 0.0, None
        if best_chain > best_line:
            score, chain = best_chain, chain_best
        else:
            score, chain = best_line, [line_seg]
        return float(score), self._make_hit(t, pose, score, chain, P)

    @staticmethod
    def _make_hit(t, pose, score, chain, P):
        x0, y0, yaw = pose
        pts = P[max(chain, key=lambda q: q[0])[6]]          # position from the strongest segment (the others may be noise links)
        d = np.hypot(pts[:, 0] - x0, pts[:, 1] - y0); k = int(np.argmin(d)); px, py = pts[k]
        bearing = math.atan2(math.sin(math.atan2(py - y0, px - x0) - yaw), math.cos(math.atan2(py - y0, px - x0) - yaw))
        n = sum(q[5] for q in chain)
        prim = max(chain, key=lambda q: q[0])
        height = prim[9]           # elevated points of the strongest segment minus neighbour median
        ph = prim[10]; nv = np.array([-math.sin(ph), math.cos(ph)]); uu = np.array([math.cos(ph), math.sin(ph)])
        pr = (ph, float(np.median(P[prim[6]] @ nv)), float((P[prim[6]] @ uu).min()), float((P[prim[6]] @ uu).max()))
        return CordHit(t=float(t), x=float(px), y=float(py), bearing_rad=float(bearing), range_m=float(d[k]), height_m=float(height),
                       score=float(score), n_segments=len(chain), n_points=int(n),
                       segments=[((float(q[7][0]), float(q[7][1])), (float(q[8][0]), float(q[8][1]))) for q in chain], _prim=pr)
