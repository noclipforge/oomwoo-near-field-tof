# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""SELF-CALIBRATION of the zone-space floor table (round 36).  EXPERIMENTAL, offline, not wired into node.py.

Design rule: mounts are 3D printed by different people and sag, rattle and shift; the detector must learn whatever pitch, side lean
or offset its sensor ends up with, degrade gradually (less look-ahead, slower) and only ask for service when it is truly out of
whack.  This module learns the per-mount table that zone_space.ZoneSpaceDetector judges every floor zone against.

calibrate(frames, H_nominal) -> Calib.  frames: dict of arrays dist/status/sigma/nt (N, 64) or (N, 64, 2) (slot 0 is used) and
view (N,): a heading or position group id given by the caller (e.g. the steps of a turn-in-place, or two different takes of the
same spot); optional heading (N,) rad from odometry: then the views must span >= min_turn_deg (a robot standing still in
front of an object can not fake two views -- round-36 validation V4).  Steps:
 1. per view and zone: valid share (detector statuses 5/9/12; the 5/9 share is reported too), median depth (of the 5/9 readings
    when they are at least half the frames, else of all accepted readings).  A zone is valid in a view at >= min_share.
 2. per view, a PLANE fit with the height FIXED to H_nominal (only dH within +-dH_max, default 5 mm: a
    free height trades off against pitch and lets a flat sock be fitted away).  The plane is the detector's own attitude model
    around a generic level-floor optics template (REF_*, a bench table at 67 mm), so the per-ring elevation angles and
    the "far ring moves ~70 %" share (far_gain) are the same ones the detector uses:
        1/Ze = (1/Zref) * REF_H/(H+dH) - g * (sin(pitch) + sin(roll)*tan(az)) / (H+dH),   g = far_gain in the far ring, else 1
    (this is the spec's 1/Z = c0 + c_el*tan(el) + c_az*tan(az) with tan(el) per zone taken from the template).  Fitted in the
    height domain (h = (H+dH)*(1 - Z/Ze), + = raised above the plane), one 3-MAD trim pass, dH on a 0.1 mm grid.
 3. ACCEPTANCE: >= min_views views (a single still view is NEVER accepted: a flat sock or mat fits as a fake pose), whose own
    pitch and roll agree within view_tol_deg, and whose per-zone medians agree within zone_tol_mm (height equivalent) for at least
    zone_agree of the zones valid in any view.  Zones whose views disagree are DROPPED (unusable), never averaged.
 4. table = per-zone median over the views; the plane is refitted on it; a zone standing more than res_drop mm ABOVE the plane is
    dropped too (an object or mat that sat still in every view; real optics deviations are kept as per-zone residuals because
    the table stores the measured depth, i.e. plane + residual).  This drop is an addition to the spec: in round-36 validation
    V4 (robot still in front of an object, two shifted windows) it cut the accepted calibrations that left the robot neither
    stopped nor slowed from 10 to 1; it costs a few real floor zones (1 of 24 on one bench take, up to 4 on the other sensor).
 5. per zone: table depth, valid share, 5/9 share, height-noise sd (robust, pooled over views), sensor-sigma q90, usable flag.
 6. HEALTH (numbers first): far-ring median, usable zones per ring, look-ahead (deepest ring with >= ring_min usable zones whose
    noise threshold still sees see_mm), fit residuals.  'normal': far median 210-285 mm, >= 6 of 8 far zones usable, near ring
    >= 100 mm.  'degraded': otherwise, while the near + mid rings still give >= 10 usable zones and a good plane fit.
    'service': no good plane fit from the near + mid rings (fewer than nm_min usable zones within fit_in_mm of the plane, or
    residual rms above fit_rms_max: too few usable zones, residuals too large, floor not in view).
accept_update(stored, new): a new calibration replaces a stored one only if accepted and within max_change_deg / max_change_mm of
it; a bigger change sets recal_big and needs >= big_views views.  Calib.to_json / from_json persist it per robot and sensor.
"""
import json
import math
import warnings

import numpy as np

from . import zone_space as zs

REF_H = 67.0
# generic level-floor template (bench table, 67 mm, slot 0, statuses 5/9), rows (azimuth) 0-7 per ring
REF_RINGS = ((129.0, 136.0, 140.0, 142.0, 139.0, 132.0, 126.0, 120.0),
             (181.0, 184.0, 191.0, 192.0, 195.0, 186.0, 185.0, 179.0),
             (276.0, 264.0, 270.0, 273.0, 278.0, 268.0, 287.0, 292.0))
COL = np.arange(64) % 8
FLOOR = COL < zs.NFLOOR_COLS
AZ = zs.zone_dirs()[0]
TY = np.tan(AZ)

CAL_DEFAULTS = {
    'dH_max': 5.0,          # mm, allowed height change around H_nominal
    'far_gain': 0.7,        # share of the pitch/roll terms in the far ring (same as the r35/r36 detector)
    'min_share': 0.5,       # a zone is valid in a view if this share of its frames has an accepted reading
    'st12': 1.0,            # accept status 12 (as the detector does)
    'min_views': 2.0,       # views needed (a single still view is never accepted)
    'view_tol_deg': 0.5,    # still views (no heading evidence): their own pitch/roll must agree this well
    'view_pose_max_deg': 3.0,  # views WITH heading evidence: each may sit up to this differently (a rigid seat change on carpet,
                               # 1-1.4 deg on bench data; within the tilt gauge's +-3 deg); compared on residuals, table at the median pose
    'min_turn_deg': 60.0,   # if frames carry 'heading' (rad, odometry): the views' mean headings must span at least this
    'zone_tol_mm': 3.0,     # per-zone medians must agree this well (height equivalent) ...
    'zone_agree': 0.8,      # ... for at least this share of the zones valid in any view
    'res_drop': 4.0,        # mm, a zone standing more than this above the fitted plane is dropped
    'fit_rms_max': 3.0,     # mm, near+mid residual rms allowed for a good plane fit ...
    'fit_in_mm': 4.0,       # ... and near+mid zones within +-this of the plane ...
    'nm_min': 10.0,         # ... must number at least this many
    'far_lo': 210.0, 'far_hi': 285.0, 'far_min': 6.0, 'near_lo': 100.0,   # 'normal' band
    'ring_min': 3.0, 'see_mm': 12.0, 'k': 3.0, 'T0': 10.0,               # look-ahead estimate (same rule as the detector)
    'max_change_deg': 4.0, 'max_change_mm': 8.0, 'big_views': 3.0,        # accept_update bounds
}


def ref_table(H=REF_H):
    """Template depths (64,), NaN above the floor rings, scaled to height H."""
    t = np.full(64, np.nan)
    for c, ring in enumerate(REF_RINGS):
        t[COL == c] = np.asarray(ring) * (H / REF_H)
    return t


def plane_depth(pitch, roll, dH, H, far_gain=0.7, ref=None):
    """Expected floor depth (64,) for a sensor at height H+dH, pitch/roll (rad, + = floor reads farther / farther at az > 0)."""
    ref = ref_table(REF_H) if ref is None else ref
    g = np.where(COL == 2, far_gain, 1.0)
    Hh = H + dH
    inv = (1.0 / ref) * (REF_H / Hh) - g * (math.sin(pitch) + math.sin(roll) * TY) / Hh
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(inv > 0, 1.0 / inv, np.nan)


def fit_plane(med, H, dH_max=5.0, far_gain=0.7, trim=True):
    """Fit pitch/roll (and dH within +-dH_max) of the plane model to per-zone depths med (64,).  Returns dict with pitch_deg,
    roll_deg, dH, res (64, height mm above the plane, NaN where med is NaN), used (zones kept after the trim), rms, n."""
    m = FLOOR & np.isfinite(med) & (med > 0)
    out = dict(pitch_deg=np.nan, roll_deg=np.nan, dH=np.nan, res=np.full(64, np.nan), used=np.zeros(64, bool), rms=np.nan, n=0)
    if m.sum() < 4:
        return out
    a = REF_H / ref_table(REF_H)
    g = np.where(COL == 2, far_gain, 1.0)
    use = m.copy()
    best = None
    for it in range(2 if trim else 1):
        best = None
        for dH in np.arange(-dH_max, dH_max + 1e-9, 0.1):
            Hh = H + dH
            # res = Hh - Z*(a - g*s1 - g*s2*tan az): linear in (s1, s2) = (sin pitch, sin roll)
            A = np.c_[med[use] * g[use], med[use] * g[use] * TY[use]]
            y = -(Hh - med[use] * a[use])
            co, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = Hh - med[use] * (a[use] - g[use] * (co[0] + co[1] * TY[use]))
            sse = float(np.sum(r ** 2))
            if best is None or sse < best[0] - 1e-12:
                best = (sse, dH, co)
        _, dH, co = best
        Hh = H + dH
        res = np.full(64, np.nan)
        res[m] = Hh - med[m] * (a[m] - g[m] * (co[0] + co[1] * TY[m]))
        if it == 0 and trim:
            rr = res[m]; md = float(np.median(rr))
            mad = float(np.median(np.abs(rr - md))) * 1.4826 + 0.3
            keep = np.abs(rr - md) <= 3.0 * mad
            idx = np.flatnonzero(m)
            use = np.zeros(64, bool); use[idx[keep]] = True
            if use.sum() < 4:
                use = m.copy()
                break
    s1, s2 = (float(np.clip(v, -1.0, 1.0)) for v in co)
    out.update(pitch_deg=math.degrees(math.asin(s1)), roll_deg=math.degrees(math.asin(s2)), dH=float(dH), res=res, used=use,
               rms=float(np.sqrt(np.mean(res[use] ** 2))), n=int(m.sum()))
    return out


class Calib:
    """An accepted (or rejected) self-calibration.  table: (64,) mm, NaN = not a usable floor zone (the detector's table)."""
    FIELDS = ('H', 'dH', 'pitch_deg', 'roll_deg', 'table', 'resid_mm', 'share', 'share59', 'noise_sd', 'sig_q90', 'usable',
              'accepted', 'reasons', 'n_views', 'view_fits', 'dropped', 'health', 'health_info', 'recal_big', 'fold_deg',
              'far_gain', 'ref_table', 'ref_unc', 'ref_src', 'provenance')
    # ref_table (64) = the floor reference of EVERY floor zone the detector judges: the table where it is
    # measured, else an estimate from the fitted plane + the same-ring neighbours' residuals (ref_src 'plane', with ref_unc mm added
    # to that zone's threshold).  ref_src per zone: 'measured' (views agree), 'far_view' (views disagreed; the farther view matched
    # the plane: an object only shortens depth), 'stored' (provisional update: the stored shape moved by the plane change), 'plane',
    # or None (no reference).  provenance: {'kind': 'turned' (heading evidence >= min_turn_deg) | 'still' (no heading evidence:
    # never a full calibration, see accept_update) | 'unknown' (legacy JSON), ...}.

    def __init__(self, **kw):
        for k in self.FIELDS:
            setattr(self, k, kw.get(k))
        if self.fold_deg is None:
            self.fold_deg = [0.0, 0.0]

    def to_json(self):
        def conv(v):
            if isinstance(v, np.ndarray):
                return [None if (isinstance(x, float) and not math.isfinite(x)) else (bool(x) if v.dtype == bool else float(x))
                        for x in v.tolist()]
            if isinstance(v, (np.floating, float)):
                return float(v) if math.isfinite(float(v)) else None
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.bool_,)):
                return bool(v)
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        return json.dumps({k: conv(getattr(self, k)) for k in self.FIELDS})

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        for k in ('table', 'resid_mm', 'share', 'share59', 'noise_sd', 'sig_q90', 'ref_table', 'ref_unc'):
            if d.get(k) is not None:
                d[k] = np.array([np.nan if x is None else x for x in d[k]], float)
        if d.get('usable') is not None:
            d['usable'] = np.array(d['usable'], bool)
        if isinstance(d.get('dropped'), dict):                 # JSON object keys are strings: zones are ints
            d['dropped'] = {int(k): v for k, v in d['dropped'].items()}
        if d.get('provenance') is None:
            d['provenance'] = {'kind': 'unknown', 'note': 'legacy calibration without provenance: treated as still views'}
        c = cls(**d)
        if c.ref_table is None and c.table is not None:
            fill_refs(c)
        return c

    def copy(self):
        return Calib.from_json(self.to_json())

    def save(self, path):
        with open(path, 'w') as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_json(f.read())


def _as_frames(frames):
    D = np.asarray(frames['dist'], float); S = np.asarray(frames['status'], float)
    if D.ndim == 3:
        D = D[:, :, 0]; S = S[:, :, 0]
    n = len(D)
    SG = frames.get('sigma'); NT = frames.get('nt')
    SG = np.full((n, 64), np.nan) if SG is None else np.asarray(SG, float)
    if SG.ndim == 3:
        SG = SG[:, :, 0]
    NT = np.ones((n, 64)) if NT is None else np.asarray(NT, float)
    if NT.ndim == 3:
        NT = NT[:, :, 0]
    V = np.zeros(n, int) if frames.get('view') is None else np.asarray(frames['view'])
    return D, S, SG, NT, V


ROW = np.arange(64) // 8


def _plane_terms(pitch_deg, roll_deg, far_gain):
    g = np.where(COL == 2, far_gain, 1.0)
    return REF_H / ref_table(REF_H) - g * (math.sin(math.radians(pitch_deg)) + math.sin(math.radians(roll_deg)) * TY)


def _height_res(depth, pitch_deg, roll_deg, Hh, far_gain):
    """height (mm) of depth above the plane (same model as fit_plane): Hh - Z*(a - g*(sin p + sin r tan az))."""
    return Hh - np.asarray(depth, float) * _plane_terms(pitch_deg, roll_deg, far_gain)


def _nb_res(res, have, z, span=2):
    """mean residual of the same-ring zones nearest in azimuth (rows +-1, else +-2) that have a residual."""
    for d in range(1, span + 1):
        nb = [z + 8 * k for k in (-d, d) if 0 <= ROW[z] + k <= 7 and have[z + 8 * k]]
        if nb:
            return float(np.mean(res[nb]))
    return 0.0


def fill_refs(cal, tol_unc=(0.5, 3.0)):
    """Give every floor zone without a table depth an ESTIMATED floor reference (a zone
    dropped at calibration must not become a silent hole): the fitted plane at that zone, shifted by the same-ring neighbours'
    residual, ref_src 'plane', with ref_unc = robust sd of that ring's residuals (0.5-3 mm; 3 mm if the ring has < 3 table zones)
    that the detector adds to the zone's threshold.  Sets cal.ref_table / ref_unc / ref_src; returns cal."""
    t = np.asarray(cal.table, float)
    have = FLOOR & np.isfinite(t)
    g = cal.far_gain if cal.far_gain is not None else 0.7
    pd_ = cal.pitch_deg if cal.pitch_deg is not None and math.isfinite(cal.pitch_deg) else 0.0
    rd_ = cal.roll_deg if cal.roll_deg is not None and math.isfinite(cal.roll_deg) else 0.0
    dH = cal.dH if cal.dH is not None and math.isfinite(cal.dH) else 0.0
    if cal.fold_deg is not None:
        pd_ += float(cal.fold_deg[0]); rd_ += float(cal.fold_deg[1])
    Hh = cal.H + dH
    a = _plane_terms(pd_, rd_, g)
    res = np.where(have, _height_res(t, pd_, rd_, Hh, g), np.nan)
    old_src = list(cal.ref_src) if cal.ref_src is not None else [None] * 64
    ref = np.where(have, t, np.nan); unc = np.zeros(64); src = [None] * 64
    for r in range(3):
        rr = res[have & (COL == r)]
        u = tol_unc[1] if len(rr) < 3 else float(np.clip(1.4826 * np.median(np.abs(rr - np.median(rr))), *tol_unc))
        for z in np.flatnonzero((COL == r) & FLOOR):
            if have[z]:
                src[z] = old_src[z] if old_src[z] in ('measured', 'far_view', 'stored') else 'measured'
                continue
            corr = _nb_res(res, have, z)
            if a[z] > 0:
                ref[z] = (Hh - corr) / a[z]; unc[z] = u; src[z] = 'plane'
                # a FAR-ring zone that stood X mm above the plane in every view: the far ring is where the plane model is weakest
                # (the 70 % tilt share is a placeholder), and on real data such zones are optics (measured on bench data: 4-8 mm on
                # empty floor, which read as a permanent caution and one false stop against the bare plane).  Its uncertainty is X.
                # Only a raise BELOW the detection threshold T0: it is indistinguishable from a sub-threshold object, which would not
                # stop the robot anyway; a raise >= T0 is an obstacle by the detector's own rule and stays judged against the plane
                # (round-36 V4: still robot in front of far-ring objects raised 10-20 mm -- those must keep stopping).
                why = (cal.dropped or {}).get(int(z), '') if isinstance(cal.dropped, dict) else ''
                if r == 2 and isinstance(why, str) and why.startswith('raised_'):
                    try:
                        x = float(why[len('raised_'):].rstrip('m'))
                        if x < CAL_DEFAULTS['T0']:
                            unc[z] = max(u, x)
                    except ValueError:
                        pass
    cal.ref_table, cal.ref_unc, cal.ref_src = ref, np.where(have, 0.0, np.where(np.isfinite(ref), unc, np.nan)), src
    return cal


def _holes_info(cal_src, table):
    """positions of zones without a measured/trusted reference: [(zone, ring, lane)], whether two of them touch in lanes 2-5
    (a central block), and the lanes with neither a near nor a mid trusted reference (per-LANE, not per ring)."""
    trusted = FLOOR & np.isfinite(np.asarray(table, float))
    holes = [(int(z), int(COL[z]), int(ROW[z])) for z in np.flatnonzero(FLOOR & ~trusted)]
    hs = {z for z, _, _ in holes if 2 <= ROW[z] <= 5}
    block = any((z + 8 in hs) or (COL[z] < 2 and z + 1 in hs) for z in hs)   # neighbours in azimuth or in ring, central lanes
    lanes = [int(l) for l in range(8) if not (trusted[l * 8] or trusted[l * 8 + 1])]
    return holes, bool(block), lanes


def _health(table, usable, res, H, c):
    near = usable & (COL == 0); mid = usable & (COL == 1); far = usable & (COL == 2)
    nm = near | mid
    rings = [int((usable & (COL == r)).sum()) for r in range(3)]
    med = [float(np.median(table[usable & (COL == r)])) if rings[r] else None for r in range(3)]
    rr = res[nm & np.isfinite(res)]
    rms = float(np.sqrt(np.mean(rr ** 2))) if len(rr) else None
    n_in = int((np.abs(rr) <= c['fit_in_mm']).sum())
    fit_ok = n_in >= c['nm_min'] and rms is not None and rms <= c['fit_rms_max']
    look = 0.0
    for r in (2, 1, 0):
        z = usable & (COL == r)
        if z.sum() >= c['ring_min']:
            thr = np.maximum(c['T0'], c['k'] * zs.sigma_h(table[z], extrap=True))
            if int((thr <= c['see_mm']).sum()) >= c['ring_min']:
                look = float(np.median(table[z][thr <= c['see_mm']])); break
    holes, block, lanes = _holes_info(None, table)
    normal = (fit_ok and med[2] is not None and c['far_lo'] <= med[2] <= c['far_hi'] and rings[2] >= c['far_min']
              and med[0] is not None and med[0] >= c['near_lo'] and not block and not lanes)
    cls = 'normal' if normal else ('degraded' if fit_ok else 'service')
    return cls, dict(far_median_mm=med[2], mid_median_mm=med[1], near_median_mm=med[0], usable_near=rings[0], usable_mid=rings[1],
                     usable_far=rings[2], lookahead_mm=look, fit_rms_mm=rms, fit_inliers_nm=n_in,
                     max_raise_mm=float(np.nanmax(res[usable])) if np.isfinite(res[usable]).any() else None,
                     holes=holes, central_block=block, lane_holes=lanes)


def calibrate(frames, H_nominal, **opts):
    """Self-calibrate from frames (see module doc).  Returns a Calib (check .accepted and .reasons)."""
    c = dict(CAL_DEFAULTS); c.update(opts)
    H = float(H_nominal)
    D, S, SG, NT, V = _as_frames(frames)
    acc_st = (5.0, 9.0, 12.0) if c['st12'] else (5.0, 9.0)
    ok = FLOOR[None, :] & (NT >= 1) & np.isin(S, acc_st) & np.isfinite(D) & (D > 0)
    ok59 = ok & np.isin(S, (5.0, 9.0))
    views = sorted(set(V.tolist()))
    meds, valids, fits, sh_all, sh59_all = [], [], [], [], []
    for v in views:
        f = V == v
        sh = ok[f].mean(0); sh59 = ok59[f].mean(0)
        med = np.full(64, np.nan)
        for z in np.flatnonzero(FLOOR & (sh >= c['min_share'])):
            src = ok59[f, z] if sh59[z] >= c['min_share'] else ok[f, z]
            med[z] = float(np.median(D[f, z][src]))
        meds.append(med); valids.append(np.isfinite(med)); sh_all.append(sh); sh59_all.append(sh59)
    M = np.array(meds); Vd = np.array(valids)
    # the height is a property of the mount, common to all views: fit it once on the pooled medians, then each view's own
    # pitch/roll with that height (height and pitch trade off, so a free height per view would make the views disagree in pitch)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        pooled = np.nanmedian(np.where(Vd, M, np.nan), 0) if Vd.any() else np.full(64, np.nan)
    dH0 = fit_plane(pooled, H, c['dH_max'], c['far_gain'])['dH']
    dH0 = 0.0 if not np.isfinite(dH0) else dH0
    fits = [fit_plane(M[i], H + dH0, 0.0, c['far_gain']) for i in range(len(views))]
    for f in fits:
        f['dH'] = dH0
    reasons = []
    if len(views) < c['min_views']:
        reasons.append('too_few_views(%d<%d)' % (len(views), int(c['min_views'])))
    hd = frames.get('heading')
    turned_ok, turn_spread = False, None
    if hd is not None and len(views) >= 2:                # odometry check: the views must really be different headings
        hd = np.asarray(hd, float)
        mh = [math.atan2(np.nanmean(np.sin(hd[V == v])), np.nanmean(np.cos(hd[V == v]))) for v in views]
        spread = max(abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b)))) for a in mh for b in mh)
        turn_spread = float(spread) if math.isfinite(spread) else None
        if not spread >= c['min_turn_deg']:
            reasons.append('views_not_turned(%.0f deg < %.0f)' % (spread, c['min_turn_deg']))
        else:
            turned_ok = True
    vp = [f['pitch_deg'] for f in fits]; vr = [f['roll_deg'] for f in fits]
    g = c['far_gain']
    # Real turn-in-place bench data (carpet, 4 headings): every time the robot is set down it sits 1-1.4 deg
    # differently -- a RIGID pose change of the whole view, which the raw per-zone comparison read as 'zones disagree' (only
    # 17 % / 42 % agreed) and the final fit on the few agreeing zones pinned dH at its +-5 bound.  So each view's own plane
    # (pitch/roll, common height) is removed first and the views are compared on their RESIDUALS (an object is a LOCAL residual in
    # one view, a seat difference is a plane); the table is built at the views' MEDIAN pose (the tilt gauge follows the robot's
    # actual seat).  With heading evidence the views may differ by up to view_pose_max_deg; still views (the robot was never set
    # down again in between, so there is no seat change to allow) keep the tight view_tol_deg.
    pose_tol = c['view_pose_max_deg'] if turned_ok else c['view_tol_deg']
    fits_ok = bool(len(views) >= 1 and np.all(np.isfinite(vp)) and np.all(np.isfinite(vr)))
    if len(views) >= 2:
        if not fits_ok:
            reasons.append('view_fit_failed')
        elif max(vp) - min(vp) > pose_tol or max(vr) - min(vr) > pose_tol:
            reasons.append('views_disagree_pose(pitch %.2f, roll %.2f deg > %.1f)' % (max(vp) - min(vp), max(vr) - min(vr), pose_tol))
    cand = FLOOR & Vd.any(0)
    allv = FLOOR & Vd.all(0)
    Hh0 = H + dH0
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if fits_ok:
            if turned_ok:                            # each seated view keeps its own pose
                vpp, vrr = vp, vr
                ref_p, ref_r = float(np.median(vp)), float(np.median(vr))
            else:
                # still views: the robot was never set down again, so there is no seat change to allow -- ONE common pose (fitted
                # on the pooled medians).  A per-view pose let the object's own view absorb part of a flat object (on a real white
                # sock: 98 % -> 76 % evidence)
                pf = fit_plane(pooled, Hh0, 0.0, g)
                ref_p = pf['pitch_deg'] if np.isfinite(pf['pitch_deg']) else float(np.median(vp))
                ref_r = pf['roll_deg'] if np.isfinite(pf['roll_deg']) else float(np.median(vr))
                vpp, vrr = [ref_p] * len(views), [ref_r] * len(views)
            R = np.array([np.where(Vd[i], _height_res(M[i], vpp[i], vrr[i], Hh0, g), np.nan) for i in range(len(views))])
            a_ref = _plane_terms(ref_p, ref_r, g)
            at_ref = lambda res: np.where(a_ref > 0, (Hh0 - res) / a_ref, np.nan)     # residual -> depth at the reference pose
            spread = np.nanmax(R, 0) - np.nanmin(R, 0)
            mid_ = at_ref(np.nanmedian(R, 0))
            low_ = at_ref(np.nanmin(R, 0))          # the view whose zone stands LOWEST: an object only ever raises a residual
        else:                                        # no plane per view: the raw comparison (the earlier rule)
            mid_ = np.nanmedian(np.where(Vd, M, np.nan), 0)
            spread = H * (np.nanmax(np.where(Vd, M, np.nan), 0) - np.nanmin(np.where(Vd, M, np.nan), 0)) / mid_
            low_ = np.nanmax(np.where(Vd, M, np.nan), 0)
    agree = allv & (spread <= c['zone_tol_mm'])
    if len(views) >= 2:
        share_agree = float(agree.sum()) / max(1, int(cand.sum()))
        if share_agree < c['zone_agree']:
            reasons.append('views_disagree_zones(%.0f%% agree)' % (100 * share_agree))
    else:
        share_agree = None
    dropped = {}
    for z in np.flatnonzero(cand & ~agree):
        dropped[int(z)] = 'views_disagree' if allv[z] else 'not_valid_in_every_view'
    table = np.where(agree, mid_, np.nan)
    fit = fit_plane(table, H, c['dH_max'], c['far_gain'])
    # zones standing above the (trimmed) plane: an object that sat still in every view.  One pass only (no cascade).
    # Only for views WITHOUT heading evidence: with a real turn no floor object can sit in the same zone in every view, so a zone
    # raised in all of them is the sensor's own pattern (optics, or a part of the robot in view) and stays measured.
    hi = np.isfinite(fit['res']) & (fit['res'] > c['res_drop']) & (not turned_ok)
    if hi.any():
        for z in np.flatnonzero(hi):
            dropped[int(z)] = 'raised_%.1fmm' % fit['res'][z]
        table = np.where(hi, np.nan, table)
        fit = fit_plane(table, H, c['dH_max'], c['far_gain'])
    # a zone whose views DISAGREE (or that was valid in only some views) is restored from the
    # view where it stands LOWEST (an object or cable only ever raises it) when that matches the fitted plane + the same-ring
    # neighbours within zone_tol_mm; otherwise it gets a plane estimate below (fill_refs), never a hole.
    src = [None] * 64
    restored = []
    if np.isfinite(fit['pitch_deg']):
        Hh = H + fit['dH']
        have = np.isfinite(table)
        res_t = np.where(have, _height_res(table, fit['pitch_deg'], fit['roll_deg'], Hh, g), np.nan)
        res_f = _height_res(low_, fit['pitch_deg'], fit['roll_deg'], Hh, g)
        for z, why in sorted(dropped.items()):
            # with heading evidence a zone valid in every view is restored from its lowest view outright: an object can not stay in
            # place through a turn, so the lowest view is the floor (or the sensor's own pattern: on bench data far lanes
            # 4-7 raised 3-12 mm differently in each of the 4 headings)
            if why in ('views_disagree', 'not_valid_in_every_view') and np.isfinite(low_[z]) and (
                    (turned_ok and why == 'views_disagree') or abs(res_f[z] - _nb_res(res_t, have, z)) <= c['zone_tol_mm']):
                table[z] = low_[z]; src[z] = 'far_view'; restored.append(int(z))
    usable = np.isfinite(table)
    # noise: heights relative to each view's own median, pooled
    hs = [[] for _ in range(64)]
    sg = [[] for _ in range(64)]
    for i, v in enumerate(views):
        f = V == v
        for z in np.flatnonzero(usable):
            d = D[f, z][ok[f, z]]
            hs[z].extend((H * (1.0 - d / M[i, z])).tolist() if np.isfinite(M[i, z]) else [])
            s_ = SG[f, z][ok[f, z]]
            sg[z].extend(s_[np.isfinite(s_)].tolist())
    noise = np.full(64, np.nan); q90 = np.full(64, np.nan)
    for z in np.flatnonzero(usable):
        x = np.asarray(hs[z])
        if len(x) >= 5:
            noise[z] = 1.4826 * float(np.median(np.abs(x - np.median(x))))
        if len(sg[z]) >= 5:
            q90[z] = float(np.percentile(sg[z], 90))
    health, info = _health(table, usable, fit['res'], H, c)
    info['zone_agree_share'] = share_agree
    info['restored_far_view'] = restored
    # a height fit sitting at its +-dH_max bound means the real height is outside what the fit may use
    # (a sensor at +5.0 mm dropped three empty-floor far zones as 'raised'): not 'normal'
    info['dH_at_bound'] = bool(np.isfinite(fit['dH']) and abs(fit['dH']) >= c['dH_max'] - 0.05)
    if info['dH_at_bound'] and health == 'normal':
        health = 'degraded'
    accepted = not reasons and health != 'service'
    if health == 'service':
        reasons.append('service')
    # provenance : only views with heading evidence (odometry spread >= min_turn_deg) are a full
    # calibration; views without it are 'still' and accept_update uses them only as a provisional update of a stored one
    prov = dict(kind='turned' if turned_ok else 'still', n_views=len(views), heading_spread_deg=turn_spread)
    cal = Calib(H=H, dH=fit['dH'], pitch_deg=fit['pitch_deg'], roll_deg=fit['roll_deg'], table=table, resid_mm=fit['res'],
                share=np.mean(sh_all, 0), share59=np.mean(sh59_all, 0), noise_sd=noise, sig_q90=q90, usable=usable,
                accepted=bool(accepted), reasons=reasons, n_views=len(views),
                view_fits=[(f['pitch_deg'], f['roll_deg'], f['dH']) for f in fits], dropped=dropped, health=health,
                health_info=info, recal_big=False, fold_deg=[0.0, 0.0], far_gain=c['far_gain'], ref_src=src, provenance=prov)
    return fill_refs(cal)


def accept_update(stored, new, single_heading=False, **opts):
    """Decide whether `new` replaces `stored`.  Returns (calib_to_use, info dict: replaced, recal_big, reason).  Never changes its
    inputs : a changed calibration is returned as a copy.
    FULL replacement needs heading evidence: new.provenance['kind'] == 'turned' (calibrate() given odometry headings spanning
    >= min_turn_deg).  Views without it ('still', or a legacy calibration) are treated as single_heading=True, whatever the caller
    says (refusing still views must not be the caller's job).
    single_heading: the new views were all taken at ONE heading (robot never turned, e.g. two still recordings).  Such a
    calibration cannot tell a flat object from floor (round-36 V4), so it is used only as a PROVISIONAL update of an existing
    stored calibration, within the normal change bound (never a big change, never from scratch -- with no stored calibration the
    sensor stays UNCALIBRATED): the stored table is moved by the plane change, zones whose new median deviates from that by more
    than zone_tol_mm take the moved stored shape as their reference (ref_src 'stored'), the update is refused if fewer than
    zone_agree of the stored zones agree, and it is marked provisional (health_info['provisional'], provenance kind 'still').
    The change is measured on ABSOLUTE heights (H + dH: 67 -> 76 mm is a 9 mm change, not 0)."""
    c = dict(CAL_DEFAULTS); c.update(opts)
    if new is None or not new.accepted:
        return stored, dict(replaced=False, recal_big=False, reason='new_not_accepted')
    if (new.provenance or {}).get('kind') != 'turned':
        single_heading = True
    if stored is None:
        if single_heading:
            return None, dict(replaced=False, recal_big=False, reason='single_heading_needs_a_stored_calibration')
        return new, dict(replaced=True, recal_big=False, reason='no_stored')
    # the stored pose includes what the detector folded in while driving
    sp = stored.pitch_deg + stored.fold_deg[0]; sr = stored.roll_deg + stored.fold_deg[1]
    dp, dr = abs(new.pitch_deg - sp), abs(new.roll_deg - sr)
    dh = abs((new.H + new.dH) - (stored.H + stored.dH))
    big = dp > c['max_change_deg'] or dr > c['max_change_deg'] or dh > c['max_change_mm']
    if big and (single_heading or new.n_views < c['big_views']):
        st = stored.copy(); st.recal_big = True
        return st, dict(replaced=False, recal_big=True, change=(dp, dr, dh),
                        reason='big_change_needs_a_turn' if single_heading else 'big_change_needs_%d_views' % int(c['big_views']))
    if single_heading:
        # the stored table holds the floor SHAPE from an earlier calibration; move it by the plane change only (as the fold-in
        # does) and keep the new medians only where they agree with that: an object that sat in both still views shows up as a
        # local deviation from the moved shape, not as a plane change
        g = c['far_gain']
        old_p = plane_depth(math.radians(sp), math.radians(sr), stored.dH, stored.H, g)
        new_p = plane_depth(math.radians(new.pitch_deg), math.radians(new.roll_deg), new.dH, new.H, g)
        st_ref = np.asarray(stored.ref_table if stored.ref_table is not None else stored.table, float)
        st_tab = np.asarray(stored.table, float)
        Hn = new.H + new.dH
        with np.errstate(invalid='ignore', divide='ignore'):
            moved_ref = 1.0 / (1.0 / st_ref + (1.0 / new_p - 1.0 / old_p))
            moved = np.where(np.isfinite(st_tab), moved_ref, np.nan)
            dev = Hn * np.abs(np.asarray(new.table, float) - moved) / moved
        base = np.isfinite(moved)
        ok = base & np.isfinite(dev) & (dev <= c['zone_tol_mm'])
        share = float(ok.sum()) / max(1, int(base.sum()))
        if share < c['zone_agree']:
            return stored, dict(replaced=False, recal_big=False, reason='single_heading_shape_disagrees(%.0f%% agree)' % (100 * share),
                                change=(dp, dr, dh))
        out = new.copy()
        out.table = np.where(ok, out.table, np.where(base, moved, np.nan))
        out.usable = np.isfinite(out.table)
        src = list(out.ref_src or [None] * 64)
        for z in np.flatnonzero(base & ~ok):
            out.dropped[int(z)] = 'shape_vs_stored_%.1fmm' % dev[z] if np.isfinite(dev[z]) else 'not_valid'
            src[z] = 'stored'
        out.ref_src = src
        fill_refs(out)
        holes, block, lanes = _holes_info(None, out.table)
        out.health = 'degraded' if out.health == 'normal' else out.health
        out.health_info = dict(out.health_info or {}, provisional=True, shape_agree_share=share, holes=holes, central_block=block,
                               lane_holes=lanes)
        out.provenance = dict(kind='still', provisional_update_of=(stored.provenance or {}).get('kind', 'unknown'),
                              n_views=new.n_views)
        return out, dict(replaced=True, recal_big=False, reason='provisional_single_heading', change=(dp, dr, dh),
                         shape_dropped=int((base & ~ok).sum()))
    out = new.copy(); out.recal_big = bool(big)
    return out, dict(replaced=True, recal_big=bool(big), reason='ok', change=(dp, dr, dh))


def frames_from(takes, windows=None):
    """Helper: build calibrate() frames from a list of cache-style dicts (dist/status/sigma/nt (N,64,2)); one view per take.
    windows: optional list of index slices per take."""
    out = {k: [] for k in ('dist', 'status', 'sigma', 'nt', 'view')}
    for v, o in enumerate(takes):
        sl = slice(None) if windows is None else windows[v]
        for k in ('dist', 'status', 'sigma', 'nt'):
            out[k].append(np.asarray(o[k])[sl][:, :, 0])
        out['view'].append(np.full(len(np.asarray(o['dist'])[sl]), v))
    return {k: np.concatenate(v) for k, v in out.items()}
