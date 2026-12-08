# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Opt-in RUG-FIRST pass.  Pure numpy, no ROS.  EXPLORATORY, default OFF (env OOMWOO_RUG_PASS).

Design priority: the robot must get onto rugs and over low thresholds, even at a measured cost in cords.

Signature (measured on recorded bench runs): seen from hard floor, a rug edge produces LOW marks
(<= ~20 mm) spread 0.22-0.30 m deep along the heading and 7-107 of them; an 8 mm cord on plain floor gives 3-5 marks 0.01-0.13 m deep.
So: a low, wide AND deep cluster of marks is raised floor (a rug); it opens a rug REGION in odom (from the cluster onward, region_depth
deep, region_side past its ends) in which low marks are not obstacles.  Marks taller than h_cap are never touched (a sock / shoe / toy
on the rug still stops the robot).  Decided at the normal gate distance: no hold, so no blind-zone problem.
Known, ACCEPTED cost: cords (and other low flat things <= h_cap) lying on a rug or mixed into a rug edge's marks are not stopped for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from .core import NearFieldDetector, Result
from .step_pass import _bands


@dataclass
class RugSpec:
    h_cap: float = 0.022        # [m] marks taller than this are never dropped (pile jitter makes a 10 mm rug edge read up to ~20 mm)
    depth_min: float = 0.18     # [m] p95-p5 spread of a cluster along the heading that makes it raised floor (cords: <= 0.13 measured)
    n_min: int = 6              # marks in the cluster (cords: 3-5 measured)
    width_min: float = 0.20     # [m] lateral spread
    link: float = 0.08          # [m] cluster linkage in range ...
    link_deg: float = 10.0      # [deg] ... and bearing
    region_depth: float = 1.5   # [m] rug region reaches this far beyond the cluster's near end
    region_side: float = 0.35   # [m] and this far past its lateral ends (the edge continues beside the robot)
    region_back: float = 0.08   # [m] and starts this far before the cluster's near end (far-row marks land in front of the edge)
    remeasure: bool = True      # a low mark the accurate steep rows now see as floor (median < remeasure_h) is not an obstacle
    remeasure_h: float = 0.005  # [m] (a 4.5-7 mm rug edge reads its true height there; an 8 mm cord reads >= 8 mm)
    remeasure_r: float = 0.03   # [m] steep-row returns this close to the mark (plan view)
    el_max: float = -8.0        # [deg] steep rows (sensor frame) for the re-measure
    r_max: float = 0.60
    region_ttl: float = 8.0     # [s] since the cluster was last seen
    keep_alive: bool = False    # a region the robot itself is inside stays alive (on a rug there are no new edge marks to renew it)
    rough_k: float = 0.0        # > 0: ON-RUG MODE: while the robot is inside a region, low marks in it <= rough_k x the robust spread of the
                                #     steep-row heights in front (the carpet's own bumpiness) are pile, not obstacles
    exit_mode: bool = False     # RUG EXIT: when the fitted floor drops by a rug's height (the steep rows see the lower floor beyond the rug
                                #     while the robot is still on it) soon after a rug region existed, marks near the robot no higher than
                                #     that drop + exit_margin are the rug edge being left, not obstacles
    exit_margin: float = 0.004  # [m]
    exit_window: float = 1.5    # [s] look-back for the floor drop
    exit_after_region: float = 15.0  # [s] only within this long after a rug region was alive
    exit_reach: float = 0.55    # [m] range from the robot centre where exit marks may be dropped
    exit_level_deg: float = 0.6  # > 0: block exit mode while the floor-plane pitch (v2: or roll) changed by more than this within exit_window
    exit_behind: bool = False   # exit marks must have the lower floor straight behind them (steep rows)
    exit_dwell: float = 0.0     # [s] > 0: exit mode only after the robot centre has been inside a rug region this long (not while climbing on)
    exit_v: int = 2             # 1 = the first version (the first replay numbers); 2 = after revision:
                                #     robust before/after drop, pitch AND roll level check, robot must have been on a rug recently, a mark
                                #     with lower floor seen between the robot and it is kept (an item just past the exit), and the latch
                                #     keeps each cell's own height allowance, own cell only, fixed ttl from first sight, invalidated by
                                #     higher evidence or by floor seen in front of it
    exit_on_recent: float = 4.0  # [s] v2: the robot centre was inside a rug region within this long
    exit_front_deg: float = 6.0  # [deg] v2: bearing half-width for the floor-in-front test (0 = test off)
    exit_robust: bool = True    # v2: before/after drop from percentiles (False: max of the window - now, as v1)
    exit_pct: float = 80.0      # v2 robust drop: this percentile of the floor heights older than exit_after_s ...
    exit_after_s: float = 0.0   # ... minus the median of the last exit_after_s (0 = the current fit)
    exit_min_before: int = 4    # samples needed in the "before" part
    exit_smooth: int = 3        # > 0: instead of the percentile, the max of a rolling median of this many consecutive floor heights
                                #     (a single transient high fit cannot trigger, the trigger lasts as long as v1's)
    exit_after_n: int = 2       # v2 with exit_after_s=0: "after" = the highest of the last n fits (one low fit cannot fake a drop)
    exit_protect: bool = True   # v2: while the exit trigger is on, a mark with lower floor seen in front of it is kept against EVERY
                                #     suppression (the rug region also reaches past a rug's far end)
    exit_trav_strict: bool = True  # v2: traversal = the whole robot past a region's near end (False: the on_rug test, from 20 cm before)
    exit_sticky: bool = True    # v2: a mark kept by floor-in-front stays kept for the ttl
    exit_roll: bool = True      # v2: the level check also covers roll
    exit_latch_nb: int = 0      # v2: latch neighbourhood (0 = own cell, 1 = 3x3 as v1)
    max_regions: int = 40       # newest kept (both triggers add one per frame; they also expire after region_ttl)
    col_depth: float = 0.10     # [m] SECOND trigger: low marks within one zone column (7.5 deg bearing bin) spanning this much range = raised
                                #     floor seen along the ray (measured: 8 mm cords <= 0.08 m, 5 mm rug 0.13-0.19, 8-10 mm rug ~0.30); 0 = off
    col_n: int = 3              # marks in that column
    col_gap: float = 0.08       # [m] a range gap larger than this inside a column splits it (floor between a cord and a rug)
    bump_h: float = 0.0         # [m] > 0: VETO a drop when the steep rows see a local bump at the mark: max height within bump_r at least this
    bump_r: float = 0.04        #     above the median of the steep returns 0.06-0.16 m around it (an object standing on the rug); 0 = off
    bump_k: float = 0.0         # > 0: bump threshold = max(bump_h, bump_k x robust spread (1.4826 MAD) of the surface behind the mark)
    bump_n: int = 1             # this many steep returns near the mark must stand above (1 = the single highest)
    bump_skip_cross: float = 0.0  # [m] > 0: no bump veto while the robot front is between 5 cm before and this far past a region's near end
    bump_bearing: float = 0.0   # [deg] > 0: the comparison surface must be within this bearing of the mark (straight behind it)
    level_margin: float = 0.006  # [m] > 0: inside a region only marks <= (the region's own mark level + this) are rug surface (two-surface idea:
                                #     an object standing above the rug still counts); 0 = off (every mark <= h_cap is rug surface)
    hold: bool = False          # RUG HOLD: while the robot centre is on a rug region (and not past a rug-end
                                #     line) the region stays alive and its far end follows the robot (centre + hold_ahead); when the steep rows
                                #     see LOWER floor ahead (>= hold_drop_n returns below the current fit by max(hold_drop, half the rug's mark
                                #     level)) a rug-END line is drawn there: nothing beyond it is rug surface, and the robot past it is off the rug.
                                #     Fixes the mid-rug stops: regions expired after region_ttl (8 s) and reached only region_depth past the edge.
    hold_ahead: float = 0.6     # [m]
    hold_drop: float = 0.004    # [m]
    hold_drop_n: int = 3
    hold_drop_max: float = 0.006  # [m] cap of that depth (texture inflates the regions' mark level)
    hold_x: tuple = (0.10, 1.0)  # [m] range ahead of the robot centre searched for the lower floor (base frame x)
    hold_y: float = 0.20        # [m] lateral half-width of that corridor
    hold_cut_ttl: float = 20.0  # [s] a rug-end line is forgotten after this
    bump_both: bool = False     # bump veto reference = the higher of the ring medians behind AND in front of the mark (at a rug's
                                #     far end the ring behind the mark is the lower floor, so the rug top itself read as a bump)
    hold_on: float = 0.05       # [m] hold acts only with the robot centre this far past near end + base radius (whole robot on the rug)
    edge_rr: bool = False       # RUG-END RE-REFERENCE (needs hold): at a rug's far end the floor fit switches to the
                                #     LOWER floor while the robot is still on the rug, so the rug's own last cm read 10-16 mm and stop it. A mark is
                                #     dropped only if ALL hold: the fit is now >= edge_drop below the remembered rug-top fit (seen on top within
                                #     edge_ttl, robot not past a rug-end line); the mark is < edge_cap above that rug-top plane; its memory cell
                                #     was FIRST seen closer than edge_first (base-frame range; real items are seen from 0.65-0.73 m); and no other
                                #     mark within edge_nb fails either test (an item's cluster protects its newly seen cells)
    edge_drop: float = 0.003    # [m]
    edge_cap: float = 0.008     # [m]
    edge_first: float = 0.45    # [m] (replay: rug-edge phantoms first seen 0.24-0.41, items 0.65-0.73)
    edge_nb: float = 0.08       # [m]
    edge_ttl: float = 3.0       # [s]
    edge_lone: int = 3          # a candidate with >= this many other marks (any state) within edge_lone_r is kept (phantoms: 0-2 in the
    edge_lone_r: float = 0.12   # [m]                                     whole forward corridor; flat sock: 8-20)
    edge_cut_back: float = 0.20  # [m] only marks at most this far BEFORE a rug-end line (no line = nothing dropped) ...
    edge_cut_past: float = 0.05  # [m] ... or this little past it (the line is the 3rd-nearest lower-floor return: it lands a few cm early)


def parse_spec(s) -> Optional[RugSpec]:
    if isinstance(s, RugSpec):
        return s
    s = (s or '').strip()
    if s.lower() in ('', '0', 'off', 'none', 'false'):
        return None
    if s.lower() in ('1', 'on', 'true', 'default'):
        return RugSpec()
    names = {f.name for f in fields(RugSpec)}
    kw = {}
    for part in s.split(','):
        k, _, v = part.partition('=')
        k = k.strip()
        if k not in names:
            raise ValueError(f'OOMWOO_RUG_PASS: unknown key {k!r}; known: {sorted(names)}')
        kw[k] = max(1, int(v)) if k == 'max_regions' else int(v) if k in ('n_min', 'max_regions', 'col_n', 'bump_n', 'exit_v', 'exit_latch_nb', 'exit_min_before', 'exit_smooth', 'exit_after_n', 'hold_drop_n', 'edge_lone') else (v.strip().lower() in ('1', 'true', 'on') if k in ('remeasure', 'keep_alive', 'exit_mode', 'exit_behind', 'exit_robust', 'exit_roll', 'exit_protect', 'exit_trav_strict', 'exit_sticky', 'hold', 'bump_both', 'edge_rr') else float(v))
    return RugSpec(**kw)


class RugPassMixin:
    def _rp_init(self, spec):
        self.rs_ = parse_spec(spec)
        self._rp_clear()

    def _gfar(self, g, rs):
        """along-distance of a region's far end (hold: grows with the robot while it is on the rug)."""
        return g[9] if (rs.hold and len(g) > 9) else g[6] + rs.region_depth

    def _past_cut(self, x, y):
        """True where the odom point(s) lie past any rug-end line."""
        x = np.asarray(x, float)
        out = np.zeros(x.shape, bool)
        for c in getattr(self, '_rp_cuts', []):
            out |= (x - c[0]) * c[2] + (np.asarray(y, float) - c[1]) * c[3] >= 0.0
        return bool(out) if out.ndim == 0 else out

    def _rp_hold_cut(self, rs, pose, on_rug, pts, fit_info, t):
        """hold: drop old rug-end lines; while on the rug, draw one where the steep rows see the lower floor ahead."""
        self._rp_cuts = [c for c in self._rp_cuts if t - c[4] <= rs.hold_cut_ttl]
        self.rug_info['cuts'] = len(self._rp_cuts)
        if not on_rug or pts is None or not fit_info.get('ok') or self._past_cut(pose[0], pose[1]):
            return
        lvl = float(np.median([g[8] for g in self._rregions])) if self._rregions else 0.0
        pb = pts[0]
        c, a, b = self.plane
        hs = pb[:, 2] - (c + a * pb[:, 0] + b * pb[:, 1])
        sel = (pb[:, 0] >= rs.hold_x[0]) & (pb[:, 0] <= rs.hold_x[1]) & (np.abs(pb[:, 1]) <= rs.hold_y) & (hs < -min(max(rs.hold_drop, 0.5 * lvl), rs.hold_drop_max))
        if sel.sum() < rs.hold_drop_n:
            return
        xs = np.sort(pb[sel, 0])[rs.hold_drop_n - 1]      # the n-th nearest lower-floor return: one stray low return cannot cut
        px, py, yaw = pose
        hx, hy = math.cos(yaw), math.sin(yaw)
        cx, cy = px + hx * xs, py + hy * xs
        cand, self._rp_cut_cand = getattr(self, '_rp_cut_cand', None), (cx, cy, t)
        if cand is None or t - cand[2] > 0.5 or math.hypot(cx - cand[0], cy - cand[1]) > 0.10:
            return                                       # needs the same end seen in two frames (one burst of low returns cannot cut)
        for c in self._rp_cuts:                          # at most ONE line ahead of the robot: move it nearer if this end is nearer, refresh it
            if (px - c[0]) * c[2] + (py - c[1]) * c[3] < 0:
                if (cx - c[0]) * c[2] + (cy - c[1]) * c[3] < 0:
                    c[0], c[1], c[2], c[3] = cx, cy, hx, hy
                c[4] = t
                return
        self._rp_cuts.append([cx, cy, hx, hy, t])
        self.rug_info['cut_new'] = round(float(xs), 3)

    def _rp_clear(self):
        self._rregions = []           # [ox, oy, hx, hy, a0, a1, s0, t]: origin, heading unit vector at creation, lateral extent, near end, time
        self._rp_pose = None
        self._rp_t = None
        self._rp_chist = []           # (t, plane c) history for the exit test
        self._rp_ahist = []           # (t, plane pitch slope) history: exit mode is blocked while the attitude changes (climbing on)
        self._rp_exit = {}            # odom 2 cm cell -> time (v1) / (first time, height allowance) (v2): the rug edge being left
        self._rp_on_t = -1e9          # last time the robot centre was inside a rug region
        self._rp_exit_rej = {}        # odom cell -> time: contradicted (higher evidence / floor in front): not latched again within ttl
        self._rp_cut_cand = None
        self._rp_cuts = []            # hold: rug-END lines [cx, cy, hx, hy, t] in odom: points with (p - c) . h >= 0 are past the rug's end
        self._rp_on_since = None      # time the robot centre entered a rug region (exit mode needs a dwell on the rug first)
        self._rp_last_region_t = -1e9
        self._rp_pts = None
        self._rp_top = None           # edge_rr: (t, plane c, a, b) of the last frame with the whole robot on the rug top
        self._rp_tops = []            # edge_rr: recent on-top fits (t, c, a, b)
        self._rp_sw = 0               # edge_rr: consecutive frames with the fit below the rug top
        self._rp_z = {}               # edge_rr: core memory cell key -> highest observed base-frame z
        self._rp_first = {}           # edge_rr: core memory cell key -> base-frame range at which it was first marked
        self.rug_info = {}

    def reset(self):
        super().reset()
        self._rp_clear()

    def process(self, *a, **k):
        res = super().process(*a, **k)
        # the core attaches sensor health AFTER _finish: a degraded sensor clears the rug state here
        if self.rs_ is not None and res.health is not None and res.health.get('status') == 'degraded':
            self._rp_clear()
        return res

    def _rp_exit_active(self, t):
        return bool(self._rp_exit) and any(t - (v[0] if isinstance(v, tuple) else v) <= 1.0 for v in self._rp_exit.values())

    def _update_memory(self, obs_live, floor_xy, pose, t):
        rs = self.rs_
        on = rs is not None and rs.edge_rr and pose is not None and len(obs_live) > 0
        if on:                                            # this frame's marks per core memory key (same mapping as core._update_memory)
            px, py, yaw = pose
            cy, sy = math.cos(yaw), math.sin(yaw)
            oo = np.column_stack([px + cy * obs_live[:, 0] - sy * obs_live[:, 1], py + sy * obs_live[:, 0] + cy * obs_live[:, 1]])
            ij = np.floor(oo / self.p.cell).astype(int).tolist()
            rr = np.hypot(obs_live[:, 0], obs_live[:, 1]).tolist()
            frame = {}
            for (i, j), r, bx, by, z in zip(ij, rr, obs_live[:, 0].tolist(), obs_live[:, 1].tolist(), obs_live[:, 2].tolist()):
                f = frame.get((i, j))
                frame[(i, j)] = (r, (z, bx, by)) if f is None else (max(f[0], r), max(f[1], (z, bx, by)))
        super()._update_memory(obs_live, floor_xy, pose, t)
        if not on:
            return
        for k, (r, zp) in frame.items():
            v = self.cells.get(k)
            if v is None:
                continue
            if v[3] == 1 and v[4] == t:                   # created (or re-created) in THIS update: farthest range it was marked from
                self._rp_first[k] = max(self._rp_first.get(k, 0.0), r)
            elif k not in self._rp_first:
                self._rp_first[k] = 1e9                   # existed before tracking began: unknown = treated as seen from far
            self._rp_z[k] = max(self._rp_z.get(k, (-1e9, 0.0, 0.0)), zp)   # highest OBSERVED (z, x, y) base frame, at observation time
        if len(self._rp_first) > 4 * max(1, len(self.cells)) + 64:      # prune by DISTANCE (not membership: a cleared item cell keeps its history)
            lim = (self.p.prune_range + 0.2) / self.p.cell
            ci, cj = px / self.p.cell, py / self.p.cell
            far = lambda k: math.hypot(k[0] - ci, k[1] - cj) > lim
            self._rp_first = {k: v for k, v in self._rp_first.items() if not far(k)}
            self._rp_z = {k: v for k, v in self._rp_z.items() if not far(k)}

    def _fit_floor(self, pb, el, rng):
        self._rp_pts = (pb, el, rng)
        return super()._fit_floor(pb, el, rng)

    def _finish(self, obs_live, floor_pts, pose, t, fit_info) -> Result:
        res = super()._finish(obs_live, floor_pts, pose, t, fit_info)
        rs = self.rs_
        pts, self._rp_pts = self._rp_pts, None
        self._rp_pts_last = pts
        if rs is None:
            return res
        prev_exit = bool((self.rug_info or {}).get('exit_trigger')) if hasattr(self, 'rug_info') else False
        self.rug_info = {'dropped': 0, 'regions': len(self._rregions)}
        if pose is not None and self._rp_pose is not None and math.hypot(pose[0] - self._rp_pose[0], pose[1] - self._rp_pose[1]) > self.p.jump_dist:
            self._rp_clear()
            self.rug_info = {'dropped': 0, 'regions': 0, 'reset': 'odom_jump'}
        if pose is not None:
            self._rp_pose = pose                      # a missing pose must not hide a later jump
        if self._rp_t is not None and t < self._rp_t - 0.5:
            self._rp_clear()                          # time went backwards: regions would be future-dated
            self.rug_info = {'dropped': 0, 'regions': 0, 'reset': 'time_back'}
        self._rp_t = t
        if res.health is not None and res.health.get('status') == 'degraded':
            self._rp_clear()
            return res
        if pose is None:
            return res
        if rs.exit_mode and rs.exit_v >= 2:
            self._rregions = [g for g in self._rregions if t - g[7] <= rs.region_ttl]
        on_rug = False
        on_top = False                            # hold: the WHOLE robot is past the region's near end (not climbing on; the fit is the rug top)
        if pose is not None and self._rregions:
            for g in self._rregions:              # is the robot centre inside a region (on the rug)?
                rx, ry = pose[0] - g[0], pose[1] - g[1]
                al, lat = rx * g[2] + ry * g[3], -rx * g[3] + ry * g[2]
                if g[6] - 0.20 <= al <= self._gfar(g, rs) and g[4] - rs.region_side <= lat <= g[5] + rs.region_side:
                    on_rug = True
                    if rs.keep_alive:
                        g[7] = t
                    if (rs.hold and al >= g[6] + self.p.base_radius + rs.hold_on and g[4] <= lat <= g[5] and fit_info.get('ok')
                            and not prev_exit and not self._past_cut(pose[0], pose[1])):
                        on_top = True
                        g[7] = t
                        if len(g) < 10:
                            g.append(g[6] + rs.region_depth)
                        g[9] = max(g[9], al + rs.hold_ahead)
        self.rug_info['on_rug'] = on_rug
        if on_rug and not (rs.exit_mode and rs.exit_v >= 2 and rs.exit_trav_strict):
            self._rp_on_t = t
        if rs.exit_mode and rs.exit_v >= 2 and rs.exit_trav_strict and pose is not None:      # exit traversal: the WHOLE robot past a region's near end
            for g in self._rregions:
                rx, ry = pose[0] - g[0], pose[1] - g[1]
                al, lat = rx * g[2] + ry * g[3], -rx * g[3] + ry * g[2]
                if g[6] + self.p.base_radius <= al <= self._gfar(g, rs) and g[4] - rs.region_side <= lat <= g[5] + rs.region_side:
                    self._rp_on_t = t
                    break
        if on_rug:
            if self._rp_on_since is None:
                self._rp_on_since = t
        elif self._rp_on_since is not None and t - self._rp_on_since > 0 and not self._rp_exit_active(t):
            self._rp_on_since = None
        if self._rregions:
            self._rp_last_region_t = t
        if rs.exit_mode and fit_info.get('ok'):          # floor-height history, every frame (also frames without marks)
            self._rp_chist.append((t, float(self.plane[0])))
            self._rp_ahist.append((t, float(self.plane[1]), float(self.plane[2])))
            self._rp_ahist = [e for e in self._rp_ahist if t - e[0] <= rs.exit_window]
            self._rp_chist = [(tt, cc) for tt, cc in self._rp_chist if t - tt <= rs.exit_window]
        self._rregions = [g for g in self._rregions if t - g[7] <= rs.region_ttl]
        if rs.hold:                                   # every frame, also without marks (a clean rug top has none)
            self._rp_hold_cut(rs, pose, on_top, pts, fit_info, t)
            self.rug_info['on_top'] = on_top
            if rs.edge_rr:                            # rug-top height = the MEDIAN of >= 8 on-top fits of the last edge_ttl (the fit switching to the
                if on_top and fit_info.get('ok'):         # lower floor happens while on_top is still true)
                    self._rp_tops.append((t, float(self.plane[0]), float(self.plane[1]), float(self.plane[2])))
                self._rp_tops = [e for e in self._rp_tops if t - e[0] <= rs.edge_ttl]
                self._rp_top = ((self._rp_tops[-1][0],) + tuple(float(np.median([e[q] for e in self._rp_tops])) for q in (1, 2, 3))
                                if len(self._rp_tops) >= 8 else None)
                below = self._rp_top is not None and fit_info.get('ok') and float(self.plane[0]) <= self._rp_top[1] - rs.edge_drop
                self._rp_sw = self._rp_sw + 1 if below else 0     # consecutive frames with the fit on a lower floor
        cells = res.cells
        if len(cells) == 0:
            return res
        px, py, yaw = pose
        cy, sy = math.cos(yaw), math.sin(yaw)
        x, y, hc = cells[:, 0], cells[:, 1], cells[:, 3]
        ox, oy = px + cy * x - sy * y, py + sy * x + cy * y
        low = np.nonzero((hc <= rs.h_cap) & (x > 0))[0]
        fresh = bool(fit_info.get('ok')) and len(obs_live) > 0      # regions open / renew only on a good fit with live evidence this frame
        if fresh and len(low) >= rs.n_min:
            lab = _bands(cells[low, :2], rs.link, rs.link_deg)
            for L in range(lab.max() + 1):
                idx = low[lab == L]
                if len(idx) < rs.n_min:
                    continue
                dep = float(np.percentile(x[idx], 95) - np.percentile(x[idx], 5))
                wid = float(np.ptp(y[idx]))
                if dep < rs.depth_min or wid < rs.width_min:
                    continue
                # raised floor: open / refresh a region in odom, frame = robot heading now
                s_near = float(x[idx].min())
                o = (px, py)
                self._rregions.append([o[0], o[1], cy, sy, float(y[idx].min()), float(y[idx].max()), s_near, t, float(np.percentile(hc[idx], 75))])
                self._rregions = self._rregions[-rs.max_regions:]
        if fresh and rs.col_depth > 0 and len(low) >= rs.col_n:
            th = np.degrees(np.arctan2(y[low], x[low]))
            rr = np.hypot(x[low], y[low])
            bins = np.round(th / 7.5)
            deep = np.zeros(len(low), bool)
            for b in np.unique(bins):
                j = np.nonzero(bins == b)[0]
                if len(j) < rs.col_n:
                    continue
                j = j[np.argsort(rr[j])]
                cut = np.nonzero(np.diff(rr[j]) > rs.col_gap)[0] + 1      # a strip of plain floor splits the column (cord in front of a rug)
                for seg in np.split(j, cut):
                    if len(seg) >= rs.col_n and float(rr[seg[-1]] - rr[seg[0]]) >= rs.col_depth:
                        deep[seg] = True
            if deep.any():
                idx = low[deep]
                self._rregions.append([px, py, cy, sy, float(y[idx].min()), float(y[idx].max()), float(x[idx].min()), t,
                                       float(np.percentile(hc[idx], 75))])
                self._rregions = self._rregions[-rs.max_regions:]
        if rs.hold:
            for g in self._rregions:
                if len(g) < 10:
                    g.append(g[6] + rs.region_depth)
        inreg = np.zeros(len(cells), bool)
        nre = 0
        if rs.remeasure and pts is not None and fit_info.get('ok'):
            pb, el, rng = pts
            sel = (el < rs.el_max) & (rng < rs.r_max)
            if sel.any():
                P = pb[sel]
                c, a, b = self.plane
                hs = P[:, 2] - (c + a * P[:, 0] + b * P[:, 1])
                for n in low:
                    d2 = (P[:, 0] - x[n]) ** 2 + (P[:, 1] - y[n]) ** 2
                    w = d2 <= rs.remeasure_r ** 2
                    if w.sum() >= 2 and float(hs[w].max()) < rs.remeasure_h:       # ALL nearby steep returns read floor (a median let one real high return be erased)
                        inreg[n] = True
                        nre += 1
        self.rug_info['remeasured'] = nre
        for g in self._rregions:
            rx, ry = ox - g[0], oy - g[1]
            along = rx * g[2] + ry * g[3]
            lat = -rx * g[3] + ry * g[2]
            ing = (along >= g[6] - rs.region_back) & (along <= self._gfar(g, rs)) & (lat >= g[4] - rs.region_side) & (lat <= g[5] + rs.region_side)
            if rs.level_margin > 0:
                ing &= hc <= g[8] + rs.level_margin
            inreg |= ing
        if rs.hold and self._rp_cuts:
            inreg &= ~self._past_cut(ox, oy)          # beyond a rug-end line nothing is rug surface
        drop = inreg & (hc <= rs.h_cap)
        if rs.rough_k > 0 and on_rug and pts is not None and fit_info.get('ok') and len(self._rregions):
            pb, el, rng = pts
            sel = (el < rs.el_max) & (rng < rs.r_max)
            if sel.sum() >= 8:
                P = pb[sel]
                c, a, b = self.plane
                hs = P[:, 2] - (c + a * P[:, 0] + b * P[:, 1])
                hs = hs[np.abs(hs) < 0.02]
                if len(hs) >= 8:
                    sig = 1.4826 * float(np.median(np.abs(hs - np.median(hs))))
                    self.rug_info['pile_sigma_mm'] = round(1000 * sig, 2)
                    geo = np.zeros(len(cells), bool)          # inside a region geometrically (any height)
                    for g in self._rregions:
                        rx, ry = ox - g[0], oy - g[1]
                        al, lat = rx * g[2] + ry * g[3], -rx * g[3] + ry * g[2]
                        geo |= (al >= g[6] - rs.region_back) & (al <= self._gfar(g, rs)) & (lat >= g[4] - rs.region_side) & (lat <= g[5] + rs.region_side)
                    drop |= geo & (hc <= min(rs.h_cap, rs.rough_k * sig))
        crossing = False
        if rs.bump_skip_cross > 0:                    # is the robot's own front crossing a region's edge right now? (floor and rug top mix)
            for g in self._rregions:
                fr = (px - g[0]) * g[2] + (py - g[1]) * g[3] + self.p.base_radius
                if g[6] - 0.05 <= fr <= g[6] + rs.bump_skip_cross:
                    crossing = True
                    break
        self.rug_info['crossing'] = crossing
        if rs.bump_h > 0 and not crossing and drop.any() and pts is not None and fit_info.get('ok'):
            pb, el, rng = pts
            sel = (el < rs.el_max) & (rng < rs.r_max)
            if sel.sum() >= 4:
                P = pb[sel]
                c, a, b = self.plane
                hs = P[:, 2] - (c + a * P[:, 0] + b * P[:, 1])
                nv = 0
                if rs.hold and self._rp_cuts:
                    pcut = self._past_cut(px + cy * P[:, 0] - sy * P[:, 1], py + sy * P[:, 0] + cy * P[:, 1])
                for n in np.nonzero(drop)[0]:
                    dd = np.hypot(P[:, 0] - x[n], P[:, 1] - y[n])
                    behind = np.hypot(P[:, 0], P[:, 1]) >= math.hypot(x[n], y[n]) + 0.03      # the surface the mark stands on, not the floor in front
                    if rs.bump_bearing > 0:                   # ... straight behind it (a slanted edge has plain floor beside it)
                        dth = np.abs(np.degrees(np.arctan2(P[:, 1], P[:, 0]) - math.atan2(y[n], x[n])))
                        behind &= dth <= rs.bump_bearing
                    near, ring = dd <= rs.bump_r, (dd >= 0.06) & (dd <= 0.16) & behind
                    keep_sparse, ref = False, float('nan')
                    if rs.hold and self._rp_cuts:             # past a rug-end line the ring would compare with the lower floor
                        n_all = int(ring.sum())
                        ring &= ~pcut
                        keep_sparse = int(ring.sum()) < 3 and n_all >= 3 and near.sum() >= rs.bump_n   # too little rug top left: KEEP the mark
                    ref2 = None
                    if rs.bump_both:                          # also the surface IN FRONT of the mark; the higher median is the reference
                        front = np.hypot(P[:, 0], P[:, 1]) <= math.hypot(x[n], y[n]) - 0.03   # (at a rug's far end "behind" is the lower floor)
                        if rs.bump_bearing > 0:
                            front &= dth <= rs.bump_bearing
                        ringf = (dd >= 0.06) & (dd <= 0.16) & front
                        if ringf.sum() >= 3:
                            ref2 = float(np.median(hs[ringf]))
                    if near.sum() >= rs.bump_n and ring.sum() >= 3:      # the front ring may only RAISE the reference, never start a veto
                        refs = ([float(np.median(hs[ring]))] if ring.sum() >= 3 else []) + ([ref2] if ref2 is not None else [])
                        ref = max(refs)
                        thr = rs.bump_h
                        if rs.bump_k > 0:                     # local noise: a bumpy surface (pile tufts) needs a bigger bump
                            thr = max(thr, rs.bump_k * 1.4826 * float(np.median(np.abs(hs[ring] - ref))))
                        veto = float(np.sort(hs[near])[-rs.bump_n]) >= ref + thr
                    else:
                        veto = False
                    if keep_sparse:
                        veto = True
                    if veto:
                        drop[n] = False
                        nv += 1
                        self.rug_info.setdefault('veto_dbg', []).append((round(float(x[n]), 3), round(float(y[n]), 3), round(1000 * ref, 1),
                                                                         round(1000 * float(np.sort(hs[near])[-rs.bump_n]), 1), round(1000 * float(hc[n]), 1),
                                                                         None if ref2 is None else round(1000 * ref2, 1), int(ring.sum())))
                self.rug_info['vetoed'] = nv
        self.rug_info.update(dropped=int(drop.sum()), regions=len(self._rregions))
        # rug EXIT (after the bump veto: the edge being left is not an object standing on the rug)
        exitdrop = np.zeros(len(cells), bool)
        prot = np.zeros(len(cells), bool)              # edge_rr must not undo these protections
        if rs.exit_mode and rs.exit_v >= 2:
            exitdrop, keep = self._rp_exit_v2(rs, cells, x, y, hc, ox, oy, pts, fit_info, t)
            prot |= keep
            if rs.exit_protect and keep.any():
                self.rug_info['exit_protected'] = int((drop & keep).sum())
                drop &= ~keep
        else:
            if rs.exit_mode and fit_info.get('ok') and self._rp_chist:
                dz = max(cc for _, cc in self._rp_chist) - float(self.plane[0])       # c went down = the floor ahead is lower
                self.rug_info['exit_drop_mm'] = round(1000 * dz, 1)
                pa = [e[1] for e in self._rp_ahist]
                level_ok = rs.exit_level_deg <= 0 or (len(pa) >= 2 and math.degrees(math.atan(max(pa)) - math.atan(min(pa))) <= rs.exit_level_deg)
                self.rug_info['exit_level_ok'] = level_ok
                dwell_ok = level_ok and (rs.exit_dwell <= 0 or (self._rp_on_since is not None and t - self._rp_on_since >= rs.exit_dwell))
                if 0.003 <= dz <= 0.016 and t - self._rp_last_region_t <= rs.exit_after_region and dwell_ok:
                    ex = (hc <= min(rs.h_cap, dz + rs.exit_margin)) & (np.hypot(x, y) <= rs.exit_reach) & (x > 0)
                    if rs.exit_behind and ex.any():       # the edge being left has the LOWER floor straight behind it; an item on the rug has rug behind it
                        ok_b = np.zeros(len(cells), bool)
                        if pts is not None:
                            pb_, el_, rng_ = pts
                            sel_ = (el_ < rs.el_max) & (rng_ < rs.r_max)
                            P_ = pb_[sel_]
                            c_, a_, b_ = self.plane
                            hs_ = P_[:, 2] - (c_ + a_ * P_[:, 0] + b_ * P_[:, 1])
                            rP = np.hypot(P_[:, 0], P_[:, 1])
                            thP = np.arctan2(P_[:, 1], P_[:, 0])
                            for n in np.nonzero(ex)[0]:
                                rn, tn = math.hypot(x[n], y[n]), math.atan2(y[n], x[n])
                                w = (rP >= rn + 0.03) & (rP <= rn + 0.20) & (np.abs(np.degrees(thP - tn)) <= 12.0)
                                ok_b[n] = w.sum() >= 2 and float(np.median(hs_[w])) <= dz / 2
                        ex &= ok_b
                    self.rug_info['exit_dropped'] = int(ex.sum())
                    exitdrop |= ex
                    ks = np.floor(np.column_stack([ox[ex], oy[ex]]) / 0.02).astype(int)
                    for kx, ky in ks.tolist():
                        self._rp_exit[(kx, ky)] = t
            if rs.exit_mode and self._rp_exit:          # exit marks stay exit marks while the core memory keeps them (ttl)
                self._rp_exit = {k: v for k, v in self._rp_exit.items() if t - v <= self.p.ttl}
                kk = np.floor(np.column_stack([ox, oy]) / 0.02).astype(int)
                lat_ex = np.array([any((a + i, b + j) in self._rp_exit for i in (-1, 0, 1) for j in (-1, 0, 1)) for a, b in kk.tolist()])
                exitdrop |= lat_ex & (hc <= rs.h_cap)
        drop |= exitdrop
        if rs.edge_rr and rs.hold:
            drop |= self._rp_edge_rr(rs, cells, x, y, ox, oy, pose, fit_info, t, drop, prot)
        if not drop.any():
            return res
        cells = cells[~drop]
        return Result(res.floor, res.obstacle_live, res.floor_pts, cells, self._nearest(cells), n_points=res.n_points, health=res.health)

    def _rp_edge_rr(self, rs, cells, x, y, ox, oy, pose, fit_info, t, already=None, prot=None):
        """edge_rr: the rug's own last cm, measured against the lower floor beyond it (see RugSpec.edge_rr).  Returns cells to drop."""
        n = len(cells)
        out = np.zeros(n, bool)
        top = self._rp_top
        if top is None or t - top[0] > rs.edge_ttl or not fit_info.get('ok') or self._past_cut(pose[0], pose[1]):
            return out
        if float(self.plane[0]) > top[1] - rs.edge_drop or self._rp_sw < 2:
            return out                                   # the fit has not (for 2 frames) switched to a lower floor
        ks = np.floor(np.column_stack([ox, oy]) / self.p.cell).astype(int).tolist()
        first = np.array([self._rp_first.get((a, b), 1e9) for a, b in ks])
        zo = [self._rp_z.get((a, b)) for a, b in ks]
        # OBSERVED height above the remembered rug-top PLANE (c, a, b) at the point where it was observed (unknown = tall)
        htop = np.array([1e9 if q is None else q[0] - (top[1] + top[2] * q[1] + top[3] * q[2]) for q in zo])
        cand = (x > 0) & (htop < rs.edge_cap) & (first < rs.edge_first) & (cells[:, 3] <= rs.h_cap)
        if not self._rp_cuts:
            return out                                     # no rug-end line: not at a rug's end
        dcut = np.full(n, np.inf)                          # signed distance BEFORE the nearest line (negative = past it)
        for c in self._rp_cuts:                            # the nearest line (by |distance|) decides
            d = -((ox - c[0]) * c[2] + (oy - c[1]) * c[3])
            dcut = np.where(np.abs(d) < np.abs(dcut), d, dcut)
        cand &= (dcut <= rs.edge_cut_back) & (dcut >= -rs.edge_cut_past)
        if prot is not None:
            cand &= ~prot                                  # exit v2 kept it (lower floor in front / sticky rejection)
        pts = getattr(self, '_rp_pts_last', None)
        if cand.any() and pts is not None:                 # own floor-in-front test: lower floor seen between the robot and the mark = an
            pb, el, rng = pts                              # item just past the end (exit v2's keep is missing on its first frames)
            sel = (el < rs.el_max) & (rng < rs.r_max)
            P = pb[sel]
            hsP = P[:, 2] - (top[1] + top[2] * P[:, 0] + top[3] * P[:, 1])
            drop_m = top[1] - float(self.plane[0])
            rP, thP = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
            for i in np.nonzero(cand)[0]:
                ri, ti = math.hypot(x[i], y[i]), math.atan2(y[i], x[i])
                w = (rP <= ri - 0.01) & (np.abs(np.degrees(thP - ti)) <= max(rs.exit_front_deg, 6.0)) & (hsP < -0.5 * drop_m)
                if int(w.sum()) >= 2:
                    cand[i] = False
        if not cand.any():
            return out
        firm = ~cand                                       # tall or far-seen marks protect their neighbours; one an earlier rule dropped
        if already is not None:                            # still counts when it was seen from far (an item's own cells)
            firm &= ~already | (first >= rs.edge_first) | (htop >= rs.edge_cap)   # tall stays firm too
        cnt = ~already | (first >= rs.edge_first) | (htop >= rs.edge_cap) if already is not None else np.ones(n, bool)
        # cluster count: marks still standing, or seen from far, or tall (NOT the rug-edge marks an earlier rule already dropped);
        # PAST a rug-end line every mark counts (no earlier suppression is evidence of rug there)
        for i in np.nonzero(cand)[0]:
            r2 = (x - x[i]) ** 2 + (y - y[i]) ** 2
            r2[i] = np.inf
            ci = cnt if dcut[i] >= 0 else np.ones(n, bool)
            out[i] = not (firm & (r2 <= rs.edge_nb ** 2)).any() and int((ci & (r2 <= rs.edge_lone_r ** 2)).sum()) < rs.edge_lone   # alone only
        self.rug_info['edge_rr'] = int(out.sum())
        return out

    def _rp_exit_v2(self, rs, cells, x, y, hc, ox, oy, pts, fit_info, t):
        """Rug EXIT, v2.  Returns the cells to drop."""
        n = len(cells)
        exitdrop = np.zeros(n, bool)
        info = self.rug_info
        info.update(exit_direct=0, exit_latched=0, exit_kept_front=0, exit_unlatched=0)
        rn_all = np.hypot(x, y)
        tn_all = np.arctan2(y, x)
        # lower floor seen in front of a mark (steep + all rows, relative to the CURRENT plane): needs a plane drop to define "lower"
        fP = None
        if pts is not None and fit_info.get('ok'):
            pb, el, rng = pts
            sel = rng < rs.r_max
            if sel.any():
                P = pb[sel]
                c, a, b = self.plane
                hs = P[:, 2] - (c + a * P[:, 0] + b * P[:, 1])
                fP = (np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0]), hs)

        def floor_in_front(k, zcut):
            if fP is None or rs.exit_front_deg <= 0:
                return False
            rP, thP, hs = fP
            dth = np.abs(np.degrees(np.angle(np.exp(1j * (thP - tn_all[k])))))
            w = (rP >= 0.10) & (rP <= rn_all[k] - 0.02) & (dth <= rs.exit_front_deg) & (hs <= zcut)
            return int(w.sum()) >= 2

        dz = None
        if fit_info.get('ok') and self._rp_chist and not rs.exit_robust:
            dz = max(cc for _, cc in self._rp_chist) - float(self.plane[0])
            info['exit_drop_mm'] = round(1000 * dz, 1)
        elif fit_info.get('ok') and len(self._rp_chist) >= 2:
            before = [cc for tt, cc in self._rp_chist if t - tt >= max(rs.exit_after_s, 1e-6)]
            after = [cc for tt, cc in self._rp_chist if t - tt < rs.exit_after_s]
            confirm = None
            if not after:                     # trigger needs the last n fits all low; the allowance uses the current fit
                after = [self._rp_chist[-1][1]]
                confirm = max(cc for _, cc in self._rp_chist[-max(1, rs.exit_after_n):])
            if rs.exit_smooth > 0 and len(before) >= rs.exit_smooth:
                k = rs.exit_smooth
                ref = max(float(np.median(before[i:i + k])) for i in range(len(before) - k + 1))
                dz = ref - float(np.median(after))
                info['exit_drop_mm'] = round(1000 * dz, 1)
                if confirm is not None and ref - confirm < 0.003:
                    dz = None                 # not confirmed by the previous fit: maybe a single low fit
            elif len(before) >= rs.exit_min_before and after:
                ref = float(np.percentile(before, rs.exit_pct))
                dz = ref - float(np.median(after))     # robust: one transient high fit cannot trigger
                info['exit_drop_mm'] = round(1000 * dz, 1)
                if confirm is not None and ref - confirm < 0.003:
                    dz = None
        level_ok = rs.exit_level_deg <= 0
        if not level_ok and len(self._rp_ahist) >= 2:
            pa = np.degrees(np.arctan([e[1] for e in self._rp_ahist]))
            pr = np.degrees(np.arctan([e[2] for e in self._rp_ahist]))
            level_ok = (float(np.ptp(pa)) <= rs.exit_level_deg and (not rs.exit_roll or float(np.ptp(pr)) <= rs.exit_level_deg))
        info['exit_level_ok'] = level_ok
        trav_ok = (rs.exit_on_recent <= 0 or t - self._rp_on_t <= rs.exit_on_recent) and (rs.exit_dwell <= 0 or (self._rp_on_since is not None and t - self._rp_on_since >= rs.exit_dwell))
        info['exit_trav_ok'] = trav_ok
        keep = np.zeros(n, bool)
        self._rp_exit = {k: v for k, v in self._rp_exit.items() if t - v[0] <= self.p.ttl}
        self._rp_exit_rej = {k: v for k, v in self._rp_exit_rej.items() if t - v <= self.p.ttl}
        keys = [(int(math.floor(ox[k] / 0.02)), int(math.floor(oy[k] / 0.02))) for k in range(n)]
        trig = (dz is not None and 0.003 <= dz <= 0.016 and level_ok and trav_ok and t - self._rp_last_region_t <= rs.exit_after_region)
        info['exit_trigger'] = bool(trig)
        zc = dz / 2 if trig else 0.004

        def reject(k):
            if self._rp_exit.pop(keys[k], None) is not None:
                info['exit_unlatched'] += 1
            self._rp_exit_rej.setdefault(keys[k], t)

        if trig:
            allow = min(rs.h_cap, dz + rs.exit_margin)
            for k in np.nonzero((rn_all <= rs.exit_reach) & (x > 0) & (hc <= rs.h_cap))[0]:
                if floor_in_front(k, zc):              # the lower floor is already seen between the robot and this mark: past the exit
                    keep[k] = True
                    if hc[k] <= allow:
                        info['exit_kept_front'] += 1
                    if rs.exit_sticky:
                        reject(k)                      # sticky: stays an object for the ttl (sparse rows may miss the strip next frame)
                    elif keys[k] in self._rp_exit:
                        self._rp_exit.pop(keys[k])
                    continue
                if keys[k] in self._rp_exit_rej:
                    keep[k] = True
                    continue
                if hc[k] > allow:
                    continue
                v = self._rp_exit.get(keys[k])
                if v is not None and hc[k] > v[1]:     # higher than the allowance it was latched with: contradicted
                    reject(k)
                    continue
                exitdrop[k] = True
                if v is None:                         # ttl runs from FIRST identification; the allowance is kept per cell
                    self._rp_exit[keys[k]] = (t, allow)
            info['exit_direct'] = int(exitdrop.sum())
        if self._rp_exit and fit_info.get('ok'):       # the latch only acts on a good fit
            for k in range(n):
                if exitdrop[k] or keep[k]:
                    continue
                key = keys[k]
                v = self._rp_exit.get(key)
                if v is None and rs.exit_latch_nb > 0 and key not in self._rp_exit_rej:
                    nb = [self._rp_exit[(key[0] + i, key[1] + j)] for i in range(-rs.exit_latch_nb, rs.exit_latch_nb + 1)
                          for j in range(-rs.exit_latch_nb, rs.exit_latch_nb + 1) if (key[0] + i, key[1] + j) in self._rp_exit]
                    v = max(nb, key=lambda e: e[1]) if nb else None
                    if v is not None and hc[k] <= v[1] and not floor_in_front(k, zc) and rn_all[k] <= rs.exit_reach:
                        exitdrop[k] = True
                        info['exit_latched'] += 1
                    continue
                if v is None:
                    continue
                if hc[k] > v[1] or floor_in_front(k, zc):       # higher evidence, or floor now seen in front: not the rug edge after all
                    reject(k)
                    keep[k] = floor_in_front(k, zc)
                    continue
                if rn_all[k] > rs.exit_reach:
                    continue
                exitdrop[k] = True
                info['exit_latched'] += 1
        if self._rp_exit_rej:                          # contradicted cells stay objects for the ttl, also against the rug-region rule
            keep |= np.array([kk in self._rp_exit_rej for kk in keys]) & ~exitdrop
        info['exit_dropped'] = int(exitdrop.sum())
        return exitdrop, keep

class RugPassDetector(RugPassMixin, NearFieldDetector):
    def __init__(self, params=None, T_base_sensor=None, zone_model=None, rug=None):
        super().__init__(params, T_base_sensor, zone_model)
        self._rp_init(rug)


def make_rug_class(base):
    """RugPass on top of another detector class: X(*args, rug=<spec>, **base_kwargs)."""
    def __init__(self, *a, rug=None, **k):
        base.__init__(self, *a, **k)
        self._rp_init(rug)
    return type('RugPass' + base.__name__, (RugPassMixin, base), {'__init__': __init__})
