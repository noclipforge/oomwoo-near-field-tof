# Copyright 2026 OOMWOO contributors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ZONE-SPACE obstacle detector for one 8x8 VL53L7CX on the floor.  EXPERIMENTAL, standalone, replay-only (not wired into node.py).
Profiles named rNN are successive design iterations; rc1 is the release candidate.

Why: the plane-fit + world-grid detector needed four patches (flicker_gate, floor_hold,
zone_aware, rug_pass) to fix problems the fit and the memory create.  The fix is a detector that judges every floor
zone on its own against a stored per-mount depth table: its errors are explicit (table, attitude, noise) and it cannot "swallow" a
wide low object into the floor.  This module is that design; it does not touch core.py, Params or any pinned profile.

Per frame, for each FLOOR zone (sensor column = zone % 8 <= 2 on the pins-up mount; col 0 = lowest ring):
 1. expected floor depth Ze from the per-mount table (perpendicular depth, mm, captured once on level floor), corrected for the
    current attitude and height change with an inverse-depth plane model:
        1/Ze = (1/Ztable) * H/(H+dH) - sin(pitch)/H - sin(roll)*tan(az)/H
    pitch > 0 = nose UP relative to the calibration pose (floor reads farther); roll > 0 = floor reads farther at rows with az > 0.
    Small-angle model: against exact ray/plane geometry it is within 0.3 mm of height up to 5 deg (test).  Body pitch about the
    wheels also lifts the sensor: pivot_x*sin(pitch) is added to dH.  The +-30 deg yawed sensors need body attitude rotated into each
    sensor frame (not done here).
 2. height of the return above the floor  h = H * (1 - Z/Ze) - offset[ring]  (slot 0, statuses in `statuses`, default 5/9/12).
 3. HOT if h >= max(T0, k * sigma(Ze)), sigma = height-noise model (piecewise linear in Ze, from empty-floor data).
 4. TWO-TARGET rule: if the zone reports a 2nd target (slot 1, accepted status) at or behind the expected floor (Z1 >= Ze - tol2),
    slot 0 is likely near-row crosstalk on a grazing ray (bench data).  mode 'persist': a hot run that contains ANY two-target
    frame needs n2 frames instead of n (slot 1 is stale when nt < 2, so the flag must stick for the run);
    'drop': it is not hot; 'off': ignored.
 5. PERSISTENCE on timestamps: a zone CONFIRMS after n consecutive hot frames (n2 if the run holds a two-target frame) and stays
    confirmed until its hot run ends; the run restarts on a gap > `gap` s, a clock rewind/repeat, or (only if the caller passes board
    frame ids) a skipped frame id.  Evidence never accumulates across zones or in a map.
 6. STOP = any confirmed zone (evidence), or the LATCH, or state != 'ok' ('warming', 'refused', 'unknown'; see the class doc).
Supporting parts (default settings in DEFAULTS):
 - COLD START: over the first `cold_s` seconds, the median height per ring (over zones and frames) must lie within -cold_tol_low..+cold_tol mm,
   otherwise state 'refused' (the table does not match this floor/pose: do not drive).  Re-checked on a sliding window, so it clears
   once the floor agrees again (e.g. the obstruction was removed or the robot turned away).  Evidence still works while warming up.
   An object in view at power-on (a crosswise sock or mat fills a ring) also gives 'refused': safe, but needs the re-check to recover.
 - SLOW OFFSET (off unless offset_max > 0): per-ring height offset, EMA of the ring median, updated ONLY while the caller says the
   robot is moving and no zone is hot, frozen otherwise, clipped to +-offset_max mm.  Absorbs carpet-pile height, not objects.
 - LATCH (on when a pose is given): confirmed zones are projected into the odometry frame; the stop is held while any latched point is
   inside the forward corridor (x in [0, latch_reach] m ahead of base_link, |y| <= latch_half_w m), i.e. through the sensor's near
   blind range, or while it is within footprint_r + latch_margin of base_link (it overlaps the robot), until the robot turns or
   backs away, or latch_ttl s pass.  A pose fault holds the latch (never clears it).  Memory only HOLDS a stop; it never builds evidence.
ROUND 35 OPTIONS (all off in DEFAULTS, so 'on' is exactly the round-34 detector; the 'r35' profile turns them on):
 - FAR-RING TILT SHARE far_gain: on the bench tilt checks the far ring moved only ~70 % as much as the plane model says (the near
   and mid rings follow it).  The pitch/roll part of the correction is multiplied by far_gain in the far ring.  Measured on
   early bench data only; a shim sweep should replace it.  Height changes (dH) are not scaled.
 - FLOOR TILT GAUGE gauge=1: the near + mid rings measure the tilt themselves.  Per frame a robust least-squares fit of
   1/Z - 1/Zref = u0 + u1*tan(az) over the near+mid floor zones (status 5/9, one 3-MAD trim pass, >= gauge_min zones; Zref = the
   table adjusted for the known height change dH) gives pitch = asin(-u0*H), roll = asin(-u1*H).  It is smoothed (EMA gauge_a)
   and a fit is used only if (a) no floor zone reads >= gauge_freeze mm (for the very first fit only the near + mid rings must be
   quiet), (b) it is within +-gauge_max deg, and (c) the FAR ring, corrected with it, still reads as floor (median within
   +-gauge_far_tol mm over >= gauge_far_min valid zones).  (c) is the independent check: the fit never uses the far ring, a real
   tilt moves it too, an object rising slowly in the near/mid rings does not (without (c) a slow ramp to 11 mm was
   learned as tilt and never alarmed).  It still lets the gauge absorb about 2 mm of a slowly rising near/mid object.  It starts
   from the stored table.  The far ring gets far_gain of the correction.  A quiet fit beyond +-gauge_max deg for blind_s s makes
   the state 'unknown'; a non-quiet one (taken before the residual gate) only sets Result.tilt_caution (a slow-down).  Both timers
   need such fits to keep coming.
   IMU in gauge mode: by default (imu_delta=0) the IMU only CROSS-CHECKS: every frame with a fit, (gauge + IMU change since the
   gauge's smoothed IMU reference) is compared with that frame's fit; more than xtol deg apart for xtol_s s sets Result.att_fault
   and, if xstop=1, the state is 'unknown' (stop).  A constant IMU bias cancels.  imu_delta=1 also adds the IMU change to the
   correction (carries fast pitching while the gauge is frozen) -- untested on real IMU data, and an IMU step below xtol then
   lowers obstacle heights without a fault, so it is off in the r35 profile.
 - SIGMA GATE sig_gate: far-ring slot-0 readings whose sensor sigma (mm) exceeds sig_gate are treated as missing (the false far-ring
   spikes carry high sigma; real objects low).  Needs `sigma` passed to process().  In r35 it is kept WITH the n2 rule (without
   it, the fast confirm and the caution level fire on crosstalk: 2 false stops).  Caveat: a gated zone is
   blind -- on bench data the gate leaves a median of 3 of 8 far zones -- hence ring_min below.
 - GATE HOLD gate_hold_s / gate_conf_hold_s: a gated reading holds an unconfirmed zone's run only gate_hold_s after its last
   ungated reading (r35: 0.3 s), a confirmed zone's state only gate_conf_hold_s (r35: 1 s); gated readings never add latch points.
   So a real far-ring object whose readings all turn gated loses its far-ring stop after 1 s (it is seen again in the mid ring).
 - RING COVERAGE ring_min: a floor ring with fewer than ring_min valid zones for blind_s s sets Result.caution (and ring_blind):
   missing returns (a black object, the sigma gate, glare) are not evidence of clear floor.
 - CAUTION (slow-down) caution_T: the mean height of caution_w neighbouring zones of one ring over the last caution_nf frames
   (>= 2/3 of the readings valid) >= caution_T mm sets Result.caution.  It is a SPEED REDUCTION only: it never stops the robot and
   never overrides a stop.  Result.slow = caution or stop.
 - FAST CONFIRM fast_T: two neighbouring zones of one ring that are both hot, both >= fast_T mm and neither showing the two-target
   signature in its current hot run, in the SAME frame, confirm at once (no n-frame wait).  Such a zone is not latched until the
   n-frame rule also confirms it.  NOT in the r35 profile (only in 'r35fast'): on bench data an empty-floor pair read
   16.5 / 13.8 mm, 0.2 mm short of a false stop, and while driving it gains at most n-1 frames.
ROUND 36 OPTIONS (self-calibration for any mount; all off in DEFAULTS, so 'on' and 'r35' are unchanged -- the
replay test pins them bit-identical to the earlier release; the 'r36' profile = r35 + these; pass calib=selfcal.calibrate(...)):
 - MEASURED NOISE meas_noise=1: threshold = max(T0, k*sigma_model(Ze), k*calib noise_sd): measured noise may only RAISE it.
 - NOISE MODEL EXTRAPOLATION sig_extrap=1: beyond the last knot (320 mm) sigma grows with the last segment's slope (no silent clamp).
 - PER-ZONE SIGMA GATE sig_rel>0: a far-ring reading is gated if sigma > max(sig_gate, sig_rel * calib sigma q90 of that zone)
   (one sensor on bench data: far-row sigma 14-22 mm with 1.7-5.5 mm height noise; the fixed 11 mm gate blinded it).
 - COVERAGE -> SPEED speed=1: a zone covers only if valid now AND its threshold <= see_mm (it can still see the 10-15 mm
   flat sock).  A ring with fewer than ring_min covering zones for blind_s s lacks coverage: Result.speed_scale = spd_far (0.5) if
   the far ring lacks it, spd_mid (0.3) if the mid or near ring does, state 'unknown' if near AND mid do.  It replaces the
   ring_blind caution (ring_blind is still reported).  Lost sensitivity becomes lost coverage = slower, never silently blind.
   Result.lookahead_mm = table depth of the farthest covering ring.  'service' makes the state 'unknown' (Result.needs_service).
   ROUND-36 FIXES (design rule: Phase 1 is only the EYES -- the detector reports, the planner decides
   the speed): speed_scale is ADVISORY only, drops only for a ring that could see at calibration and lost it, and is never capped
   by a 'degraded' (tilted / pointed-up) mount.  Reported instead: Result.confidence ('calibrated' | 'provisional' (still views,
   a provisional update, a central block or lane without a trusted reference, height fit at its bound) | 'mount_moved' (=
   recal_needed) | 'needs_service'), cov_see (64, can see see_mm now), cov_holes ((zone, ring, lane, reason) for every floor
   zone that cannot: 'no_ref' / 'gated' / 'no_return' / 'noisy' / 'estimated_ref'), cov_rings / cov_lanes (seeing zones per ring / per azimuth
   lane), lookahead_ring / lookahead_mm (depth along the sensor axis) / lookahead_floor_mm (ground distance from the sensor).
   cov_caution=1: a ring or a LANE (near or mid zone of one azimuth row) that could see at calibration and cannot for blind_s s
   sets Result.caution (so Result.slow shows it); a ring that never could only shortens the look-ahead.  Zones whose reference is
   a plane estimate (selfcal ref_src 'plane') are judged with their threshold raised by ref_unc and never feed the tilt gauge,
   the cold start or the height checks.  Mount moves (recal_needed + caution): a tilt beyond gauge_max, a refused start, an even
   near+mid height shift either way (hshift_mm raised / hshift_low_mm lower), or a moved floor plane while the gauge takes no fit
   (plane_s).  calib.H (nominal) is the detector's height.  export_calib() persists folds.
 - FOLD-IN fold=1 (needs pose): after fold_m m of forward odometry and fold_s s with the gauge stable (within fold_stab deg, fits
   still being accepted), nothing hot, no caution, state 'ok', the gauge's pitch/roll (<= fold_max deg per axis per fold) moves into
   the table's plane and the gauge re-centres, so a slowly drifting mount is followed beyond +-gauge_max.  Heights are continuous
   across a fold; per-zone residuals never fold.  Result.fold_deg = total since the calibration (persist it, fold_state());
   beyond fold_total_warn -> Result.recal_suggest (keep working).  Result.recal_needed: a tilt beyond gauge_max ('unknown'), a
   refused start, or (hshift_mm) the near and mid rings both reading evenly raised (the sensor sank: a taped mount
   sagged ~5 mm by itself; the gauge follows pitch/roll only) -- the caller may run a turn-in-place calibration (report only).
ROUND 37 OPTION matsock=1 (off in DEFAULTS and in 'r36'; PROFILES['r37'] = r36 + it; the mat-vs-sock design rule): a POST-PROCESS of r36's heights and confirmed zones -- r36's own state (runs, gauge, fold, cold start, timers)
is never touched, so every r36 field keeps its r36 value except evidence / confirmed / stop / slow and the latch points (below).
Per sensor, near + mid rings, per lane, heights relative to the accepted floor level (see _matsock):
   obstacle  near zone >= ms_raise and its mid zone > ms_beyond lower (floor beyond) in 2 adjacent lanes for ms_nobs frames, or a
             near zone raised without a plateau for ms_resolve_s (backstop), or near/mid coverage lost while raised;
   mat       both rings at one level ms_lvl_min..ms_lvl_max from the floor, flat across lanes, for ms_nplat frames: the level becomes
             the floor (one level per ring: a sock in one lane is never learned; a negative level steps back off);
   raised    a near/mid zone >= ms_raise, or r36 evidence the plateau does not explain (unclassified: the planner creeps);
   clear     otherwise.
Result.floor_state / floor_why / floor_lanes / plateau_mm (near, mid) / mat_explained (64: r36-confirmed zones the plateau explains,
height above the plateau < r36's own threshold) / r36_evidence / mat_explains_shift (r36's even-height-shift flag, explained by an
accepted mat; r36's recal_needed itself is unchanged).  evidence = r36 confirmed zones NOT explained by the plateau, or the rule's
obstacle; explained zones never latch, and an accepted plateau drops the latch points of its raised episode that it explains.
The rule REPORTS; it never sets a speed.  Planner contract: clear/mat go, raised creep, obstacle stop.  Known: r36 evidence at a
mat edge (8-10 in) still sets stop until the plateau is accepted (~2 s later at hand-push speed): (the 'stuck' case).
Not handled here (by design or open): upper zones (cols >= 3, echo band), two-sensor fusion, the sensor's left/right convention
(the latch is symmetric).
ROUND 38 OPTION contract=1 (off in DEFAULTS and in 'r37'; PROFILES['r38'] = r37 + it): the
REPORTING CONTRACT.  We are only the eyes: the detector reports, the planner decides motion.  Per sensor (combine() = robot level):
   hazard       CLEAR / RAISED / OBSTACLE (hazard_why).    floor_class  floor / mat (floor_level_mm) / unknown.
   health       ok / warming / refused / unknown / uncalibrated (no calib) / needs_service / window_obstructed (/ stale, in
                combine()) -> anything but ok is FAULT (whether FAULT means stop is the planner's call).
   level        OBSTACLE > FAULT > RAISED > MAT / CLEAR (the one-word summary; combine() takes the worst of the sensors).
   raised_dist_mm / obstacle_dist_mm  conservative (nearest) distance ahead of the robot FRONT (base_link x - footprint_r) to the
                nearest raised / obstacle zone: min(footprint near edge, measured return), forward component, from the sensor yaw
                and position (zone_ground_fwd; pass sensor_xy / sensor_yaw).  An OBSTACLE held by the latch reports its latch points.
   resolve_mm   travel left before the backstop decides an unresolved near/mid raise (D - travel so far; D while far-only).
   PLANNER RULE: approach a RAISED report only while  v*tau + v^2/(2*a_min) + margin + resolve_mm < raised_dist_mm  (tau =
                latency; resolve_mm is the remaining classification travel; planner_margin_mm()); stop and hold on OBSTACLE.
                Documented creep speed 0.05 m/s (0.5 s latency, 0.5 m/s^2, 25 mm margin -> 52.5 mm + resolve_mm).
   Raw fields stay: stop / evidence / latch keep the r37 meaning (legacy), confirmed = r36 evidence the plateau does not explain,
   far_only, capped_zones (far zones with a calibrated floor depth > ms_far_cap: still raise RAISED, never classify; hz_lookahead_mm
   = farthest non-capped footprint), backstop_mode / backstop_mm, report_t.
 OBSTACLE when (a) the r37 'beyond' pair, or ONE lane with near >= hz_single_mm and mid > ms_beyond lower for hz_single_n frames;
   (b) TRAVEL BACKSTOP: a near/mid zone raised, or r36 near/mid evidence the plateau does not explain, still unresolved after
   hz_travel_mm of forward odometry since the episode started (pose; reversing never subtracts; standing still accrues nothing).
   Without pose: after hz_travel_mm / hz_creep_mps seconds (backstop_mode 'time').  The episode survives gaps <= hz_gap_s (a
   flickering lane cannot reset it; travel keeps counting) and ends when a plateau is accepted; it fires only on a frame that
   shows the raise, after >= ms_nobs raised frames (a one-frame spike plus a gap is no OBSTACLE).  r37's own 'timeout' is not used here;
   (c) near/mid returns lost while raised (r37 'coverage') for blind_s (one frame without returns is not enough).  LATCH: with pose, the OBSTACLE's zones are kept as odometry points
   and the OBSTACLE holds while any is in the r36 latch corridor or under the robot (also standing still) until the robot backs or
   turns away; without pose it holds while the near/mid raise persists and hz_hold_nopose_s after.  Its own state: never self.latch.
 RAISED: anything raised and unresolved (near/mid >= ms_raise, any unexplained r36 evidence incl. far-only and capped zones, an open
   episode, a refused plateau).  MAT: the r37 plateau with two guards: (4a) at acceptance the far-ring median (non-capped zones) must
   not read more than hz_far_guard_mm below the new level (a block / sock ends and shows the floor beyond; a mat continues);
   (4b) on a mat, near AND mid medians > hz_rebase_mm below the level for hz_rebase_n frames move the level down (bounded at the
   calibrated floor).  The guards change the plateau, so r38's legacy stop / evidence may differ from r37 on mat takes.
 D = 80 mm is a default to be tuned on driven data (simulation replay / motor runs).
ROUND 40 OPTION mem=1 (off in DEFAULTS and in 'r38'; PROFILES['r40'] = r38 + it): REMEMBERED
UNRESOLVED REGIONS + an explicit MARGIN RULE, with the r38 travel/time backstop OFF.  A post-process at the end of the contract
(_mem40): r38's geometric verdicts ('beyond' / 'single' / 'coverage'), its pose latch, plateau, guards and every legacy field are
unchanged.  Per sensor, in the odometry frame:
   STORE     an unresolved near/mid raise (r38's 'unresolved' set: near/mid >= ms_raise above the accepted level, or r36 near/mid
             evidence the plateau does not explain) seen in >= mem_nobs frames (gaps <= hz_gap_s; a candidate older than that is
             dropped, it is not memory yet) becomes a REGION: per zone a cell = the convex hull of every ground footprint
             (zone_footprint quad) of that zone that saw it, with its heights above the CALIBRATED floor; overlapping observations
             join one region.  r40's own height-caution windows (caution_T over caution_w lanes x caution_nf frames, on heights
             above the accepted level) in the near/mid rings are stored the same way (kind 'caution': a weak warning);
             calibration / coverage cautions are not.  FAR-ONLY raises (and far caution windows, why 'caution_far') stay live
             RAISED and are never stored: a far footprint is ~160 mm deep and 200-370 mm out, no near/mid footprint can ever hold
             it (it could never be cleared), far-ring noise would become permanent regions, and an item that matters enters the
             mid ring, where it is stored.  Capacity mem_cap: when full, a new observation MERGES into the nearest region (union:
             larger, never evicted; Result.mem_full / mem_overflow).
   CLEAR     per region only, only with a valid pose, never robot-wide, never on turn-away, never by time:
             (a) MAT: a plateau accepted on THIS sensor removes the cells whose box overlaps its near/mid footprints and whose
                 height (robust max = median of the top 3) matches the new level within mem_mat_tol; a region with no cells left
                 is resolved 'mat' (a sock on the mat stands above the level and stays; another sensor's MAT never clears it);
                 an overlapping cell that does not match is reported ('mat_mismatch' event) and stays;
             (b) CLEAR FLOOR: one near/mid footprint reading < mem_clear_mm above the level that holds the WHOLE region (all its
                 vertices) for mem_clear_n frames in a row (partial footprints never clear: the white sock read as floor on them);
             (c) PASSED: the region lies behind the robot centre and farther than footprint_r + mem_pass_mm from it.  mem_pass_mm
                 120 mm (> the ~85-115 mm blind range in front of the near footprint) so that a region kept is one that could
                 not be seen again after turning back to it (the r38 latch rule keeps only footprint_r + 30 mm).
             Pose: pose None while any region is stored -> OBSTACLE 'no_pose_unresolved' (never CLEAR; regions stored without a
             pose are kept and never cleared).  A pose step > mem_jump_m / mem_jump_rad in one frame, or a first pose after
             regions were stored without one, voids the stored geometry: OBSTACLE 'pose_reset' until the caller calls
             clear_regions() (the detector never self-recovers).  A sensor clock rewind does not forget regions.
   DISTANCE  every r40 distance is a LOWER BOUND: live zones use zone_footprint's fp_lb (the minimum forward projection over the
             footprint: near edge x cos(|world az| + half zone), fixing r38's nearest-to-straight-ahead azimuth edge) or the
             measured return (same cos), whichever is nearer; regions use their hull's nearest vertex in the robot frame minus
             footprint_r (the disc front, conservative off-centre) minus the position uncertainty u = mem_unc0_mm + mem_unc_k x
             odometry travelled since last observed.  Then minus mem_err_mm (5 mm) = the calibration error budget: yaw +-2 deg
             (~3 mm at 100 mm), height +-2 mm (~3 mm on the near edge); quantisation is the footprint itself (no extra);
             an apparent +24 mm bias seen on one sensor over a sock is NOT proven and is not budgeted: the margin covers it.
             A region counts AHEAD when its hull (inflated by u) overlaps the corridor |y| <= latch_half_w and is not wholly behind
             base_link; overlapping the body disc = distance 0.
   MARGIN    when the nearest region ahead, or a live near/mid raise of an episode with >= ms_nobs frames, is <= mem_margin_mm
             (40 mm; at least 35-40 mm advised: the distance error alone is ~10 mm) -> OBSTACLE 'unresolved_at_margin'.  This is the
             deadline, stated openly: an item still unresolved at the margin is a stop.  It is not latched (the region is the
             memory), so a MAT accepted while standing there clears it and the report goes back to RAISED / CLEAR.
   REPORT    Result.report_version (REPORT_VERSION), regions (stored ones: id, kind, odometry x / y extent (m), height_mm, frames,
             unc_mm, state observed / remembered, dist_mm (None = not ahead), nopose), region_events (this frame: stored / merged /
             overflow_merge / mat / mat_mismatch / clear_floor / passed), n_candidates, mem_full, mem_overflow, pose_valid; the r38
             hazard / floor_class / health / level as before (FAULT separate); hazard_why adds 'unresolved_at_margin',
             'no_pose_unresolved', 'pose_reset' (OBSTACLE) and 'remembered', 'caution_far' (RAISED); resolve_mm = rd - margin;
             backstop_mode 'off'.
   PLANNER   (we report; the planner decides; planner_vmax(), planner_need_mm(), PlannerRef): v_max = sqrt((a*tau)^2 +
             2a*max(0, d_safe - m)) - a*tau with tau MEASURED end to end (counted once); v non-increasing while the report stays
             RAISED; OBSTACLE / FAULT / no pose -> stop; after give_up_s stopped at the margin -> replan (back off / go round:
             driving on is never allowed while the region is remembered); CLEAR has its own cap from the validated detection range
             (0.3 m/s at 0.5 m/s^2, 0.5 s, 20 mm needs 260 mm); expect stops at thick-mat edges (known limit: the thick-mat climb
             needs IMU pitch).  F2 (early mat-edge classifier) is not in; self-calibration unchanged.
ROUND 41 OPTIONS (all off in DEFAULTS and in 'r40'; PROFILES['r41'] = r40 + them; each needs mem=1; the older profiles are bit-identical, see tests/test_startgate41.py).  Based on close-range
bench data (the robot sits 0.8-1.5 deg differently per placement; a standing start read the floor +2..+8 mm high):
   G1 startgate   START-UP STORAGE GATE.  Until the robot has first moved (a pose is given and it is > sg_mm = 3 mm from the first pose, or
                  its yaw > sg_deg = 2 deg off it; WITHOUT a pose the robot never 'moved'), a CAUTION-kind observation (r40's height-caution
                  windows on the near/mid rings: caution_T over caution_w lanes x caution_nf frames, below the raise level) is NOT stored as a
                  region.  It is still reported live (RAISED 'caution_start' with its distance, never CLEAR).  Every other unresolved
                  evidence (near/mid raise, 'single', 'beyond', plateau-unexplained raises) is stored exactly as in r40.  After the first
                  motion the gate is off for good (clear_regions() / reset(), the caller's pose-reset recovery, re-arm it).  sg_flush=1 (in
                  r41): the caution history (5 frames) is flushed the frame the gate opens -- the seat lasts a few frames into the motion,
                  and a window made of standing frames would otherwise store the same patch (6 of 9 false stops came back without it).
                  Result.startup_gate = True while the gate is on.  Consequence: with no pose a caution is never stored (RAISED only).
   G2 relevel     HEALTH RE-LEVEL, health only.  While standing at start (not 'moved'), per-zone medians over the warming window are fitted
                  with offset + pitch + roll (h = a + gain Ze (b + c tan az), all three rings, non-capped measured-reference floor zones); if
                  the share of valid zones >= relevel_valid (0.8), rms <= relevel_rms (1.0 mm), the largest zone residual <= relevel_max
                  (3 mm) and |a| <= relevel_off (8 mm) -- and the ring medians that remain pass the usual cold limits -- a cold check that
                  would say 'refused' is reported as health 'ok' (self.rl_ok).  self.cold, state, stop, every hazard, region, gauge and
                  plateau are untouched: the shift is never used for detection, plateau, gauge or heights.  After the first motion the plain
                  check applies again.  An item in view fails the fit (50 of 50 item starts refused).
   G3 mem_mat_one ONE-SIDED MAT CLEARING.  A MAT acceptance clears a region cell if its robust height (median of the top 3) is <= the
                  accepted level + mem_mat_tol_hi (4.5 mm), however far below it; cells straddling the mat edge are kept in the test (a sock
                  along the edge sits in exactly those).  It also needs >= mem_mat_far (3) valid far-ring lanes at the acceptance (the lanes
                  of r38's far-ring guard, which itself needs 2); otherwise no region clears.  Same sensor, overlapping footprint, as r40.
   G4 distflag    Result.dist_unobserved: True when the nearest unresolved raise / obstacle (the live raised zones within dist_blind_tol_mm
                  of the nearest one, or the cells of the nearest remembered region, whichever sets rd) is seen only in INNER lanes: lanes whose nearest near/mid floor footprint is farther than dist_blind_mm
                  (110 mm) from the robot front (the centre strip between the two sensors).  The true distance may then be anything down to
                  0 (a floor-level item closer than ~116-140 mm in the centre strip is invisible, so it is seen late and reads 25-68 mm
                  long).  The numbers are unchanged; report_version is 'zone_space.r41/1' when any r41 option is on.
   PLANNER NOTE (G5, documentation only): at speed act on RAISED, not on OBSTACLE -- the OBSTACLE confirmations at 150 mm/s came
                  only as the move ended (RAISED came 174-252 mm out).  The distances are lower bounds of the part of the item the zones see.
ROUND 42 OPTION (off in DEFAULTS and in every older profile; PROFILES['r42'] = r41 + matahead; needs mem=1; older profiles bit-identical, see tests/test_matahead42.py).  A thin rug (7-16 mm) cannot be told
from a flat sock by height, and the far ring cannot see far enough past its edge to ACCEPT it early (far footprints 140-350 mm deep), so r42
never accepts early: it DEFERS the margin stop.  The real thin mat IS accepted by the r41 plateau (+ G3) within ~1 s once the robot is 1-2 in
onto it, while socks / blocks at 1-2 in are always OBSTACLE.
   R1 MAT-AHEAD CANDIDATE (per sensor, per frame; Result.mat_ahead / mat_ahead_mm / mat_ahead_n).  Heights above the CALIBRATED floor: of the
                  8 mid-ring lanes at least ma_lanes (7) are >= ma_raise (4 mm) high; over those lanes max - min <= ma_spread (7 mm) and their
                  median ('level') is ma_lo..ma_hi (5-18 mm); the median of the UNCAPPED far zones (>= 2 valid) is >= level - ma_far_drop (3 mm)
                  (the raise continues) and their max <= level + ma_far_bump (10 mm) (no taller bump beyond); and no 'beyond' / 'single' /
                  'coverage' verdict is active this frame.  ma_far=0 (option, not in r42) = mid-ring variant: the far-ring conditions are
                  dropped (the 76 mm level mount probably caps the far ring; used for the sim).  The literal 'r36 near-mid object evidence'
                  is NOT used: a mat edge itself is r36 evidence until its plateau is accepted, so that clause would veto every mat (141 of
                  480 candidate frames on the real drives have a confirmed near/mid zone).  r37's floor_state 'obstacle' is no veto either
                  (ma_msveto=0; =1 adds it): since r40 its 1.5 s 'timeout' backstop is not an OBSTACLE rule, and a slow creep reaches the
                  margin later than 1.5 s after the edge first shows.
   R2 DEFERRAL.  Where the r40 margin rule would say OBSTACLE 'unresolved_at_margin' (a region / live raise <= mem_margin_mm), and the candidate
                  has held >= ma_persist (3) consecutive frames on THIS sensor, the report is RAISED hazard_why 'mat_ahead' instead.  Never CLEAR;
                  regions are not deleted, no latch is released, every other OBSTACLE rule (beyond, single, coverage, latched, pose, ...) is
                  still evaluated first and still wins.  The deferral ends when (a) the r41 plateau + G3 clear the regions (the normal crossing:
                  the margin rule no longer fires), or (b) the conservative distance reaches 0 (the region is at the robot front), or (c) it has
                  lasted > ma_defer_s (2.0 s since its first frame; the clock restarts only when the margin condition has gone): OBSTACLE
                  'mat_unconfirmed' (sticky while the margin condition holds); or (d) any object rule fires (that rule's OBSTACLE).
   R3 ROBOT LEVEL: combine42(results) = combine() (worst of the sensors) except that RAISED 'mat_ahead' may be shown only if every fresh
                  sensor is in deferral, CLEAR / MAT or RAISED without a margin condition; any sensor OBSTACLE (for any reason, including
                  its own margin stop) makes the robot level OBSTACLE; a missing / stale other sensor makes it OBSTACLE 'mat_unconfirmed'.
   R4 GUARDS (optional inputs process(..., pitch_deg=, wheels_mm=(left, right))): a deferral needs a pose that shows <= ma_speed (0.06 m/s)
                  over the last ma_speed_s (0.5 s) (at least 0.3 s of history; no pose = no deferral).  While pitch_deg < ma_pitch_deg (-2)
                  or the two wheel travels differ by > ma_wheel_mm (10 mm) over 0.5 s (slip / climb / turn): no region becomes stored, no
                  'passed' clearing and no new deferral (existing hazards are held; a running deferral ends -> OBSTACLE 'unresolved_at_margin').
   R5 PLANNER NOTE: at RAISED 'mat_ahead' creep at <= 0.05 m/s (the deferral is void above 0.06 m/s); OBSTACLE 'mat_unconfirmed' = stop.
                  report_version is 'zone_space.r42/1' when matahead is on.
ROUND 43 OPTIONS (all off in DEFAULTS and in every older profile; PROFILES['r43'] = r42 + C1 C2 C6 C7 C8 C9; need matahead=1; older profiles bit-identical, see tests/test_round43.py).  Targets the real thin-mat
stops of r42 and adds two safety stops.  Heights: 'calibrated' = above the calibrated floor (h), 'level' = above the accepted level (hr).
   C1 bump=1      FLOOR-BEYOND STOP.  Two neighbouring lanes in which the near or the mid zone is >= bump_raise (12 mm) above the accepted level
                  AND the same lane's uncapped far zone is >= bump_drop (8 mm) lower (calibrated heights) than that raised zone, for bump_n (3)
                  consecutive frames: OBSTACLE 'bump', held bump_hold_s (0.5 s), never deferrable (it is evaluated before the margin rule).
   C2 ma_veto=1   TALL / NARROW DEFERRAL VETO.  No mat-ahead candidate this frame (the streak restarts) if, in the near ring or the mid ring (calibrated
                  heights), two neighbouring VALID lanes are >= ma_tall_near (21.5) / ma_tall_mid (23) mm high, or one valid zone is >= ma_narrow (22)
                  mm with its valid neighbour(s) >= ma_narrow_drop (8) mm lower (an edge lane has one neighbour), or a >= 22 mm zone has a dropout
                  (NaN) neighbour.  A NaN zone never counts as raised or as a lower neighbour.
   C6 ma_top=1    R1 SPREAD ON THE TOP 7: max - min and the level (median) are taken over the highest ma_lanes (7) of the qualifying mid lanes (r42: all
                  qualifying lanes, so one lagging edge lane failed the spread).  ma_lanes itself stays 7 of 8.
   C7 (profile)   ma_hi 18 -> 20 mm (a parameter, not an option; C2 stays the guard above it).
   C8 ma_few      FAR TEST WITH FEW ZONES (0 = r42, 1 = r43, 2 = plain skip, ablation).  With fewer than ma_far_min (4) valid uncapped far zones the far test
                  of R1 is skipped for this sensor (the candidate is 'relaxed': Result.mat_relaxed).  ma_few=1 then additionally needs the OTHER sensor
                  to hold a FULL candidate (>= 4 far zones, far test passed) in this or the previous frame: the caller passes process(...,
                  peer_full=other.mat_full_recent); None / False = no relaxed deferral.  ma_few=2 = plain skip (no peer rule).  Result.mat_full,
                  mat_full_recent, mat_relaxed.
   C9 climb_freeze=1  CLIMB FREEZE: while the R4 climb / slip guard (pitch < ma_pitch_deg or the wheel split) is on and for cf_hold_s (1.0 s) after it
                  clears, no plateau is accepted and no hz_rebase moves the level; the plateau counter restarts, so acceptance needs fresh frames after the
                  freeze.  Without a pitch input the wheel guard alone applies (no input at all: inert).  Result.climb_frozen.
   C10 edge_clear=1 (option)  LEFTOVER EDGE CELL: after a MAT acceptance a remembered cell in a lane whose near AND mid zones now read within +-ms_flat of
                  the accepted level clears if its height <= level + edge_tol_hi (7 mm) (instead of mem_mat_tol_hi 4.5), unless a C1 / C2 condition holds in
                  that lane.
   C3a ma_hyst=1 (option)  HYSTERESIS: a running deferral survives ma_hyst_n (1) consecutive non-candidate frames; it ends on a C1 / C2 condition, a
                  beyond / single / coverage verdict, the speed / climb / wheel guard, or a NaN mid lane.
   C4 exit_bump=1 (option)  EXIT RULE 'bump-in-drop' (EDGEVETO V2): near or mid ring median >= xb_drop (5) mm below the mean accepted level (calibrated
                  heights); a run of 1-3 interior lanes (1..6) >= xb_rise (8) mm above that median, the lane on each side <= xb_side (6) mm above it, >= xb_flat
                  (4) other lanes within +-xb_tol (4) mm of it, for xb_n (3) frames: OBSTACLE 'exit_bump', held 0.5 s.  Add-only.
   report_version is 'zone_space.r43/1' when a round-43 option is on.  Planner contract: creep <= 0.05 m/s on any RAISED; stop on OBSTACLE.
ROUND 44 OPTIONS (all off in DEFAULTS and in every older profile; PROFILES['r44'] = r43d + C10 edge_clear + trav + trav_lvl + trav_sticky + trav_tag + trav_xcancel + surf_bump;
need matahead=1; older profiles bit-identical, see tests/test_round44.py).  DESIGN DECISION: crawl onto low, wide, flat surfaces (thin mats, carpet edges, thresholds, transition strips) even if a
very flat item that reads like a mat is crawled over; ALWAYS stop for anything that reads tall or stands up.  Planner contract unchanged: creep <= 0.05 m/s on RAISED,
stop on OBSTACLE.  Rule T (per sensor, per frame, near + mid rings, far ring as support):
   trav=1        TRAVERSABLE SURFACE.  T1 WIDE: >= trav_lanes (6) of 8 lanes of the near or the mid ring are >= trav_raise (4 mm) high, contiguous (dropouts may sit
                 inside the run); T3/V3 EVEN: the highest 7 of those lanes span <= trav_spread (9 mm).  T2 = not TALL and T3 FLAT = the C2 tall / narrow tests (two
                 neighbouring valid lanes >= 21.5 near / 23 mid, or one >= 22 mm zone with a lower or missing neighbour), no C1-style bump lane pair (>= bump_raise above
                 the level with the same lane's far zone >= bump_drop lower), no beyond / single / coverage verdict.  T4 CONTINUES applies only to a raise level
                 >= trav_t4_min (12 mm; thresholds and strips below it are guarded by the bump / tall / narrow tests): >= trav_far_min (4) valid uncapped far zones whose
                 median is >= level - trav_far_drop (6), or the near ring already on the surface (>= trav_near_n (6) near zones within trav_near_tol (4) of the mid level);
                 with fewer far zones the OTHER sensor's T1-T3 in this or the last frame is needed (process(peer_trav=)).  While T holds (one frame of hysteresis), a
                 margin OBSTACLE ('unresolved_at_margin' / 'mat_unconfirmed') becomes RAISED 'trav' (no time limit, no front limit).  Every other OBSTACLE rule still wins.
   trav_lvl=1    V1: T1 and the spread use heights above the CURRENT accepted floor level per ring (r41 ms_level) instead of the calibrated floor (placement / tilt absorbed).
                 trav_pitch (mm per deg, 0 = off) adds that much per degree of pitch change since the first pitch input (a report option; the sign is for the caller to test).
   trav_xcancel=1  V5: a cancel (TALL / NARROW / bump / beyond / single) on EITHER sensor, in this or the previous frame, cancels T on both (process(peer_trav=)).
   trav_sticky=1   V6: a conversion stays on while the same margin OBSTACLE persists and nothing cancels, even when T1 fails during the climb (a nose-down
                 climb reads the mat as 0 mm).
   trav_tag=1    V6 REGION TAG: when a conversion happens the nearest stored region (within 2 margins) is tagged traversable; a tagged region's margin stop stays converted
                 with no live T needed (the surface may have left the sensors' view or the climb reads 0) until a cancel (TALL / NARROW / bump / beyond / single on either
                 sensor) clears every tag, or the region is cleared / passed.  A merged region keeps the tag only if both parts had it.
   trav_beyond=1 (option, off in r44: tested, no effect on any bench drive or the sim thresholds) a 'beyond' verdict is no cancel and is converted when the near ring is wide and
                 its level is below trav_beyond_max (12 mm).
   trav_both=1   (option, off in r44: tested, no gain) the conversion also needs the OTHER sensor's T1-T3 in this or the last frame.
   trav_off      (sweep option, 0 in every profile) mm added to every height the round-44 rules see: the +-3 mm robustness sweep.
   surf_bump=1   V7 KEEP ON THE SURFACE: on an accepted mat (floor_class 'mat'), two neighbouring near or mid lanes >= surf_mm (10) above the accepted level, or the
                 tall / narrow tests against the accepted level, for surf_n frames -> OBSTACLE 'surf_bump' (a sock or object on a mat).  Own option.
   Result.trav (converted this frame), trav_t (T holds), trav_cancel_recent / trav_t123_recent (for the other sensor's peer_trav), surf_bump.
   report_version is 'zone_space.r44/1' when a round-44 option is on.
ROUND 45 OPTIONS (off in DEFAULTS and in every older profile; PROFILES 'r45a'.. = r44 + one variant, 'r45' = the winner of the spec's decision rule = r45m = r44 + trav_thick 20)
   surf_narrow=1 S1: a sock lying along a mat.  On an accepted mat (floor_class 'mat', heights above the accepted level like surf_bump) OR while rule T holds (this or the
                 previous frame; heights above the median of that ring's raised lanes), ONE valid near or mid zone >= sn_hi (8) mm above that level whose existing lane neighbours
                 (same ring) are ALL valid and >= sn_drop (6) mm lower (a dropout neighbour counts as not-lower; an edge lane has one neighbour), for sn_n (2) consecutive frames ->
                 OBSTACLE 'surf_narrow'.  It cancels T on both sensors (peer_trav, like the r44 cancels).  Works on one sensor alone.  Needs matahead; the T part needs trav.
   trav_thick=X  S2 (fallback): rule T is not allowed (a cancel, so the peer is told too) when two neighbouring near or mid lanes read >= X (0 = off; 20 / 22 / 24) mm above the
                 CALIBRATED floor (not the accepted level): a thick mat stays a stop as before r44.  Needs trav.
   Result.surf_narrow.  report_version is 'zone_space.r45/1' when a round-45 option is on.
ROUND 47 OPTIONS (off in DEFAULTS and in every older profile; PROFILES 'r47g' / 'r47h' / 'r47g0' = r46 + P2)
   sn_loc=X      P2 local contrast for S1 (needs surf_narrow): under S1's gate (T this or last frame, or an accepted mat) OR while the T conversion is sticky (m_tr_stick; not the region tag),
                 per near and mid ring with >= 6 valid lanes: a contiguous group of 1-3 valid lanes >= X mm above THAT RING'S MEDIAN whose existing flanking lanes are all valid and
                 >= sn_drop lower than the group's lowest lane, for sn_n frames -> OBSTACLE 'surf_narrow' (same counter and cancel as S1).  The rug-lip pitch lowers every height by
                 10-25 mm, a local contrast is not shifted by it.
   sn_loc_abs=1  the group's lowest lane must also be >= sn_hi above the level S1 uses (0 on an accepted mat, the ring's raised-lane median under T, the higher if both, else 0):
                 a mat corner / oblique exit that leaves 1-3 lanes on the mat while the ring median is on the floor does not count.
Spec string (env OOMWOO_ZONE_SPACE in a future wiring): 'on' = DEFAULTS, 'r35' / 'r36' / 'r37' / 'r38' / 'r40' / 'r41' / 'r42' / 'r43' / 'r44' / 'r45' / 'r46' / 'r47*' / 'rc1' (release candidate 1 = r47g0) = DEFAULTS + PROFILES[...], or
'k=v,...' (optionally after 'r35,' ... 'r47g,') overriding them.
"""
import math
from typing import Optional

import numpy as np

DEFAULTS = {
    'H': 67.0,            # mm, sensor window height above the floor at calibration
    'T0': 10.0,           # mm, minimum height threshold
    'k': 3.0,             # threshold = max(T0, k * sigma(Ze))
    'n': 3.0,             # frames of persistence (single-target zones)
    'n2': 6.0,            # frames of persistence for a hot run containing a two-target frame (floor behind)
    'mode2': 1.0,         # two-target rule: 0 off, 1 persist (n2), 2 drop
    'tol2': 15.0,         # mm, slot-1 depth >= Ze - tol2 counts as "floor behind"
    'st12': 1.0,          # accept status 12 in floor zones (1) or only 5/9 (0)
    'gap': 0.30,          # s, max frame spacing inside a persistence run
    'cold_s': 1.0,        # s, cold-start window (0 = no check)
    'cold_tol': 4.0,      # mm, allowed median ring height ABOVE the table at cold start (false-stop side)
    'cold_tol_low': 2.0,  # mm, allowed median ring height BELOW the table (blind side; tighter)
    'pivot_x': 0.0,       # m, sensor ahead of the pitch pivot (wheel axle, ~0.17 m on the Neato): body pitch also lifts the sensor
                          #    by pivot_x*sin(pitch).  0 = caller's dH already includes it (bench replays fit dH directly).
    'offset_max': 0.0,    # mm, slow per-ring offset bound (0 = off)
    'offset_a': 0.02,     # EMA factor per moving frame
    'latch_reach': 0.45,  # m ahead of base_link
    'latch_half_w': 0.20,  # m
    'latch_ttl': 0.0,     # s, 0 = no expiry while a pose is given
    'latch_nopose_s': 0.0,  # s to hold a stop when no pose is given (0 = no latch without pose)
    'latch_margin': 0.03,  # m added to the footprint radius: a latched point this close to base_link is never released
    'min_valid': 0.5,     # share of floor zones that must return a valid slot-0 reading ...
    'blind_s': 0.3,       # ... else after this long the state is 'unknown' (stop)
    # round 35 options (off here; see PROFILES['r35'])
    'far_gain': 1.0,      # share of the pitch/roll correction applied to the far ring (bench tilt checks: ~0.7)
    'gauge': 0.0,         # 1 = floor tilt gauge from the near + mid rings
    'gauge_a': 0.15,      # EMA factor per quiet frame
    'gauge_freeze': 6.0,  # mm, no gauge update while any floor zone reads this high
    'gauge_max': 3.0,     # deg, fits implying more pitch or roll than this are not used
    'gauge_min': 10.0,    # near+mid zones needed for a fit
    'xtol': 1.0,          # deg, IMU vs gauge disagreement that counts as a fault
    'xtol_s': 1.0,        # s of disagreeing gauge updates before att_fault is set
    'xstop': 0.0,         # 1 = att_fault makes the state 'unknown' (stop); 0 = report only
    'imu_delta': 0.0,     # 1 = in gauge mode, add the IMU's change since the gauge's last update (0 = IMU only cross-checks)
    'gauge_far_tol': 3.0,  # mm, a gauge update is used only if the far ring, corrected with it, reads within +-this (median) ...
    'gauge_far_min': 4.0,  # ... over at least this many valid far zones (the fit never uses the far ring: an independent check)
    'ring_min': 0.0,      # valid zones a floor ring needs; fewer for blind_s s sets caution (0 = off)
    'gauge_ctol': 1000.0,  # mm (mid-ring height equivalent): near- and mid-ring tilt offsets must agree this well
    'gauge_rtol': 1000.0,  # mm: no near/mid zone may sit more than this ABOVE the fitted floor plane
    'gauge_n0': 1.0,      # consecutive acceptable fits needed before the first one is adopted (their mean)
    'sig_gate': 0.0,      # mm, far-ring slot-0 readings with sensor sigma above this are ignored (0 = off)
    'caution_T': 0.0,     # mm, caution (slow-down) level (0 = off)
    'caution_w': 3.0,     # neighbouring zones per caution window
    'caution_nf': 5.0,    # frames per caution window
    'fast_T': 0.0,        # mm, one-frame confirm for 2 neighbouring zones (0 = off)
    'gate_hold_s': 0.0,   # s a sigma-gated zone may hold an unconfirmed run before it restarts (0 = no limit)
    'gate_conf_hold_s': 0.0,  # s a sigma-gated zone may hold a CONFIRMED (n-frame) state (0 = no limit)
    # round 36 options (off here; see PROFILES['r36'] and selfcal.py; per-zone values come from a selfcal.Calib, calib=...)
    'sig_extrap': 0.0,    # 1 = the noise model grows linearly beyond its last knot (320 mm) instead of clamping
    'meas_noise': 0.0,    # 1 = per-zone threshold also >= k * the calibration's measured height-noise sd (may only RAISE it)
    'sig_rel': 0.0,       # > 0: far-ring sigma gate per zone at max(sig_gate, sig_rel * calibration sigma q90)
    'speed': 0.0,         # 1 = ring coverage -> Result.speed_scale (replaces the ring_blind caution)
    'see_mm': 12.0,       # mm, a valid zone counts toward coverage only if its threshold is at most this
    'spd_far': 0.5,       # speed_scale when the far ring lacks coverage (also the cap for a 'degraded' calibration)
    'spd_mid': 0.3,       # speed_scale when the mid (or near) ring lacks coverage; near AND mid lacking -> 'unknown'
    'fold': 0.0,          # 1 = fold the tilt gauge slowly into the table while driving (needs pose)
    'fold_m': 2.0,        # m of forward motion per fold ...
    'fold_s': 3.0,        # ... and at least this many s with the gauge stable, nothing hot, no caution
    'fold_stab': 0.3,     # deg, the gauge counts as stable while it stays within this of its value at the window start
    'fold_max': 1.0,      # deg folded at most per fold (pitch and roll each)
    'fold_total_warn': 4.0,  # deg of total folded change since the calibration -> Result.recal_suggest
    'hshift_mm': 0.0,     # > 0: near AND mid ring median heights both >= this and within max(2 mm, 30 %) of each other for blind_s s
                          #    = the sensor sank / the floor rose evenly (mount sag; the tilt gauge cannot follow a height change)
                          #    -> Result.recal_needed (report only; whatever stop the zones cause stays)
    # fixes of r36 (off here, on in PROFILES['r36'])
    'hshift_low_mm': 0.0,  # > 0: near AND mid ring medians both <= -this (and agreeing) for blind_s s = the sensor ROSE / the floor
                           #    reads lower than the table (a 7 mm rise turns a 12 mm object into 5 mm) -> mount_moved + caution
    'plane_s': 0.0,       # > 0: the near+mid heights fit a moved floor plane (height + pitch + roll, rms <= plane_rms_mm, >= 80 %
                          #    of the zones, far ring agreeing) implying >= plane_min_mm somewhere, while the gauge takes no fit,
                          #    for plane_s s -> mount_moved (a knock the frozen gauge cannot follow; a local object fails the fit)
    'plane_min_mm': 4.0,
    'plane_rms_mm': 1.5,
    'win_mm': 0.0,        # > 0: any zone (any column) returning a target closer than this to the window for win_s s ->
                          #    Result.window_obstructed (a wire / dirt on the window; seen on bench data: zone 0 at 14 mm).
                          #    A REPORT only (no stop, no caution by itself).  r36: 30 mm (obstructions read 14-20 mm median; an object
                          #    or mat pushed up to the bumper reads >= 35 mm; floor zones >= ~100 mm)
    'win_s': 1.0,
    'cov_caution': 0.0,   # 1 = coverage lost against the calibration (a ring or a lane that could see 12 mm at calibration no
                          #    longer can, for blind_s s) sets Result.caution; a ring that never could only shortens the look-ahead
    # round 37 option (off here; PROFILES['r37'] = r36 + matsock): the mat-vs-sock design rule, see the module doc
    'matsock': 0.0,       # 1 = per-sensor floor state clear / raised / mat / obstacle on the near + mid rings
    'ms_raise': 8.0,      # mm, a near zone this high (above the current floor/plateau) is 'raised'
    'ms_beyond': 6.0,     # mm, ... and an OBSTACLE lane if its mid zone reads more than this lower (floor beyond)
    'ms_nobs': 3.0,       # frames of >= 2 adjacent obstacle lanes
    'ms_flat': 6.0,       # mm, plateau: max spread across lanes, each of the near and mid rings
    'ms_agree': 5.0,      # mm, plateau: near and mid ring levels within this of each other
    'ms_lvl_min': 5.0,    # mm, plateau level (mean of near + mid) at least this far from the current floor ...
    'ms_lvl_max': 25.0,   # ... and at most this far (either sign: a negative plateau = stepping off / hand-pressure tilt)
    'ms_nplat': 5.0,      # frames of plateau before it is accepted as the floor
    'ms_trim': 1.0,       # 1 = the spread ignores the highest and lowest lane; 0 = every lane must be flat
    'ms_zbase': 0.0,      # 0 = one plateau level per ring (a sock on the mat can never be learned); 1 = per zone, clamped to
                          #    +-ms_flat/2 of the ring level (comparison arm)
    'ms_resolve_s': 1.5,  # s, backstop: a near zone raised without a plateau this long -> obstacle (0 = off)
    'ms_far_cap': 320.0,  # mm, far zones with a calibrated floor depth beyond this never feed the 'raised' flag
    'ms_latch_drop': 0.0,  # 1 = (comparison arm, OFF in r37) an accepted plateau drops EVERY latch point of its raised episode;
                           #    0 = only the points it explains (a mat edge standing above the plateau by its threshold stays)
    'ms_far_raise': 0.0,  # 1 = (comparison arm, OFF in r37: it suppresses r36 evidence the plateau does not explain) on an accepted
                          #    mat, r36 evidence from far-ring zones ONLY is reported as 'raised' (creep), not as evidence
    # round 38 option (off here; PROFILES['r38'] = r37 + contract): the reporting contract, see the module doc
    'contract': 0.0,      # 1 = report hazard / floor_class / health / level / raised_dist_mm / obstacle_dist_mm (needs matsock)
    'hz_single_mm': 12.0,  # mm, single-lane obstacle: a near zone this high and its mid zone > ms_beyond lower ...
    'hz_single_n': 5.0,   # ... for this many frames in a row
    'hz_travel_mm': 80.0,  # mm, D: travel backstop, near/mid raised and unresolved after D mm of forward odometry -> OBSTACLE
    'hz_creep_mps': 0.05,  # m/s, documented creep speed: without pose the backstop fires after D / this seconds
    'hz_gap_s': 0.5,      # s, an unresolved episode survives gaps / flicker up to this long
    'hz_hold_nopose_s': 2.0,  # s, without pose an OBSTACLE is held while the near/mid raise persists and this long after
    'hz_far_guard_mm': 3.0,  # mm, plateau acceptance refused if the far-ring median reads more than this below the new level
    'hz_rebase_mm': 8.0,  # mm, on a mat: near AND mid medians this far below the accepted level ...
    'hz_rebase_n': 5.0,   # ... for this many frames -> the level moves down to them (bounded at the calibrated floor)
    'hz_az_sign': -1.0,   # world azimuth of a zone = sensor_yaw + this * az (bench data: row 0 of one sensor and row 7 of the other face inward)
    # round 40 option (off here; PROFILES['r40'] = r38 + mem): remembered unresolved regions + the margin rule
    'mem': 0.0,           # 1 = region memory (needs contract); the r38 travel/time backstop is OFF, the margin rule replaces it
    'mem_nobs': 3.0,      # near/mid frames an unresolved raise must be seen in before it is stored as a region
    'mem_margin_mm': 40.0,  # mm, MARGIN RULE: an unresolved region / live raise this close (conservative) -> OBSTACLE
    'mem_err_mm': 5.0,    # mm, distance error budget subtracted from every r40 distance (calibration: yaw +-2 deg, H +-2 mm)
    'mem_mat_tol': 3.0,   # mm, MAT clearing: the accepted level must match a region cell's height this well
    'mem_clear_mm': 3.0,  # mm, CLEAR-FLOOR clearing: a near/mid footprint reading below this (above the current level) ...
    'mem_clear_n': 3.0,   # ... that fully contains the region, for this many frames in a row
    'mem_pass_mm': 120.0,  # mm, PASSED: a region behind the robot centre and farther than footprint_r + this from it is dropped
    'mem_unc0_mm': 5.0,   # mm, region position uncertainty at observation ...
    'mem_unc_k': 0.02,    # ... plus this share of the odometry travelled since the region was last observed
    'mem_cap': 32.0,      # regions per sensor (candidates included); when full a new one MERGES into the nearest (never evicted)
    'mem_jump_m': 0.10,   # m, a pose step this large in one frame (or mem_jump_rad) = pose reset: stored regions turn invalid
    'mem_jump_rad': 0.5,
    # round 41 options (all off here; PROFILES['r41'] = r40 + them); each needs mem=1
    'startgate': 0.0,     # 1 = G1 start-up storage gate: until the robot has first moved, a CAUTION-kind observation is not stored
    'sg_mm': 3.0,         # mm, 'moved' = the pose is this far from the first pose ...
    'sg_deg': 2.0,        # deg, ... or its yaw this far from the first yaw (without a pose the robot never 'moved')
    'sg_flush': 0.0,      # 1 = when the gate opens the caution history is flushed: a caution window must hold only moving frames
    'relevel': 0.0,       # 1 = G2 health re-level: a planar start seat does not make the HEALTH 'refused' (health only)
    'relevel_rms': 1.0,   # mm, plane-fit rms residual limit (offset + pitch + roll on the near + mid + far floor zones)
    'relevel_max': 3.0,   # mm, largest zone residual
    'relevel_off': 8.0,   # mm, largest fitted offset term
    'relevel_valid': 0.8,  # share of the (non-capped, measured-reference) floor zones that must be valid over the window
    'mem_mat_one': 0.0,   # 1 = G3 one-sided MAT clearing: a cell clears if its height <= the accepted level + mem_mat_tol_hi
    'mem_mat_tol_hi': 4.5,  # mm, (G3) how far above the accepted level a cell may stand and still clear on a MAT acceptance
    'mem_mat_far': 3.0,   # (G3) valid far-ring lanes needed at the acceptance for a MAT clearing at all
    'distflag': 0.0,      # 1 = G4 Result.dist_unobserved (the nearest raise is seen only in the inner, centre-strip lanes)
    'dist_blind_mm': 110.0,  # mm, (G4) a lane whose nearest floor footprint is farther than this from the front is an inner lane
    'dist_blind_tol_mm': 10.0,  # mm, (G4) the zones within this of the nearest raised zone are 'the nearest raise'
    # round 42 option (off here and in every older profile; PROFILES['r42'] = r41 + it); needs mem=1
    'matahead': 0.0,      # 1 = R1-R4: 'mat ahead' candidate + deferral of the margin stop (RAISED 'mat_ahead'), never CLEAR
    'ma_lanes': 7.0,      # mid-ring lanes (of 8) that must be >= ma_raise high
    'ma_raise': 4.0,      # mm above the calibrated floor
    'ma_spread': 7.0,     # mm, max - min of those lanes
    'ma_lo': 5.0,         # mm, level (median of those lanes) range
    'ma_hi': 18.0,
    'ma_msveto': 0.0,     # 0 = only the beyond / single / coverage verdicts veto the candidate (spec); 1 = a r37 floor_state 'obstacle' (incl. its 1.5 s 'timeout' backstop) does too
    'ma_far': 1.0,        # 1 = the far-ring conditions of R1 apply; 0 = mid-ring variant (far ring ignored: the OOMWOO 76 mm mount probably caps it)
    'ma_far_drop': 3.0,   # mm, uncapped far median must be >= level - this
    'ma_far_bump': 10.0,  # mm, uncapped far max must be <= level + this
    'ma_persist': 3.0,    # consecutive candidate frames on this sensor before a deferral
    'ma_defer_s': 2.0,    # s, longest deferral (then OBSTACLE 'mat_unconfirmed')
    'ma_speed': 0.06,     # m/s, deferral only at or below this pose speed ...
    'ma_speed_s': 0.5,    # s, ... measured over this window (needs >= 0.3 s of history)
    'ma_pitch_deg': -2.0,  # deg, pitch below this (climb) freezes storage / passed-clearing / new deferral
    'ma_wheel_mm': 10.0,  # mm, wheel travels differing by more than this over ma_speed_s freeze the same
    # round 43 options (off here and in every older profile; PROFILES['r43'] = r42 + C1 C2 C6 C7 C8 C9); need matahead=1
    'bump': 0.0,          # C1 floor-beyond stop 'bump'
    'bump_raise': 12.0,   # mm above the accepted level (near or mid zone)
    'bump_drop': 8.0,     # mm, the same lane's uncapped far zone is at least this much lower (calibrated heights)
    'bump_n': 3.0,        # consecutive frames
    'bump_hold_s': 0.5,   # s, the OBSTACLE is held this long
    'ma_veto': 0.0,       # C2 tall / narrow veto of the deferral candidate
    'ma_tall_near': 21.5,  # mm above the calibrated floor, two neighbouring valid near lanes
    'ma_tall_mid': 23.0,   # mm, two neighbouring valid mid lanes
    'ma_narrow': 22.0,    # mm, one valid zone this high with its valid neighbours ma_narrow_drop lower
    'ma_narrow_drop': 8.0,
    'ma_top': 0.0,        # C6 spread (and level) over the highest ma_lanes of the qualifying mid lanes
    'ma_few': 0.0,        # C8 0 = r42; 1 = few far zones skip the far test AND need the other sensor's full candidate; 2 = plain skip
    'ma_far_min': 4.0,    # (C8) fewer valid uncapped far zones than this: the far test is skipped
    'climb_freeze': 0.0,  # C9 no plateau acceptance / hz_rebase while the R4 climb guard is on and cf_hold_s after it
    'cf_hold_s': 1.0,
    'cf_max_s': 0.0,      # C9b: 0 = no cap; > 0 = one climb episode freezes at most this long (then acceptance resumes until the guard clears)
    'cf_still': 0.0,      # C9c: 1 = no freeze while the pose shows the robot standing (< cf_still_v over ma_speed_s, >= 0.3 s history)
    'cf_still_v': 0.01,   # m/s
    'edge_clear': 0.0,    # C10 (option) leftover edge cell clears up to edge_tol_hi above the accepted level
    'edge_tol_hi': 7.0,
    'ma_hyst': 0.0,       # C3a (option) a running deferral survives ma_hyst_n non-candidate frames
    'ma_hyst_n': 1.0,
    'exit_bump': 0.0,     # C4 (option) exit rule 'bump-in-drop' (EDGEVETO V2)
    'xb_drop': 5.0, 'xb_rise': 8.0, 'xb_side': 6.0, 'xb_flat': 4.0, 'xb_tol': 4.0, 'xb_n': 3.0, 'xb_hold_s': 0.5,
    # round 44 options (off here and in every older profile; PROFILES['r44'] = r43d + them v2); need matahead=1
    'trav': 0.0,          # rule T: a wide, low, flat, continuing raise turns the margin OBSTACLE into RAISED 'trav'
    'trav_lvl': 0.0,      # V1 heights above the accepted floor level (ms_level), not the calibrated floor
    'trav_pitch': 0.0,    # V1 mm per degree of pitch change since the first pitch input added to the heights (0 = off)
    'trav_xcancel': 0.0,  # V5 a cancel on either sensor (this / previous frame) cancels T on both
    'trav_sticky': 0.0,   # V6 a conversion stays on while the same margin OBSTACLE lasts and nothing cancels
    'trav_tag': 0.0,      # V6 REGION TAG: the nearest stored region is tagged traversable when a conversion happens; a tagged region's margin stop stays converted (no live T needed) until a cancel clears every tag or the region is cleared / passed
    'trav_beyond': 0.0,   # a 'beyond' verdict (floor beyond a near raise) is NOT a cancel / is converted when the near ring is wide (T1) and its raise level is below trav_beyond_max (a threshold / strip)
    'trav_beyond_max': 12.0,  # mm, (trav_beyond) near-ring level below which a 'beyond' is a strip, not an object
    'trav_both': 0.0,     # conversion needs the OTHER sensor's T1-T3 (this or the last frame) as well: both sensors must see the wide flat surface
    'trav_raise': 4.0,    # mm, T1 lane raise
    'trav_lanes': 6.0,    # T1 lanes of 8
    'trav_spread': 9.0,   # mm, V3 spread over the highest 7 raised lanes
    'trav_t4_min': 12.0,  # mm, V4 T4 only for a raise level at or above this
    'trav_far_min': 4.0,  # V4 valid uncapped far zones needed (fewer: the other sensor's T1-T3)
    'trav_far_drop': 6.0,  # mm, V4 far median >= level - this
    'trav_near_tol': 4.0,  # mm, V4 near zones within this of the mid level count as 'on it'
    'trav_near_n': 6.0,   # V4 near zones needed
    'surf_bump': 0.0,     # V7 bump standing on an accepted mat -> OBSTACLE 'surf_bump'
    'surf_mm': 10.0,      # mm above the accepted level, two neighbouring lanes
    'surf_n': 1.0,        # frames
    'trav_off': 0.0,      # mm added to every height the round-44 rules see (T, tall / narrow / bump tests, surf_bump): a SWEEP / robustness option, 0 in every profile
    # round 45 options (off here and in every older profile)
    'surf_narrow': 0.0,   # S1 one narrow zone >= sn_hi above the surface level on an accepted mat / while T holds -> OBSTACLE 'surf_narrow'
    'sn_hi': 8.0,         # mm above the surface level
    'sn_drop': 6.0,       # mm both lane neighbours must be lower than the zone
    'sn_n': 2.0,          # consecutive frames
    'trav_thick': 0.0,    # S2 mm above the CALIBRATED floor in two neighbouring lanes at which rule T is not allowed (0 = off)
    # round 47 option (off here and in every older profilev2 CHANGES)
    'sn_loc': 0.0,        # P2 local-contrast narrow bump: a group of 1-3 lanes >= sn_loc mm above the ring's own median (0 = off); needs surf_narrow
    'sn_loc_abs': 0.0,    # 1 = the group's lowest lane must also be >= sn_hi above the level S1 uses (guards a mat corner / oblique exit); needs sn_loc
}
# Round-35 candidate (scored on early bench data = design data)
PROFILES = {
    'r35': {'far_gain': 0.7, 'gauge': 1.0, 'gauge_a': 0.05, 'gauge_ctol': 2.0, 'gauge_rtol': 3.0, 'gauge_n0': 3.0,
            'sig_gate': 11.0, 'caution_T': 6.0, 'ring_min': 3.0, 'gate_hold_s': 0.3,
            'gate_conf_hold_s': 1.0},
    # comparison arm only: the one-frame confirm has 0.2 mm of margin on an empty-floor pair
    'r35fast': {'far_gain': 0.7, 'gauge': 1.0, 'gauge_a': 0.05, 'gauge_ctol': 2.0, 'gauge_rtol': 3.0, 'gauge_n0': 3.0,
                'sig_gate': 11.0, 'caution_T': 6.0, 'ring_min': 3.0, 'fast_T': 14.0,
                'gate_hold_s': 0.3, 'gate_conf_hold_s': 1.0},
}
# Round-36 candidate: r35 + self-calibration support (use with calib=selfcal.calibrate(...))
PROFILES['r36'] = dict(PROFILES['r35'], sig_extrap=1.0, meas_noise=1.0, sig_rel=1.5, speed=1.0, fold=1.0, hshift_mm=4.0,
                       hshift_low_mm=3.0, plane_s=1.0, cov_caution=1.0, win_mm=30.0)
# Round-37 candidate: r36 + the mat-vs-sock rule (use with calib=selfcal.calibrate(...))
PROFILES['r37'] = dict(PROFILES['r36'], matsock=1.0)
# Round-38 candidate: r37 + the reporting contract; D (hz_travel_mm) still to be tuned on driven data
PROFILES['r38'] = dict(PROFILES['r37'], contract=1.0)
# Round-40 candidate: r38 + region memory and the explicit margin rule; the travel/time backstop is off
PROFILES['r40'] = dict(PROFILES['r38'], mem=1.0)
# Round-41 candidate: r40 + start-up storage gate + health re-level + one-sided MAT clearing + the distance coverage flag
PROFILES['r41'] = dict(PROFILES['r40'], startgate=1.0, sg_flush=1.0, relevel=1.0, mem_mat_one=1.0, distflag=1.0)
# Round-42 candidate: r41 + the 'mat ahead' deferral of the margin stop
PROFILES['r42'] = dict(PROFILES['r41'], matahead=1.0)
# Round-43 candidate: r42 + C1 bump stop, C2 tall / narrow veto, C6 top-7 spread, C7 ma_hi 20, C8 few-far-zone rule, C9 climb freeze
PROFILES['r43'] = dict(PROFILES['r42'], bump=1.0, ma_veto=1.0, ma_top=1.0, ma_hi=20.0, ma_few=1.0, climb_freeze=1.0)
# r43c = r43 + C10 (leftover edge cell): kept OFF in r43 (it does not pass every must-hold: the synthetic flush sock fails with or without it); reported as its own arm
PROFILES['r43c'] = dict(PROFILES['r43'], edge_clear=1.0)
# r43b = r43 without C9 (climb freeze), added after the freeze, from bench data: with a sock 8 in past a thin mat at 150 mm/s the
# robot stays pitched < -2 deg on the mat edge, so C9 never releases and the sock's 'beyond' stop is lost (r42 9 frames, r43 0); a fast
# drive goes 5 -> 20 OBSTACLE frames.  Every other bench drive and the held-out audit are identical to r43; C9 is inert in the sim (no pitch).
PROFILES['r43b'] = dict(PROFILES['r43'], climb_freeze=0.0)
# r43d = r43 with C9c: the climb freeze is lifted while the robot stands still (pose < 0.01 m/s over 0.5 s).  bench replay:
# keeps that sock ('beyond' 6 + latched 3, as r42 / r43b) and cuts the climb-then-floor splice stops 181 -> 46 of 660 frames
# (r43 0; 0 of 6 splice runs end OBSTACLE); the fast drive keeps r43's 20 OBSTACLE frames (r43b 5).  Every other bench drive identical.
PROFILES['r43d'] = dict(PROFILES['r43'], cf_still=1.0)
# r44 = r43d + C10 (edge_clear, V8) + rule T (trav, with V1 trav_lvl, V5 trav_xcancel, V6 trav_sticky + trav_tag) + V7 surf_bump
PROFILES['r44'] = dict(PROFILES['r43d'], edge_clear=1.0, trav=1.0, trav_lvl=1.0, trav_xcancel=1.0, trav_sticky=1.0, trav_tag=1.0, surf_bump=1.0)
R43_OPTS = ('bump', 'ma_veto', 'ma_top', 'ma_few', 'climb_freeze', 'edge_clear', 'ma_hyst', 'exit_bump')
R44_OPTS = ('trav', 'trav_lvl', 'trav_xcancel', 'trav_sticky', 'trav_tag', 'trav_beyond', 'trav_both', 'surf_bump')
R45_OPTS = ('surf_narrow', 'trav_thick')
# round 45 variants (r44 + one option set): S1 'r45a'.. = sn_hi in (10, 8, 6) x sn_drop in (6, 4) x sn_n in (3, 2), least sensitive first; S2 alone 'r45m'..'r45o' = trav_thick 20 / 22 / 24;
# S1+S2 combinations: 'r45p'..'r45r' = trav_thick 20 + S1 (sn_hi 10 / 8 / 6, sn_drop 6, sn_n 3); 'r45s' / 'r45t' = trav_thick 22 / 24 + the most sensitive S1 (6, 4, 2).
# 'r45' = the winner of the spec's decision rule = 'r45m' (S2 trav_thick 20: no S1 variant catches one of the bench drives, see the r45 sweep).
R45_S1 = [(hi, dr, n) for hi in (10.0, 8.0, 6.0) for dr in (6.0, 4.0) for n in (3.0, 2.0)]
for _i, (_hi, _dr, _n) in enumerate(R45_S1):
    PROFILES['r45' + 'abcdefghijkl'[_i]] = dict(PROFILES['r44'], surf_narrow=1.0, sn_hi=_hi, sn_drop=_dr, sn_n=_n)
for _i, _th in enumerate((20.0, 22.0, 24.0)):
    PROFILES['r45' + 'mno'[_i]] = dict(PROFILES['r44'], trav_thick=_th)
for _c, _th, _s1 in (('p', 20.0, 'a'), ('q', 20.0, 'e'), ('r', 20.0, 'i'), ('s', 22.0, 'l'), ('t', 24.0, 'l')):
    PROFILES['r45' + _c] = dict(PROFILES['r45' + _s1], trav_thick=_th)
PROFILES['r45'] = dict(PROFILES['r45m'])
# round 46: r45 + the S1 surf_narrow rule at the three settings that helped in round 45 without a false stop: r46h (8, 4, 2), r46k (6, 4, 3), r46l (6, 4, 2).
R46_CANDS = {'h': (8.0, 4.0, 2.0), 'k': (6.0, 4.0, 3.0), 'l': (6.0, 4.0, 2.0)}
for _c, (_hi, _dr, _n) in R46_CANDS.items():
    PROFILES['r46' + _c] = dict(PROFILES['r45'], surf_narrow=1.0, sn_hi=_hi, sn_drop=_dr, sn_n=_n)
PROFILES['r46'] = dict(PROFILES['r46h'])   # the decision-rule winner: the least sensitive candidate that passes all four criteria is r46h
# round 47: r46 + P2 local-contrast narrow bump: r47g (sn_loc 12, abs on), r47h (14, abs on), r47g0 (12, abs off; reference only).
R47_CANDS = {'g': (12.0, 1.0), 'h': (14.0, 1.0), 'g0': (12.0, 0.0)}
for _c, (_loc, _abs) in R47_CANDS.items():
    PROFILES['r47' + _c] = dict(PROFILES['r46'], sn_loc=_loc, sn_loc_abs=_abs)
PROFILES['r47'] = dict(PROFILES['r47h'])   # the decision-rule winner: the less sensitive passing candidate is r47h
# release candidate 1: r47g0 (no abs guard). The guard blocked most of P2's gain (lip groups read +5..+8 mm over the
# level), and the mat-corner case it guarded already stops in r46 (48 of 48 synthetic partial-mat cases). r47g0 passed every round-47 check; cost 1 sim stop
# on the empty 8 mm rug at a crawl (85 -> 84 of 282). 'r47' stays the recorded rule winner.
PROFILES['rc1'] = dict(PROFILES['r47g0'])
# height-noise model: sigma_h (mm) vs expected depth Ze (mm); knots from empty-floor bench data at two spots, robust sd per ring
SIGMA_KNOTS = ((130.0, 0.7), (190.0, 1.1), (250.0, 2.2), (275.0, 2.5), (300.0, 4.2), (320.0, 5.5))
NFLOOR_COLS = 3


def parse_spec(spec) -> Optional[dict]:
    if isinstance(spec, dict):
        kw = dict(DEFAULTS); kw.update(spec)
    else:
        s = (spec or '').replace(' ', '')
        if s.lower() in ('', '0', 'off', 'none', 'false'):
            return None
        kw = dict(DEFAULTS)
        parts = s.split(',')
        if parts[0].lower() in PROFILES:
            kw.update(PROFILES[parts[0].lower()]); parts = parts[1:]
        elif parts[0].lower() in ('1', 'on', 'true'):
            parts = parts[1:]
        if parts:
            for part in parts:
                k_, _, v = part.partition('=')
                if k_ not in DEFAULTS:
                    raise ValueError(f'zone_space: unknown key {k_!r}')
                kw[k_] = float(v)
    for k_, v in kw.items():
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f'zone_space: bad value {k_}={v!r}')
    if kw['H'] <= 0 or kw['n'] < 1 or kw['n2'] < 1 or kw['n'] != int(kw['n']) or kw['n2'] != int(kw['n2']) or kw['gap'] <= 0 \
            or kw['mode2'] not in (0.0, 1.0, 2.0) or kw['offset_max'] < 0 or kw['T0'] <= 0 \
            or not 0.0 <= kw['far_gain'] <= 1.5 or kw['gauge'] not in (0.0, 1.0) or not 0.0 < kw['gauge_a'] <= 1.0 \
            or kw['gauge_max'] <= 0 or kw['gauge_min'] < 3 or kw['sig_gate'] < 0 or kw['caution_T'] < 0 or kw['fast_T'] < 0 \
            or kw['caution_w'] < 1 or kw['caution_w'] > 8 or kw['caution_w'] != int(kw['caution_w']) \
            or kw['caution_nf'] < 1 or kw['caution_nf'] != int(kw['caution_nf']) or kw['xstop'] not in (0.0, 1.0) \
            or kw['imu_delta'] not in (0.0, 1.0) or kw['gauge_far_tol'] <= 0 or not 0 <= kw['ring_min'] <= 8 \
            or kw['gauge_ctol'] <= 0 or kw['gauge_rtol'] <= 0 or kw['gauge_n0'] < 1 or kw['gauge_n0'] != int(kw['gauge_n0']) \
            or kw['gate_hold_s'] < 0 or kw['gate_conf_hold_s'] < 0 \
            or any(kw[f] not in (0.0, 1.0) for f in ('sig_extrap', 'meas_noise', 'speed', 'fold')) \
            or kw['sig_rel'] < 0 or kw['see_mm'] <= 0 or not 0.0 < kw['spd_mid'] <= kw['spd_far'] <= 1.0 or kw['fold_m'] < 0 \
            or kw['fold_s'] < 0 or kw['fold_stab'] <= 0 or kw['fold_max'] <= 0 or kw['fold_total_warn'] <= 0 or kw['hshift_mm'] < 0             or kw['hshift_low_mm'] < 0 or kw['plane_s'] < 0 or kw['plane_min_mm'] <= 0 or kw['plane_rms_mm'] <= 0             or kw['cov_caution'] not in (0.0, 1.0) or kw['win_mm'] < 0 or kw['win_s'] < 0:
        raise ValueError(f'zone_space: bad values {kw}')
    if kw['matsock'] not in (0.0, 1.0) or kw['ms_trim'] not in (0.0, 1.0) or kw['ms_zbase'] not in (0.0, 1.0) \
            or kw['ms_raise'] <= 0 or kw['ms_beyond'] < 0 or kw['ms_flat'] <= 0 or kw['ms_agree'] < 0 or kw['ms_lvl_min'] <= 0 \
            or kw['ms_lvl_max'] <= kw['ms_lvl_min'] or kw['ms_resolve_s'] < 0 or kw['ms_far_cap'] <= 0 \
            or kw['ms_far_raise'] not in (0.0, 1.0) or kw['ms_latch_drop'] not in (0.0, 1.0) \
            or any(kw[f] < 1 or kw[f] != int(kw[f]) for f in ('ms_nobs', 'ms_nplat')):
        raise ValueError(f'zone_space: bad matsock values {kw}')
    if kw['contract'] not in (0.0, 1.0) or (kw['contract'] == 1.0 and kw['matsock'] != 1.0) or kw['hz_single_mm'] <= 0 \
            or kw['hz_travel_mm'] <= 0 or kw['hz_creep_mps'] <= 0 or kw['hz_gap_s'] < 0 or kw['hz_hold_nopose_s'] < 0 \
            or kw['hz_far_guard_mm'] < 0 or kw['hz_rebase_mm'] <= 0 or kw['hz_az_sign'] not in (-1.0, 1.0) \
            or any(kw[f] < 1 or kw[f] != int(kw[f]) for f in ('hz_single_n', 'hz_rebase_n')):
        raise ValueError(f'zone_space: bad contract values {kw}')
    if kw['mem'] not in (0.0, 1.0) or (kw['mem'] == 1.0 and kw['contract'] != 1.0) or kw['mem_margin_mm'] < 0 \
            or kw['mem_err_mm'] < 0 or kw['mem_mat_tol'] < 0 or kw['mem_clear_mm'] <= 0 or kw['mem_pass_mm'] < 0 \
            or kw['mem_unc0_mm'] < 0 or kw['mem_unc_k'] < 0 or kw['mem_jump_m'] <= 0 or kw['mem_jump_rad'] <= 0 \
            or any(kw[f] < 1 or kw[f] != int(kw[f]) for f in ('mem_nobs', 'mem_clear_n', 'mem_cap')):
        raise ValueError(f'zone_space: bad memory values {kw}')
    if any(kw[f] not in (0.0, 1.0) for f in ('startgate', 'relevel', 'mem_mat_one', 'distflag'))             or (kw['mem'] != 1.0 and any(kw[f] == 1.0 for f in ('startgate', 'relevel', 'mem_mat_one', 'distflag')))             or kw['sg_mm'] <= 0 or kw['sg_deg'] <= 0 or kw['sg_flush'] not in (0.0, 1.0) or kw['relevel_rms'] <= 0 or kw['relevel_max'] <= 0 or kw['relevel_off'] <= 0             or not 0.0 < kw['relevel_valid'] <= 1.0 or kw['mem_mat_tol_hi'] < 0 or kw['mem_mat_far'] < 0 or kw['dist_blind_mm'] < 0 or kw['dist_blind_tol_mm'] < 0:
        raise ValueError(f'zone_space: bad round-41 values {kw}')
    if kw['matahead'] not in (0.0, 1.0) or (kw['matahead'] == 1.0 and kw['mem'] != 1.0) or kw['ma_raise'] <= 0 or kw['ma_spread'] < 0 \
            or kw['ma_lo'] < 0 or kw['ma_hi'] < kw['ma_lo'] or kw['ma_far'] not in (0.0, 1.0) or kw['ma_msveto'] not in (0.0, 1.0) or kw['ma_far_drop'] < 0 or kw['ma_far_bump'] < 0 or kw['ma_defer_s'] < 0 \
            or kw['ma_speed'] < 0 or kw['ma_speed_s'] <= 0 or kw['ma_wheel_mm'] < 0 \
            or not 1 <= kw['ma_lanes'] <= 8 or kw['ma_lanes'] != int(kw['ma_lanes']) or kw['ma_persist'] < 1 or kw['ma_persist'] != int(kw['ma_persist']):
        raise ValueError(f'zone_space: bad round-42 values {kw}')
    if any(kw[f] not in (0.0, 1.0) for f in ('bump', 'ma_veto', 'ma_top', 'climb_freeze', 'edge_clear', 'ma_hyst', 'exit_bump')) \
            or kw['ma_few'] not in (0.0, 1.0, 2.0) \
            or (kw['matahead'] != 1.0 and any(kw[f] != 0.0 for f in R43_OPTS)) \
            or kw['bump_raise'] <= 0 or kw['bump_drop'] < 0 or kw['bump_hold_s'] < 0 or kw['bump_n'] < 1 or kw['bump_n'] != int(kw['bump_n']) \
            or kw['ma_tall_near'] <= 0 or kw['ma_tall_mid'] <= 0 or kw['ma_narrow'] <= 0 or kw['ma_narrow_drop'] < 0 \
            or kw['ma_far_min'] < 0 or kw['ma_far_min'] != int(kw['ma_far_min']) or kw['cf_hold_s'] < 0 or kw['cf_max_s'] < 0 or kw['cf_still'] not in (0.0, 1.0) or kw['cf_still_v'] < 0 or kw['edge_tol_hi'] < 0 \
            or kw['ma_hyst_n'] < 1 or kw['ma_hyst_n'] != int(kw['ma_hyst_n']) \
            or kw['xb_drop'] < 0 or kw['xb_rise'] <= 0 or kw['xb_side'] < 0 or kw['xb_flat'] < 1 or kw['xb_tol'] < 0 or kw['xb_n'] < 1 \
            or kw['xb_n'] != int(kw['xb_n']) or kw['xb_hold_s'] < 0:
        raise ValueError(f'zone_space: bad round-43 values {kw}')
    if any(kw[f] not in (0.0, 1.0) for f in R44_OPTS) or (kw['matahead'] != 1.0 and (any(kw[f] != 0.0 for f in R44_OPTS) or kw['trav_pitch'] != 0.0)) \
            or ((kw['trav_lvl'] == 1.0 or kw['trav_xcancel'] == 1.0 or kw['trav_sticky'] == 1.0 or kw['trav_tag'] == 1.0 or kw['trav_beyond'] == 1.0 or kw['trav_both'] == 1.0 or kw['trav_pitch'] != 0.0) and kw['trav'] != 1.0) \
            or kw['trav_raise'] <= 0 or not 1 <= kw['trav_lanes'] <= 8 or kw['trav_lanes'] != int(kw['trav_lanes']) or kw['trav_spread'] < 0 \
            or kw['trav_t4_min'] < 0 or kw['trav_far_min'] < 0 or kw['trav_far_min'] != int(kw['trav_far_min']) or kw['trav_far_drop'] < 0 \
            or kw['trav_beyond_max'] <= 0 or kw['trav_near_tol'] < 0 or not 0 <= kw['trav_near_n'] <= 8 or kw['trav_near_n'] != int(kw['trav_near_n']) \
            or kw['surf_mm'] <= 0 or kw['surf_n'] < 1 or kw['surf_n'] != int(kw['surf_n']) or abs(kw['trav_off']) > 20 or (kw['trav_off'] != 0.0 and kw['trav'] != 1.0 and kw['surf_bump'] != 1.0):
        raise ValueError(f'zone_space: bad round-44 values {kw}')
    if kw['surf_narrow'] not in (0.0, 1.0) or (kw['surf_narrow'] == 1.0 and kw['matahead'] != 1.0) or kw['sn_hi'] <= 0 or kw['sn_drop'] < 0 or kw['sn_n'] < 1 or kw['sn_n'] != int(kw['sn_n'])             or kw['trav_thick'] < 0 or (kw['trav_thick'] > 0 and kw['trav'] != 1.0):
        raise ValueError(f'zone_space: bad round-45 values {kw}')
    if kw['sn_loc'] < 0 or kw['sn_loc_abs'] not in (0.0, 1.0) or (kw['sn_loc'] > 0 and kw['surf_narrow'] != 1.0) or (kw['sn_loc_abs'] == 1.0 and kw['sn_loc'] <= 0):
        raise ValueError(f'zone_space: bad round-47 values {kw}')
    return kw


def zone_dirs(pitch_deg=7.5):
    """(az, el) radians per zone, pins-up mount: rows (zone // 8) are horizontal, columns (zone % 8) vertical, col 0 lowest."""
    z = np.arange(64)
    return np.radians((z // 8 - 3.5) * pitch_deg), np.radians((z % 8 - 3.5) * pitch_deg)


def sigma_h(ze_mm, knots=SIGMA_KNOTS, extrap=False):
    """Height-noise model.  extrap=False: clamped at the end knots (round 34/35).  extrap=True (r36): beyond the
    last knot it grows linearly with the last segment's slope instead of silently clamping (coverage then decides)."""
    x, y = zip(*knots)
    out = np.interp(ze_mm, x, y)
    if extrap:
        slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
        ze = np.asarray(ze_mm, float)
        with np.errstate(invalid='ignore'):
            out = np.where(ze > x[-1], y[-1] + slope * (ze - x[-1]), out)
    return out


def expected_depth(table_mm, H, pitch=0.0, roll=0.0, dH=0.0, az=None, gain=1.0, u=None):
    """Attitude/height-corrected expected floor depth per zone (inverse-depth plane model, see module doc).
    gain: per-zone share of the pitch/roll terms (far ring ~0.7); u: (u0, u1) gauge shift in inverse depth (1/mm), scaled by gain."""
    if az is None:
        az, _ = zone_dirs()
    tilt = math.sin(pitch) / H + math.sin(roll) * np.tan(az) / H
    if u is not None:
        tilt = tilt - (u[0] + u[1] * np.tan(az))
    inv = (1.0 / np.asarray(table_mm, float)) * (H / (H + dH)) - gain * tilt
    with np.errstate(divide='ignore', invalid='ignore'):
        ze = np.where(inv > 0, 1.0 / inv, np.nan)
    return ze


def zone_ground_fwd(table_mm, H, slant, az, sensor_yaw=0.0, az_sign=-1.0, half_deg=3.75):
    """r38 distances.  Per zone: (fp, cosf).  fp = forward distance (mm, along the robot's x axis, from the sensor window) of the
    NEAR edge of the zone's floor footprint: centre ground range G = sqrt((Z_table * slant)^2 - H^2), depression angle
    a = atan(H / G), near edge at a + half_deg (half the 7.5 deg zone pitch) -> H / tan(a + half_deg); times cosf =
    cos(max(0, |world azimuth| - half_deg)) with world azimuth = sensor_yaw + az_sign * az (the zone edge nearest straight ahead).
    Conservative (nearest) for an item at floor level; a tall item's return is nearer still (see _contract: the minimum of both)."""
    t = np.asarray(table_mm, float).reshape(-1)
    hd = math.radians(half_deg)
    with np.errstate(invalid='ignore', divide='ignore'):
        G = np.sqrt(np.maximum((t * slant) ** 2 - H ** 2, 0.0))
        a = np.arctan2(H, G) + hd
        near = np.where(a < math.pi / 2, H / np.tan(np.minimum(a, math.pi / 2 - 1e-6)), 0.0)
    cosf = np.cos(np.maximum(0.0, np.abs(float(sensor_yaw) + az_sign * np.asarray(az, float)) - hd))
    return np.where(np.isfinite(t), near * cosf, np.nan), cosf


def zone_footprint(table_mm, H, slant, az, sensor_xy=(0.0, 0.0), sensor_yaw=0.0, az_sign=-1.0, half_deg=3.75):
    """r40 geometry.  Per zone: the ground footprint as a quadrilateral in base_link (m, (64, 4, 2): near-left, near-right,
    far-right, far-left; NaN where there is no floor reference), the radial near edge rn (mm from the sensor) and the LOWER BOUND of
    the forward distance over the whole footprint, fp_lb = rn * cos(min(90 deg, |world azimuth| + half_deg)) (mm, from the
    sensor window).  r38's zone_ground_fwd uses the azimuth edge NEAREST straight ahead (cos(|waz| - half)), which is the largest
    forward projection of the near edge, not the smallest (89.7 vs 83.1 mm at 100 mm and 30 deg).  The forward
    projection of a footprint is smallest at a near corner, so fp_lb is exact for the quadrilateral.  The far edge uses
    a - half_deg (capped at 2 m when that ray does not meet the floor)."""
    t = np.asarray(table_mm, float).reshape(-1)
    hd = math.radians(half_deg)
    with np.errstate(invalid='ignore', divide='ignore'):
        G = np.sqrt(np.maximum((t * slant) ** 2 - H ** 2, 0.0))
        a = np.arctan2(H, G)
        rn = np.where(a + hd < math.pi / 2, H / np.tan(np.minimum(a + hd, math.pi / 2 - 1e-6)), 0.0)
        rf = np.where(a - hd > 1e-3, H / np.tan(np.maximum(a - hd, 1e-3)), 2000.0)
        rf = np.minimum(rf, 2000.0)
    waz = float(sensor_yaw) + az_sign * np.asarray(az, float)
    cos_lb = np.cos(np.minimum(math.pi / 2, np.abs(waz) + hd))
    fp_lb = np.where(np.isfinite(t), rn * cos_lb, np.nan)
    q = np.full((len(t), 4, 2), np.nan)
    for k, (r_, s_) in enumerate(((rn, -1.0), (rn, 1.0), (rf, 1.0), (rf, -1.0))):
        q[:, k, 0] = sensor_xy[0] + r_ / 1000.0 * np.cos(waz + s_ * hd)
        q[:, k, 1] = sensor_xy[1] + r_ / 1000.0 * np.sin(waz + s_ * hd)
    q[~np.isfinite(t)] = np.nan
    return q, rn, fp_lb, cos_lb


REPORT_VERSION = 'zone_space.r40/1'      # r40 report schema version (Result.report_version)
REPORT_VERSION_41 = 'zone_space.r41/1'   # reported instead of it only when a round-41 option is on (r40 reports stay bit-identical)
REPORT_VERSION_42 = 'zone_space.r42/1'   # reported only when matahead is on
REPORT_VERSION_43 = 'zone_space.r43/1'   # reported only when a round-43 option is on
REPORT_VERSION_44 = 'zone_space.r44/1'   # reported only when a round-44 option is on
REPORT_VERSION_45 = 'zone_space.r45/1'   # reported only when a round-45 option is on


def _hull(p):
    """convex hull (monotone chain) of (n, 2) points -> (k, 2), counter-clockwise."""
    p = np.unique(np.asarray(p, float).reshape(-1, 2), axis=0)
    if len(p) <= 2:
        return p
    pts = sorted(map(tuple, p))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1], float)


def _bb_hit(a, b, tol):
    return a[0] <= b[1] + tol and b[0] <= a[1] + tol and a[2] <= b[3] + tol and b[2] <= a[3] + tol


def _bb_of(v):
    return (float(v[:, 0].min()), float(v[:, 0].max()), float(v[:, 1].min()), float(v[:, 1].max()))


def _cell_add(reg, z, verts, hs):
    """add a footprint observation of zone z (vertices, odometry m) and its heights to a region: the cell is the convex hull of
    every footprint of that zone that saw the raise (a union: conservative), heights kept for the MAT match."""
    cell = reg['cells'].get(z)
    if cell is None:
        cell = reg['cells'][z] = dict(v=_hull(verts), hs=list(hs))
    else:
        cell['v'] = _hull(np.vstack([cell['v'], verts])); cell['hs'] = (cell['hs'] + list(hs))[-30:]
    cell['bb'] = _bb_of(cell['v'])
    _region_bb(reg)


def _cell_h(cell):
    """robust maximum of a cell's heights (median of the top 3): a mat-edge footprint first reads low (partly on the mat)."""
    hs = sorted(cell['hs'])
    return float(np.median(hs[-3:])) if len(hs) >= 3 else float(hs[-1])


def _region_bb(reg):
    bbs = [c['bb'] for c in reg['cells'].values()]
    reg['bb'] = (min(b[0] for b in bbs), max(b[1] for b in bbs), min(b[2] for b in bbs), max(b[3] for b in bbs))


def _region_verts(reg):
    return _hull(np.vstack([c['v'] for c in reg['cells'].values()]))


def _to_robot(v, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = v[:, 0] - x, v[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)


def _contains(quad, verts):
    """every vertex of `verts` inside the convex quadrilateral `quad` (either winding)."""
    q = np.asarray(quad, float)
    if not np.isfinite(q).all():
        return False
    sgn = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        cr = (b[0] - a[0]) * (verts[:, 1] - a[1]) - (b[1] - a[1]) * (verts[:, 0] - a[0])
        sgn.append(cr)
    S = np.array(sgn)
    return bool(np.all(S >= -1e-12) or np.all(S <= 1e-12))


def _poly_dist0(v):
    """distance from the origin to the convex polygon v (0 inside)."""
    v = np.asarray(v, float)
    if len(v) >= 3:
        cr = [(v[(i + 1) % len(v), 0] - v[i, 0]) * (0 - v[i, 1]) - (v[(i + 1) % len(v), 1] - v[i, 1]) * (0 - v[i, 0]) for i in range(len(v))]
        if all(c >= 0 for c in cr) or all(c <= 0 for c in cr):
            return 0.0
    best = float(np.min(np.hypot(v[:, 0], v[:, 1])))
    for i in range(len(v)):
        a, b = v[i], v[(i + 1) % len(v)]
        ab = b - a
        L = float(ab @ ab)
        if L > 0:
            u = max(0.0, min(1.0, float(-(a @ ab)) / L))
            best = min(best, float(np.hypot(*(a + u * ab))))
    return best


def planner_vmax(d_safe_mm, a_mps2=0.5, tau_s=0.4, margin_mm=40.0):
    """r40 planner reference (module doc ROUND 40): the largest speed (m/s) from which the robot still stops margin_mm before a
    point d_safe_mm ahead (conservative clearance at the CURRENT pose), with end-to-end latency tau_s (sensor integration +
    detector + transport + controller + actuator, measured, counted once) and braking a_mps2:
        v_max = sqrt((a*tau)^2 + 2a*max(0, d_safe - m)) - a*tau.
    With the r40 margin rule the detector itself reports OBSTACLE at d_safe <= margin; the planner adds its own stopping margin m
    (default 0 here would stop exactly at the detector's margin; pass the planner's own)."""
    if d_safe_mm is None:
        return float('inf')
    d = max(0.0, (float(d_safe_mm) - float(margin_mm)) / 1000.0)
    at = a_mps2 * tau_s
    return math.sqrt(at * at + 2.0 * a_mps2 * d) - at


def planner_need_mm(v_mps, a_mps2=0.5, tau_s=0.4, margin_mm=40.0):
    """distance (mm) a robot at v_mps needs to stop margin_mm short (the inverse of planner_vmax)."""
    return 1000.0 * (v_mps * tau_s + v_mps ** 2 / (2.0 * a_mps2)) + margin_mm


class PlannerRef:
    """r40 reference planner (the reference planner; the detector never sets a speed).  Per control step, from the latest
    ROBOT-LEVEL report (combine()) and whether odometry is valid:
      - no pose, or level FAULT/OBSTACLE -> stop (v = 0);  OBSTACLE 'unresolved_at_margin' starts the give-up timer: after
        give_up_s stopped there the state is 'replan' (back off / route around: the region stays remembered, so driving straight
        on is never allowed; a MAT accepted meanwhile clears it and the report turns RAISED/CLEAR again);
      - RAISED with a distance d: v <= planner_vmax(d), and v NEVER INCREASES while the report stays RAISED (no oscillation on a
        jumping live distance); below v_min (minimum controllable speed) -> stop;
      - CLEAR / MAT: v <= v_clear = planner_vmax(detect_mm) (the validated detection range for the required objects: at
        a 0.5 m/s^2, tau 0.5 s, margin 20 mm, 0.3 m/s needs 260 mm), and at most v_cruise.
    margin_mm (planner's own, default 20 mm) is kept short of the reported conservative distance on top of the detector's margin
    rule (with 0 the robot moving at planner_vmax(rd) uses up the detector's 40 mm braking after the OBSTACLE arrives).
    Expected behaviour: a stop at the margin before every thick-mat edge whose plateau is not accepted in time (known limit:
    the thick-mat climb needs IMU pitch)."""

    def __init__(self, v_cruise=0.3, a_mps2=0.5, tau_s=0.4, margin_mm=20.0, detect_mm=260.0, v_min=0.02, give_up_s=3.0,
                 fault_stop=True):
        self.v_cruise, self.a, self.tau, self.m, self.v_min, self.give_up_s = v_cruise, a_mps2, tau_s, margin_mm, v_min, give_up_s
        self.fault_stop = fault_stop   # FAULT (health) = stop: the planner's call; False = act on the hazard alone
        self.v_clear = min(v_cruise, planner_vmax(detect_mm, a_mps2, tau_s, margin_mm))
        self.v_hold = None
        self.stop_since = None
        self.state = 'go'

    def command(self, rep, t, pose_ok=True):
        lv = rep.get('level') if isinstance(rep, dict) else getattr(rep, 'level', None)
        hz = rep.get('hazard') if isinstance(rep, dict) else getattr(rep, 'hazard', None)
        why = rep.get('hazard_why') if isinstance(rep, dict) else getattr(rep, 'hazard_why', None)
        rd = rep.get('raised_dist_mm') if isinstance(rep, dict) else getattr(rep, 'raised_dist_mm', None)
        if not pose_ok or (lv == 'FAULT' and self.fault_stop) or lv == 'OBSTACLE' or hz == 'OBSTACLE' or lv is None:
            self.v_hold = None         # a released stop starts again from planner_vmax(d) (something was resolved)
            if hz == 'OBSTACLE' and why == 'unresolved_at_margin':
                self.stop_since = t if self.stop_since is None else self.stop_since
                self.state = 'replan' if t - self.stop_since >= self.give_up_s else 'stopped'
            else:
                self.state = 'stopped'
            return 0.0
        self.stop_since = None
        if hz == 'RAISED':
            v = min(self.v_clear, planner_vmax(rd, self.a, self.tau, self.m)) if rd is not None else self.v_min
            self.v_hold = v if self.v_hold is None else min(self.v_hold, v)
            self.state = 'creep'
            return 0.0 if self.v_hold < self.v_min else self.v_hold
        self.v_hold = None
        self.state = 'go'
        return self.v_clear


def planner_margin_mm(v_mps=0.05, tau_s=0.5, a_mps2=0.5, margin_mm=25.0):
    """The planner side of the r38 contract (module doc): v*tau + v^2/(2a) + margin, mm.  A RAISED report is safe to approach
    while  planner_margin_mm(v, tau) + resolve_mm < raised_dist_mm  (resolve_mm = travel left before the backstop decides)."""
    return 1000.0 * (v_mps * tau_s + v_mps ** 2 / (2.0 * a_mps2)) + margin_mm


LEVELS = ('CLEAR', 'MAT', 'RAISED', 'FAULT', 'OBSTACLE')       # r38 robot-level precedence, worst last


def combine(results, now=None, stale_s=0.5):
    """r38 robot-level report from the per-sensor Results (contract on): the WORST of them, precedence OBSTACLE > FAULT > RAISED >
    MAT/CLEAR; distances are the minimum.  A report older than stale_s at `now` (same clock as process(t)), or a missing one
    (None), counts as health 'stale' (FAULT)."""
    lv, hz, hl, fc, rd, od = [], [], [], [], [], []
    for r in results:
        if r is None or r.level is None:
            lv.append('FAULT'); hl.append('stale'); hz.append(None); fc.append('unknown'); continue
        health = r.health
        if now is not None and r.report_t is not None and now - r.report_t > stale_s:
            health = 'stale'
        lev = r.level if not (health == 'stale' and r.level != 'OBSTACLE') else 'FAULT'
        lv.append(lev); hl.append(health); hz.append(r.hazard); fc.append(r.floor_class)
        if r.raised_dist_mm is not None:
            rd.append(r.raised_dist_mm)
        if r.obstacle_dist_mm is not None:
            od.append(r.obstacle_dist_mm)
    hzr = ('CLEAR', 'RAISED', 'OBSTACLE')
    hzs = [h for h in hz if h is not None]
    return dict(level=max(lv, key=LEVELS.index) if lv else 'FAULT',
                hazard=max(hzs, key=hzr.index) if hzs else None,
                health='ok' if hl and all(h == 'ok' for h in hl) else ','.join(h for h in hl if h != 'ok') or 'stale',
                floor_class='mat' if 'mat' in fc else ('unknown' if 'unknown' in fc or not fc else 'floor'),
                raised_dist_mm=min(rd) if rd else None, obstacle_dist_mm=min(od) if od else None, levels=tuple(lv))


_combine_r38 = combine          # (combine42 calls this alias, so a caller may bind the name 'combine' to combine42 without recursion)


def combine42(results, now=None, stale_s=0.5):
    """r42 R3 robot-level report: combine() (the worst of the sensors) plus the mat-ahead rule.  RAISED hazard_why 'mat_ahead' is shown only
    if every sensor is fresh and is in deferral (RAISED 'mat_ahead'), CLEAR / MAT, or RAISED for another reason (no margin condition); a
    sensor OBSTACLE for any reason (its own margin stop, an object rule, 'mat_unconfirmed') makes the robot level OBSTACLE with that sensor's
    why; a missing / stale sensor next to a deferral gives OBSTACLE 'mat_unconfirmed'.  Adds 'hazard_why' and 'mat_ahead' to combine()'s dict."""
    out = _combine_r38(results, now=now, stale_s=stale_s)
    fresh = [r for r in results if r is not None and r.level is not None
             and not (now is not None and r.report_t is not None and now - r.report_t > stale_s)]
    obs = [r for r in fresh if r.hazard == 'OBSTACLE']
    defer = [r for r in fresh if r.hazard == 'RAISED' and r.hazard_why in ('mat_ahead', 'trav')]      # r44: 'trav' (rule T) is treated like a deferral
    why = None
    if any(r is not None and r.hazard == 'OBSTACLE' for r in results):      # an OBSTACLE report counts stale or not (as combine())
        why = next((r.hazard_why for r in results if r is not None and r.hazard == 'OBSTACLE'), None)
    elif defer:
        if len(fresh) < len(results):
            out['hazard'] = 'OBSTACLE'; out['level'] = 'OBSTACLE'; why = 'mat_unconfirmed'
            od = [r.raised_dist_mm for r in defer if r.raised_dist_mm is not None]
            out['obstacle_dist_mm'] = min(od) if od else out.get('obstacle_dist_mm')
        else:
            why = 'mat_ahead' if any(r.hazard_why == 'mat_ahead' for r in defer) else 'trav'
    else:
        why = next((r.hazard_why for r in fresh if r.hazard == 'RAISED'), None)
    out['hazard_why'] = why
    out['mat_ahead'] = bool(why == 'mat_ahead')
    return out


class Result:
    __slots__ = ('stop', 'evidence', 'confirmed', 'hot', 'height_mm', 'state', 'cold', 'latched', 'nearest_x_m', 'offset_mm', 'valid_share',
                 'caution', 'caution_mm', 'slow', 'fast', 'gauge_deg', 'att_fault', 'ring_blind', 'tilt_caution',
                 # round 36 (None unless the r36 options / a calib are in use)
                 'speed_scale', 'lookahead_mm', 'cov_lack', 'needs_service', 'recal_needed', 'recal_suggest', 'fold_deg',
                 # design rule: the detector REPORTS what it can see; the planner decides the speed)
                 'confidence', 'mount_moved', 'cov_see', 'cov_holes', 'cov_rings', 'cov_lanes', 'lookahead_ring',
                 'lookahead_floor_mm', 'window_obstructed', 'window_zones',
                 # round 37 (None unless matsock is on)
                 'floor_state', 'floor_why', 'floor_lanes', 'plateau_mm', 'mat_explained', 'mat_explains_shift', 'r36_evidence',
                 # round 38 (None unless contract is on)
                 'hazard', 'hazard_why', 'floor_class', 'floor_level_mm', 'health', 'level', 'raised_dist_mm', 'obstacle_dist_mm',
                 'resolve_mm', 'backstop_mode', 'backstop_mm', 'far_only', 'capped_zones', 'hz_lookahead_mm', 'report_t',
                 # round 40 (None unless mem is on)
                 'report_version', 'regions', 'region_events', 'n_candidates', 'mem_full', 'mem_overflow', 'pose_valid',
                 # round 41 (None unless the matching option is on)
                 'startup_gate', 'dist_unobserved',
                 # round 42 (None unless matahead is on)
                 'mat_ahead', 'mat_ahead_mm', 'mat_ahead_n', 'mat_deferred', 'mat_defer_s',
                 # round 43 (None unless a round-43 option is on)
                 'mat_full', 'mat_full_recent', 'mat_relaxed', 'mat_veto', 'climb_frozen', 'bump_on',
                 # round 44 (None unless a round-44 option is on)
                 'trav', 'trav_t', 'trav_cancel_recent', 'trav_t123_recent', 'surf_bump',
                 # round 45 (None unless a round-45 option is on)
                 'surf_narrow')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class ZoneSpaceDetector:
    """State contract : `stop` is True whenever the detector cannot vouch for the floor ahead:
       evidence (a confirmed zone), a held stop (latch), or state != 'ok'.  state: 'warming' (cold start running), 'refused'
       (floor disagrees with the table; re-checked continuously and cleared after cold_s of agreement), 'unknown' (this frame's
       input is unusable: bad time, bad attitude, too few valid floor returns)."""

    def __init__(self, table_mm, spec='on', sensor_xy=(0.1745, 0.0), sensor_yaw=0.0, zone_az=None, footprint_r=0.1745, calib=None):
        """calib (round 36): a selfcal.Calib.  If table_mm is None its table is used.  Its per-zone noise sd / sigma q90 are used
        only with meas_noise / sig_rel on; health 'service' makes the state 'unknown' (needs_service); 'degraded' caps
        speed_scale at spd_far (speed on)."""
        kw = parse_spec(spec)
        if kw is None:
            raise ValueError('zone_space: spec is off')
        if calib is not None and getattr(calib, 'H', None) is not None:
            # the table was measured at the calibration's height; never judge it with the 67 mm default.
            # The NOMINAL height is used, not H + the fitted dH: dH is a bounded (+-5 mm) fit term that often sits at its bound
            # (it absorbs template mismatch: up to +5.0 on one sensor), and using it moved a borderline catch below
            # the 80 % line in round-36 V1.  A real height change is caught by accept_update (absolute H + dH) and hshift.
            kw = dict(kw, H=float(calib.H))
        self.kw = kw
        est = np.zeros(64, bool)
        unc = np.zeros(64)
        if table_mm is not None and calib is not None and getattr(calib, 'ref_table', None) is not None and \
                getattr(calib, 'table', None) is not None and \
                np.array_equal(np.asarray(table_mm, float).reshape(-1), np.asarray(calib.table, float).reshape(-1), equal_nan=True):
            table_mm = None            # the caller passed the calibration's own table: use its full reference (no silent holes)
        if table_mm is None:
            if calib is None:
                raise ValueError('zone_space: no table and no calib')
            ref = getattr(calib, 'ref_table', None)
            table_mm = calib.table if ref is None else ref
            if ref is not None and getattr(calib, 'ref_src', None) is not None:
                # zones whose floor reference is only a plane estimate (dropped at calibration; selfcal.fill_refs): judged with
                # their threshold raised by ref_unc, never used to learn tilt/height
                est = np.array([x == 'plane' for x in calib.ref_src], bool)
                unc = np.nan_to_num(np.asarray(calib.ref_unc, float).reshape(64), nan=0.0) if calib.ref_unc is not None else unc
        self.est = est
        self.unc = np.where(est, unc, 0.0)
        prov = getattr(calib, 'provenance', None)
        hinfo = getattr(calib, 'health_info', None) or {}
        # 'provisional' confidence: no heading evidence, a provisional update, a central block or a lane without a trusted reference,
        # or a height fit at its bound (reported; the detector still runs).  A plain table (no calib) is provisional too.
        self.cal_prov = calib is None or bool((prov is not None and prov.get('kind') != 'turned') or hinfo.get('provisional')
                                              or hinfo.get('central_block') or hinfo.get('lane_holes') or hinfo.get('dH_at_bound'))
        if calib is not None and prov is None and not hinfo:
            self.cal_prov = False      # a minimal stand-in (tests): nothing known against it
        nan64 = np.full(64, np.nan)
        nsd = None if calib is None else calib.noise_sd
        q90 = None if calib is None else calib.sig_q90
        self.zsd = np.nan_to_num(np.asarray(nan64 if nsd is None else nsd, float).reshape(64), nan=0.0)
        self.q90 = np.asarray(nan64 if q90 is None else q90, float).reshape(64)
        self.health = None if calib is None else calib.health
        fd = None if calib is None else calib.fold_deg
        self.fold_tot = np.array((0.0, 0.0) if fd is None else fd, float)
        t = np.asarray(table_mm, float).reshape(64)
        col = np.arange(64) % 8
        self.floor = np.isfinite(t) & (t > 0) & (col < NFLOOR_COLS)
        self.table = np.where(self.floor, t, np.nan)
        self.ring = col
        self.az = zone_dirs()[0] if zone_az is None else np.asarray(zone_az, float).reshape(64)
        self.sensor_xy = (float(sensor_xy[0]), float(sensor_xy[1]))
        self.sensor_yaw = float(sensor_yaw)
        self.footprint_r = float(footprint_r)
        self.gain = np.where(col == 2, kw['far_gain'], 1.0)
        self.est &= self.floor
        self.gfloor = self.floor & ~self.est      # zones with a measured reference: the only ones tilt/height/cold checks learn from
        # coverage the calibration itself had (r36 cov_caution): a zone could see see_mm at calibration if its threshold at the
        # table depth (with the measured noise and the reference uncertainty) was <= see_mm.  Rings / lanes that could, and now
        # cannot, are a caution; ones that never could only shorten the reported look-ahead (design rule: a sensor pointed up is not
        # reported as permanently slow).
        self._cov_baseline()
        el = zone_dirs()[1]
        self.slant = np.sqrt(1.0 + np.tan(self.az) ** 2 + np.tan(el) ** 2)   # slant range / perpendicular depth per zone
        if kw['contract'] == 1.0:      # r38: per-zone forward distance factors (zone_ground_fwd); front = footprint_r ahead of base_link
            self.hz_fp, self.hz_cos = zone_ground_fwd(self.table, kw['H'], self.slant, self.az, self.sensor_yaw, kw['hz_az_sign'])
            self.hz_front_mm = 1000.0 * (self.sensor_xy[0] - self.footprint_r)
            self.hz_capped = self.floor & (self.ring == NFLOOR_COLS - 1) & (np.nan_to_num(self.table, nan=0.0) > kw['ms_far_cap'])
            fpo = np.where(self.floor & ~self.est & ~self.hz_capped, self.hz_fp, np.nan)
            self.hz_look = float(np.nanmax(fpo)) + self.hz_front_mm if np.isfinite(fpo).any() else None
        if kw['mem'] == 1.0:           # r40: footprint quads (base_link, m) and the lower-bound forward distances (zone_footprint)
            self.m_quad, self.m_rn, self.m_fp, self.m_cos = zone_footprint(self.table, kw['H'], self.slant, self.az, self.sensor_xy,
                                                                           self.sensor_yaw, kw['hz_az_sign'])
            # r41 G4: a lane is INNER (centre strip) when the nearest floor footprint of its near + mid zones is farther than
            # dist_blind_mm from the robot front, or it sees no floor at all: an item there is seen late
            fpl = np.where(np.isfinite(self.m_fp), self.m_fp + self.hz_front_mm, np.inf).reshape(8, 8)[:, :2].min(1)
            self.inner_lane = fpl > kw['dist_blind_mm']
        self.reset()

    def _cov_baseline(self):
        """rings / lanes that can see see_mm at the table depth (the calibration, or the latest fold: an accepted new pose)."""
        kw = self.kw
        with np.errstate(invalid='ignore'):
            thr0 = np.maximum(kw['T0'], kw['k'] * sigma_h(self.table, extrap=kw['sig_extrap'] == 1.0))
            if kw['meas_noise'] == 1.0:
                thr0 = np.maximum(thr0, kw['k'] * self.zsd)
            cal_see = self.floor & (thr0 + self.unc <= kw['see_mm'])
        self.cal_ring = [int((cal_see & (self.ring == r)).sum()) >= max(1.0, kw['ring_min']) for r in range(NFLOOR_COLS)]
        self.cal_lane = [bool(cal_see[l * 8] or cal_see[l * 8 + 1]) for l in range(8)]

    def reset(self):
        self._reset_runs()
        self.last_t = None
        self.last_frame = None
        self._restart_cold()
        self.offset = np.zeros(NFLOOR_COLS)
        self.latch = []            # list of (x_odom, y_odom, t_confirmed)
        self.latch_until = None    # no-pose latch end time
        self.low_since = None      # time the valid-return share first fell below min_valid
        self.gu = None             # gauge state (u0, u1), inverse depth 1/mm, or None before the first quiet fit
        self.gimu = None           # IMU (pitch, roll) smoothed with the gauge's filter, at the gauge updates
        self.xbad_since = None     # time IMU and gauge started to disagree
        self.att_fault = False
        self.ring_low = [None] * NFLOOR_COLS
        self.g0 = []               # candidate first fits
        self.gbig_since = None     # time fits started implying more than gauge_max
        self.gbig_last = None      # time of the latest fit beyond gauge_max
        self.tilt_fit = None
        self.tbig_since = None     # same, for fits the gauge may not use (something raised): a slow-down, not 'unknown'
        self.tbig_last = None
        self.gbig_on = False       # the previous frame was 'unknown' from a quiet out-of-range tilt
        self.cov_low = [None] * NFLOOR_COLS   # r36: time each ring started lacking coverage
        self.last_pose = None      # r36 fold-in: previous pose; open fold window [t0, metres, gauge at start]; last accepted fit
        self.fw = None
        self.fw_bad = None
        self.gacc_t = None
        self.fold_n = 0
        self.hs_since = None       # r36: time an even height shift of the near + mid rings was first seen
        self._reset_r36_timers()
        self._ms_reset()
        self.clear_regions()

    def clear_regions(self):
        """r40: forget every remembered region (the caller's explicit recovery after a pose reset, or a new run).  The detector
        itself never forgets an unresolved region by time, turn-away or a sensor clock rewind."""
        self.m_regions = []        # list of region dicts (see _mem40)
        self.m_next_id = 1
        self.m_pose = None         # last valid pose (x, y, yaw)
        self.m_invalid = False     # a pose reset (or a first pose after regions stored without one): stored geometry is void
        self.m_cbuf = []           # recent (8, 3) heights above the accepted level (r40's own height-caution windows)
        self.m_overflow = 0
        self.m_frame = 0
        self.m_p0 = None           # r41 G1: the first pose given since the (re-)arm; the robot has 'moved' once the pose leaves it
        self.m_moved = False       # r41 G1: sticky until clear_regions() / reset() re-arms the start gate
        self.m_gate_seen = False   # r41 G1: the gate has opened (the caution history is flushed on that frame with sg_flush)
        self.m_ma_n = 0            # r42 R1: consecutive mat-ahead candidate frames
        self.m_ma_t0 = None        # r42 R2: time of the first deferred frame of the running deferral (None = none)
        self.m_ph = []             # r42 R4: recent (t, x, y) poses
        self.m_wh = []             # r42 R4: recent (t, left, right) wheel travels
        self.m_bump_n = 0          # r43 C1: consecutive bump frames
        self.m_bump_until = None   # r43 C1: the OBSTACLE 'bump' is held until this time
        self.m_full_prev = False   # r43 C8: this sensor's full candidate in the previous frame
        self.m_peer = None         # r43 C8: process(peer_full=) of the current frame
        self.m_ma_gap = 0          # r43 C3a: non-candidate frames since the last candidate frame of a running deferral
        self.m_ma_relaxed = False  # r43 C8: the last candidate frame was 'relaxed'
        self.m_c9_wh = []          # r43 C9: recent (t, left, right) wheel travels (its own window, the r42 one is untouched)
        self.m_c9_last = None      # r43 C9: time the R4 climb guard was last on
        self.m_c9_t0 = None        # r43 C9b: start of the running freeze episode
        self.m_c9_frz = False      # r43 C9: the freeze actually applied this frame (after C9b / C9c)
        self.m_c9_now = False      # r43 C9: plateau acceptance / hz_rebase are frozen this frame
        self.m_xb_n = 0            # r43 C4: consecutive exit-bump frames
        self.m_xb_until = None     # r43 C4: held until this time
        self.m_tr_prev_cancel = False  # r44: this sensor's own cancel (TALL / NARROW / bump / beyond / single) in the previous frame
        self.m_tr_prev_t123 = False    # r44: T1-T3 held on this sensor in the previous frame
        self.m_tr_prev_T = False       # r44: T (incl. T4) held in the previous frame
        self.m_tr_stick = False        # r44 V6: the conversion ran on a margin OBSTACLE in the previous frame
        self.m_tr_peer = (False, False)  # r44: process(peer_trav=) of the current frame (other sensor: cancel recent, T1-T3 recent)
        self.m_tr_surf_n = 0           # r44 V7: consecutive surface-bump frames
        self.m_sn_n = 0                # r45 S1: consecutive surf_narrow frames
        self.m_tr_p0 = None            # r44 V1: first pitch input

    def _ms_reset(self):
        """r37 mat-vs-sock state: the accepted floor level per (lane, ring) relative to the calibrated floor, and the counters."""
        self.ms_level = np.zeros((8, NFLOOR_COLS))
        self.ms_nplat = 0
        self.ms_nobs = 0
        self.ms_rs = None          # time a near zone first read raised without a plateau (backstop)
        self.ms_hist = []          # recent (8, 2) near/mid heights relative to the current level (plateau candidates)
        self.ms_prev = 'clear'
        self.ms_ep = None          # start time of the current raised / obstacle episode (latch points of a mat edge)
        self.ms_n_acc = 0          # plateaus accepted since reset (report / tests)
        # r38 contract state (unused unless contract is on)
        self.hz_single = np.zeros(8, int)   # per lane: frames in a row of the single-lane 'floor beyond' signature
        self.hz_ep = None          # start time of the unresolved near/mid episode (travel backstop)
        self.hz_last_un = None     # last time something near/mid was unresolved (episode survives gaps <= hz_gap_s)
        self.hz_trav = 0.0         # mm of forward odometry since the episode started
        self.hz_nup = 0            # frames of the episode that showed the raise
        self.hz_cov_since = None   # time the near/mid returns were first lost while raised
        self.hz_pose = None        # previous pose (own copy: _fold owns last_pose)
        self.hz_latch = []         # OBSTACLE footprint points (x, y) in the odometry frame
        self.hz_hold_until = None  # no-pose OBSTACLE hold end time
        self.hz_rb = []            # recent (near, mid) median deficits below the accepted level (re-baseline)
        self.hz_n_rej = 0          # plateau acceptances refused by the far-ring guard (report / tests)
        self.hz_n_rb = 0           # re-baselines (report / tests)
        self.hz_prev = 'CLEAR'     # previous hazard
        self.hz_rd = None          # last raised distance (reported through a gap of the episode)
        self.hz_od = None          # last obstacle distance (held OBSTACLE without zones in view)
        self.hz_refused = False

    def _reset_r36_timers(self):
        """r36 time-based state : restarted on reset and on a clock rewind, so a board restart
        can not suppress coverage / height protection until the clock passes its old value.  Only called in r36 (speed=1): r35's
        own timers (ring_low, xbad_since) keep their round-35 behaviour there."""
        self.cov_low = [None] * NFLOOR_COLS
        self.lane_low = [None] * 8
        self.hs_since = None
        self.pm_since = None       # time the moved-floor-plane signature was first seen
        self.win_since = None      # time a target closer than win_mm to the window was first seen
        self.fw = None
        self.fw_bad = None
        self.gacc_t = None
        self.last_pose = None
        if self.kw['speed'] == 1.0:
            self.ring_low = [None] * NFLOOR_COLS
            self.xbad_since = None

    def _reset_runs(self):
        self.run = np.zeros(64, int)
        self.run_two = np.zeros(64, bool)
        self.run_conf = np.zeros(64, bool)
        self.run_nconf = np.zeros(64, bool)   # confirmed by the n-frame rule (what may latch)
        self.obs_t = np.full(64, -np.inf)    # time of each zone's latest reading that was not sigma-gated
        self.tbig_since = self.tbig_last = None   # the slow-down tilt timer restarts with the runs ; the 'unknown'
        # tilt timer does not: a frame gap must not clear an 'unknown' that has already qualified
        self.hbuf = []             # caution: recent floor heights (same restart rules as the runs)

    def _restart_cold(self):
        self.cold = 'warming' if self.kw['cold_s'] > 0 else 'ok'
        self.cold_hist = []        # (t, ring medians) of recent frames
        self.cold_zbuf = []        # r41 G2: (t, per-zone heights) of the same frames
        self.rl_ok = False         # r41 G2: a planar start seat is accepted for the HEALTH check (refused -> ok); never used elsewhere
        self.rl_info = None

    def _moved_update(self, pose):
        """r41 G1 / G2: has the robot first moved?  A pose is given and has left the first pose by > sg_mm, or its yaw by > sg_deg.
        Without a pose the robot never 'moved' (the gate stays on).  Sticky until clear_regions() / reset() re-arms it."""
        if self.m_moved or pose is None:
            return
        try:
            px, py, pyaw = (float(v) for v in pose)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pyaw)):
            return
        if self.m_p0 is None:
            self.m_p0 = (px, py, pyaw)
            return
        dyaw = abs((pyaw - self.m_p0[2] + math.pi) % (2.0 * math.pi) - math.pi)
        if math.hypot(px - self.m_p0[0], py - self.m_p0[1]) > self.kw['sg_mm'] / 1000.0 or dyaw > math.radians(self.kw['sg_deg']):
            self.m_moved = True

    def _relevel_fit(self, t, ze):
        """r41 G2: per-zone medians of the window's heights (a zone counts if valid in at least half the frames), plane fit
        h = a + gain * Ze * (b + c * tan az) (offset + pitch + roll) over the non-capped measured-reference floor zones of ALL three
        rings.  Accepted if the share of valid zones >= relevel_valid, rms <= relevel_rms, the largest zone residual <=
        relevel_max and |a| <= relevel_off.  Returns (accepted, info); info also carries the largest |plane| (reported)."""
        kw = self.kw
        Z = np.array([z for _, z in self.cold_zbuf], float)                      # (frames, 64)
        elig = self.gfloor & ~self.hz_capped
        nel = int(elig.sum())
        cnt = np.isfinite(Z).sum(0)
        zm = np.full(64, np.nan)
        for z in np.flatnonzero(cnt * 2 >= len(Z)):
            zm[z] = float(np.median(Z[np.isfinite(Z[:, z]), z]))
        m = elig & np.isfinite(zm) & np.isfinite(ze)
        n = int(m.sum())
        info = dict(n=n, n_elig=nel, ok=False, why=None)
        if nel == 0 or n < 6 or n < kw['relevel_valid'] * nel:
            info['why'] = 'coverage'
            return False, info
        ty = np.tan(self.az)
        A = np.c_[np.ones(n), self.gain[m] * ze[m], self.gain[m] * ze[m] * ty[m]]
        y = zm[m]
        co, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ co
        rms = float(np.sqrt(np.mean(res ** 2)))
        mx = float(np.max(np.abs(res)))
        pred = A @ co
        info.update(rms=rms, maxres=mx, off=float(co[0]), maxpred=float(np.max(np.abs(pred))))
        okf = rms <= kw['relevel_rms'] and mx <= kw['relevel_max'] and abs(float(co[0])) <= kw['relevel_off']
        if okf:                                  # the cold check against the shifted table: ring medians of what the plane leaves
            full = np.full(64, np.nan); full[m] = res
            meds = [float(np.nanmedian(full[self.ring == r])) if np.isfinite(full[self.ring == r]).sum() >= 3 else np.nan
                    for r in range(NFLOOR_COLS)]
            okf = bool(all(np.isfinite(x) and -kw['cold_tol_low'] <= x <= kw['cold_tol'] for x in meds))
            info['why'] = None if okf else 'ring'
        else:
            info['why'] = 'rms' if rms > kw['relevel_rms'] else ('maxres' if mx > kw['relevel_max'] else 'offset')
        info['ok'] = okf
        return okf, info

    def _cold_update(self, t, h, ok0, ze=None):
        """Cold start / table check.  Per frame, the median height of each floor ring; over the last cold_s seconds, the median of
        those must lie within [-cold_tol_low, +cold_tol] mm in every ring.  'warming' -> 'ok' or 'refused' once cold_s of frames is collected;
        'refused' keeps being re-checked and clears to 'ok' after a full window of agreement (nothing is learned into the table).
        Once 'ok' it stays 'ok' (an object in view during driving is evidence, not a calibration fault)."""
        kw = self.kw
        if kw['cold_s'] <= 0 or self.cold == 'ok':
            return
        med = [float(np.median(h[ok0 & (self.ring == r)])) if (ok0 & (self.ring == r)).sum() >= 3 else np.nan
               for r in range(NFLOOR_COLS)]
        self.cold_hist.append((t, med))
        if kw['relevel'] == 1.0:
            self.cold_zbuf.append((t, np.where(ok0, h, np.nan)))
        while len(self.cold_hist) > 1 and t - self.cold_hist[1][0] >= kw['cold_s']:
            self.cold_hist.pop(0)
            if kw['relevel'] == 1.0 and self.cold_zbuf:
                self.cold_zbuf.pop(0)
        if t - self.cold_hist[0][0] < kw['cold_s'] - 1e-6:
            return
        M = np.array([m for _, m in self.cold_hist], float)
        meds = np.array([np.median(M[np.isfinite(M[:, r]), r]) if np.isfinite(M[:, r]).any() else np.nan for r in range(NFLOOR_COLS)])
        good = bool(np.all(np.isfinite(meds)) and np.all(meds <= kw['cold_tol']) and np.all(meds >= -kw['cold_tol_low']))
        if kw['relevel'] == 1.0:                 # G2: judged here, used only by the health field (self.cold / state are untouched)
            if good or self.m_moved or ze is None or len(self.cold_zbuf) != len(self.cold_hist):
                self.rl_ok, self.rl_info = False, None
            else:
                self.rl_ok, self.rl_info = self._relevel_fit(t, ze)
        if self.cold == 'warming':
            self.cold = 'ok' if good else 'refused'
        elif good:
            self.cold = 'ok'
        self.cold_meds = meds

    # ------------------------------------------------------------------------------------------------------------------------
    def _gauge_fit(self, d0, s0, has0, ref):
        """Floor tilt gauge: robust LS fit of 1/Z - 1/Zref = u0 + u1*tan(az) over near+mid floor zones (status 5/9);
        Zref = the table adjusted for the known height change (the same reference detection uses)."""
        kw = self.kw
        self.tilt_fit = None       # the fit before the residual gate: used only to detect a tilt beyond gauge_max
        m = self.gfloor & (self.ring <= 1) & has0 & np.isin(s0, (5.0, 9.0)) & np.isfinite(d0) & (d0 > 0)
        if m.sum() < kw['gauge_min']:
            return None
        ty = np.tan(self.az)
        for it in range(2):
            A = np.c_[np.ones(int(m.sum())), ty[m]]
            y = 1.0 / d0[m] - 1.0 / ref[m]
            co, *_ = np.linalg.lstsq(A, y, rcond=None)
            if it == 0:
                res = (A @ co - y) * kw['H'] * d0[m]                    # ~ height residual, mm
                mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826 + 0.3
                keep = np.abs(res - np.median(res)) <= 3.0 * mad
                idx = np.flatnonzero(m); m = np.zeros(64, bool); m[idx[keep]] = True
                if m.sum() < kw['gauge_min']:
                    return None
        co = np.asarray(co, float)
        # object-like fits : a real tilt shifts the near and mid rings equally in inverse depth and leaves no zone
        # standing above the plane; a crosswise strip in one ring, or an object entering at an edge row, does neither
        m0 = self.gfloor & (self.ring <= 1) & has0 & np.isin(s0, (5.0, 9.0)) & np.isfinite(d0) & (d0 > 0)
        y = 1.0 / d0[m0] - 1.0 / ref[m0]
        r_ = y - co[1] * ty[m0]
        rg = self.ring[m0]
        if (rg == 0).sum() >= 3 and (rg == 1).sum() >= 3:
            if abs(float(np.median(r_[rg == 0]) - np.median(r_[rg == 1]))) * kw['H'] * float(np.nanmedian(ref[self.gfloor & (self.ring == 1)])) > kw['gauge_ctol']:
                return None
        elif kw['gauge_ctol'] < 1000.0:
            return None
        self.tilt_fit = co         # an object standing above the trimmed plane fails the gate below but does not hide a big tilt
        if float(np.max((y - (co[0] + co[1] * ty[m0])) * kw['H'] * d0[m0])) > kw['gauge_rtol']:
            return None
        return co

    def gauge_deg(self):
        """Current gauge (pitch, roll) in degrees relative to the table pose, or None."""
        if self.gu is None:
            return None
        H = self.kw['H']
        return (math.degrees(math.asin(max(-1.0, min(1.0, -self.gu[0] * H)))), math.degrees(math.asin(max(-1.0, min(1.0, -self.gu[1] * H)))))

    def _caution(self, h):
        kw = self.kw
        nf, w = int(kw['caution_nf']), int(kw['caution_w'])
        self.hbuf.append(np.where(self.floor, h, np.nan))
        if len(self.hbuf) > nf:
            self.hbuf.pop(0)
        if kw['caution_T'] <= 0 or len(self.hbuf) < nf:
            return -99.0
        Hb = np.array(self.hbuf).reshape(nf, 8, 8)                     # frames, row (azimuth), col (ring)
        best = -99.0
        for c in range(NFLOOR_COLS):
            x = Hb[:, :, c]
            for s0 in range(8 - w + 1):
                v = x[:, s0:s0 + w]
                k = np.isfinite(v)
                if 3 * int(k.sum()) >= 2 * w * nf:
                    best = max(best, float(v[k].mean()))
        return best

    def process(self, t, dist_mm, status, nt=None, attitude=None, dH=0.0, pose=None, moving=False, frame=None, sigma=None,
                pitch_deg=None, wheels_mm=None, peer_full=None, peer_trav=None) -> Result:
        """t: s (board clock).  dist_mm, status: (64, 2) slot 0/1 (or (64,) slot 0 only).  nt: (64,) targets per zone.
        attitude: (pitch, roll) rad relative to the calibration pose, or None (= no IMU: calibration pose assumed).  A given but
        non-finite attitude makes the frame 'unknown'.  dH: mm height change.  pose: (x, y, yaw) odometry of base_link, or None.
        moving: True only while the robot is driving (slow offset).  frame: optional board frame id; a skipped id restarts runs.
        sigma: (64, 2) or (64,) sensor range sigma, mm (used only by sig_gate).
        pitch_deg, wheels_mm: r42 optional inputs (Neato / IMU body pitch, deg, - = nose down; cumulative (left, right) wheel travel,
        mm); read only with matahead on (R4 guards), ignored by every other profile.
        peer_full: r43 C8 (ma_few=1) only: True when the OTHER sensor held a full mat-ahead candidate in this or its previous frame
        (the other Result's mat_full_recent); None / False = it did not (or is stale).
        peer_trav: r44 only: (cancel_recent, t123_recent) of the OTHER sensor = its Result.trav_cancel_recent / trav_t123_recent (None = both False)."""
        kw = self.kw
        self.m_in = (pitch_deg, wheels_mm)
        self.m_peer = peer_full
        self.m_tr_peer = (bool(peer_trav[0]), bool(peer_trav[1])) if peer_trav is not None else (False, False)
        D = np.asarray(dist_mm, float)
        S = np.asarray(status, float)
        if D.ndim == 1:
            D = np.stack([D, np.full(64, np.nan)], 1)
            S = np.stack([S, np.full(64, np.nan)], 1)
        D = D.reshape(64, 2); S = S.reshape(64, 2)
        NT = np.full(64, np.nan) if nt is None else np.asarray(nt, float).reshape(64)
        t = float(t)
        none64 = np.zeros(64, bool)
        if not math.isfinite(t):
            self._reset_runs()
            return self._out(t, none64, none64, np.full(64, np.nan), 'unknown', [], pose, 0.0)
        if self.last_t is not None and t <= self.last_t:          # clock rewind / repeat: start over (cold start too)
            self._reset_runs(); self._restart_cold(); self.low_since = None
            if kw['speed'] == 1.0:
                self._reset_r36_timers()
            if kw['matsock'] == 1.0:
                self._ms_reset()
        elif self.last_t is not None and t - self.last_t > kw['gap']:
            self._reset_runs()
        if frame is not None and self.last_frame is not None and int(frame) != self.last_frame + 1:
            self._reset_runs()
        self.last_t = t
        self.last_frame = None if frame is None else int(frame)
        if kw['startgate'] == 1.0 or kw['relevel'] == 1.0:
            self._moved_update(pose)
        att_bad = False
        if attitude is None:
            pitch, roll = 0.0, 0.0
        else:
            pitch, roll = float(attitude[0]), float(attitude[1])
            if not (math.isfinite(pitch) and math.isfinite(roll)):
                att_bad = True
        if not math.isfinite(float(dH)):
            att_bad = True
        if att_bad:
            self._reset_runs()
            return self._out(t, none64, none64, np.full(64, np.nan), 'unknown', [], pose, 0.0)
        H = kw['H']
        gauge = kw['gauge'] == 1.0
        dp = dr = 0.0
        if gauge:
            # gauge mode: the gauge carries the floor-relative tilt (the stored table until its first fit); an IMU adds only its
            # change since the gauge's last update, and not while it disagrees with the floor (att_fault)
            if attitude is not None and self.gimu is not None:
                dp, dr = pitch - self.gimu[0], roll - self.gimu[1]
            use = 1.0 if (kw['imu_delta'] == 1.0 and not self.att_fault) else 0.0
            dh_tot = float(dH) + 1000.0 * kw['pivot_x'] * math.sin(use * dp)
            ze = expected_depth(self.table, H, use * dp, use * dr, dh_tot, self.az, self.gain, self.gu)
        else:
            dh_tot = float(dH) + 1000.0 * kw['pivot_x'] * math.sin(pitch)
            ze = expected_depth(self.table, H, pitch, roll, dh_tot, self.az, self.gain)
        acc = (5.0, 9.0, 12.0) if kw['st12'] else (5.0, 9.0)
        has0 = np.ones(64, bool) if nt is None else (NT >= 1)
        ok0 = self.floor & has0 & np.isin(S[:, 0], acc) & np.isfinite(D[:, 0]) & np.isfinite(ze)
        gated = np.zeros(64, bool)
        if (kw['sig_gate'] > 0 or kw['sig_rel'] > 0) and sigma is not None:
            SG = np.asarray(sigma, float)
            SG = SG.reshape(64, -1)[:, 0]
            gl = kw['sig_gate']
            if kw['sig_rel'] > 0:                                     # r36: per-zone gate from the calibration's sigma q90
                with np.errstate(invalid='ignore'):
                    gl = np.where(np.isfinite(self.q90), np.maximum(kw['sig_gate'], kw['sig_rel'] * self.q90), kw['sig_gate'])
                gl = np.where(gl > 0, gl, np.inf)
            with np.errstate(invalid='ignore'):
                gated = ok0 & (self.ring == NFLOOR_COLS - 1) & (SG > gl)
            ok0 &= ~gated
        with np.errstate(invalid='ignore'):
            h = np.where(ok0, H * (1.0 - D[:, 0] / ze), np.nan)
            h = h - np.where(self.floor, self.offset[np.minimum(self.ring, NFLOOR_COLS - 1)], 0.0)
            thr = np.maximum(kw['T0'], kw['k'] * sigma_h(ze, extrap=kw['sig_extrap'] == 1.0))
            if kw['meas_noise'] == 1.0:                               # r36: measured noise may only raise the threshold
                thr = np.maximum(thr, kw['k'] * self.zsd)
            if self.est.any():                                        # plane-estimated reference: its uncertainty raises it
                thr = thr + self.unc
            hot = ok0 & (h >= thr)
            two = self.floor & (NT >= 2) & np.isin(S[:, 1], acc) & np.isfinite(D[:, 1]) & (D[:, 1] >= ze - kw['tol2'])
        if kw['mode2'] == 2.0:
            hot &= ~two
        # a sigma-gated reading is unknown, not floor: it HOLDS the zone's run (no count, no reset), but only for
        # gate_hold_s after the zone's last ungated reading; after that an unconfirmed run restarts (isolated spikes
        # 1 s apart between gated readings otherwise added up to a confirmed, held stop).  A zone confirmed by the n-frame rule is
        # held longer, gate_conf_hold_s (a real object whose readings turn gated lost its stop after 0.3 s), but
        # not without limit (on empty floor far zones stay gated for up to 9.7 s, so a removed
        # object's stop could hang on for seconds).  A one-frame (fast) confirmation counts as unconfirmed here.
        self.obs_t = np.where(gated, self.obs_t, t)
        age = t - self.obs_t
        stale = np.zeros(64, bool)
        if kw['gate_hold_s'] > 0:
            stale |= gated & (age > kw['gate_hold_s']) & ~self.run_nconf
        if kw['gate_conf_hold_s'] > 0:
            stale |= gated & (age > kw['gate_conf_hold_s']) & self.run_nconf
        if stale.any():
            self.run = np.where(stale, 0, self.run); self.run_two = np.where(stale, False, self.run_two)
            self.run_conf = np.where(stale, False, self.run_conf); self.run_nconf = np.where(stale, False, self.run_nconf)
        self.run = np.where(gated, self.run, np.where(hot, self.run + 1, 0))
        self.run_two = np.where(gated, self.run_two, np.where(hot, self.run_two | two, False))   # ANY two-target frame -> n2
        need = np.where(self.run_two & (kw['mode2'] == 1.0), int(kw['n2']), int(kw['n']))
        self.run_conf = np.where(gated, self.run_conf, hot & (self.run_conf | (self.run >= need)))   # no downgrade once confirmed
        self.run_nconf = np.where(gated, self.run_nconf, hot & (self.run_nconf | (self.run >= need)))
        fast = np.zeros(64, bool)
        if kw['fast_T'] > 0:                                          # one-frame confirm: 2 neighbouring zones of a ring, both strong
            with np.errstate(invalid='ignore'):
                sg2 = (hot & ~self.run_two & (np.nan_to_num(h, nan=-99.0) >= kw['fast_T'])).reshape(8, 8)   # [row, col]; no
                # zone whose hot run ever showed the two-target (crosstalk) signature
            pr = np.zeros((8, 8), bool)
            pr[1:] |= sg2[1:] & sg2[:-1]
            pr[:-1] |= sg2[:-1] & sg2[1:]
            fast = pr.reshape(64)
            self.run_conf |= fast
        confirmed = self.run_conf.copy()
        # a zone confirmed only by the one-frame rule stops the robot but is not LATCHED until the n-frame rule agrees
        # (one false frame otherwise held the stop for good while the robot stood still).  With fast_T off this is
        # exactly the round-34 rule (gating on run >= need dropped the latch when a late two-target frame raised need)
        latchable = confirmed & self.run_nconf & ~gated   # a gated depth is not a measurement: no latch point from it:
        # each gated frame added a latch point along the robot's new heading while it turned away)
        ms = None
        r36_ev = bool(confirmed.any())
        if kw['matsock'] == 1.0:
            # r37: a post-process of r36's confirmed zones and heights (r36's own state is not touched).  Zones the accepted plateau
            # explains (height above the plateau below r36's own threshold for that zone) are no evidence and never latch; every
            # other confirmed zone stays evidence (a sock on the mat); the rule's obstacle is evidence too.
            ms = self._matsock(t, h, thr, confirmed)
            confirmed = confirmed & ~ms['explained']
            latchable = latchable & ~ms['explained']
        cmm = self._caution(h - self.unc if self.est.any() else h)   # an estimated reference counts only beyond its uncertainty

        # observation health: too few valid floor returns for longer than blind_s -> unknown
        nfl = int(self.floor.sum())
        share = float(ok0.sum()) / nfl if nfl else 0.0
        if share < kw['min_valid']:
            self.low_since = t if self.low_since is None else self.low_since
        else:
            self.low_since = None
        blind = self.low_since is not None and t - self.low_since >= kw['blind_s']
        ring_blind = False
        if kw['ring_min'] > 0:                                        # a whole ring without returns (black object, sigma gate,
            for r in range(NFLOOR_COLS):                              # glare) is not evidence of clear floor: slow down
                if int((ok0 & (self.ring == r)).sum()) < kw['ring_min']:
                    self.ring_low[r] = t if self.ring_low[r] is None else self.ring_low[r]
                else:
                    self.ring_low[r] = None
                ring_blind |= self.ring_low[r] is not None and t - self.ring_low[r] >= kw['blind_s']
        extra = {}
        cov_unknown = False
        cov_caut = False
        if kw['speed'] == 1.0:
            # r36 coverage: a zone counts only if valid now AND its threshold still sees see_mm (lost sensitivity = lost coverage).
            # Design rule: REPORTED per zone / ring / lane with the holes' positions, plus the look-ahead; the
            # detector never decides the speed (speed_scale is an advisory summary of the same coverage, never capped by the mount).
            see = ok0 & (thr <= kw['see_mm'])
            lack = []
            for r in range(NFLOOR_COLS):
                if int((see & (self.ring == r)).sum()) < kw['ring_min']:
                    self.cov_low[r] = t if self.cov_low[r] is None else self.cov_low[r]
                else:
                    self.cov_low[r] = None
                lack.append(self.cov_low[r] is not None and t - self.cov_low[r] >= kw['blind_s'])
            lane_lack = []
            for l in range(8):                                        # per LANE : near or mid must see
                if not (see[l * 8] or see[l * 8 + 1]):
                    self.lane_low[l] = t if self.lane_low[l] is None else self.lane_low[l]
                else:
                    self.lane_low[l] = None
                lane_lack.append(self.lane_low[l] is not None and t - self.lane_low[l] >= kw['blind_s'])
            spd = 1.0                                                 # advisory only: coverage LOST against the calibration;
            lost = [lack[r] and self.cal_ring[r] for r in range(NFLOOR_COLS)]   # a ring that never could see is no cap (design rule)
            if lost[2]:
                spd = kw['spd_far']
            if lost[0] or lost[1]:                                    # the near ring alone lacking is treated like the mid ring
                spd = kw['spd_mid']
            cov_unknown = lack[0] and lack[1]
            if kw['cov_caution'] == 1.0:                              # coverage LOST against the calibration: a caution (report)
                cov_caut = any(lack[r] and self.cal_ring[r] for r in range(NFLOOR_COLS)) or                     any(lane_lack[l] and self.cal_lane[l] for l in range(8))
            look = look_fl = 0.0
            look_r = None
            for r in (2, 1, 0):
                if not lack[r] and (self.floor & (self.ring == r)).any():
                    zz = self.floor & (self.ring == r) & see
                    zz = zz if zz.any() else self.floor & (self.ring == r)
                    look = float(np.nanmedian(self.table[zz])); look_r = r
                    with np.errstate(invalid='ignore'):
                        look_fl = float(np.nanmedian(np.sqrt(np.maximum((self.table[zz] * self.slant[zz]) ** 2 - H ** 2, 0.0))))
                    break
            holes = []
            for z in np.flatnonzero(self.ring < NFLOOR_COLS):
                if see[z]:
                    continue
                why = 'no_ref' if not self.floor[z] else ('gated' if gated[z] else ('no_return' if not ok0[z] else
                                                                                   ('estimated_ref' if self.est[z] else 'noisy')))
                holes.append((int(z), int(self.ring[z]), int(z // 8), why))
            extra.update(speed_scale=spd, lookahead_mm=look, cov_lack=tuple(lack), cov_see=see.copy(), cov_holes=tuple(holes),
                         cov_rings=tuple(int((see & (self.ring == r)).sum()) for r in range(NFLOOR_COLS)),
                         cov_lanes=tuple(int(see[l * 8:l * 8 + NFLOOR_COLS].sum()) for l in range(8)),
                         lookahead_ring=look_r, lookahead_floor_mm=look_fl)

        self._cold_update(t, h, ok0 & ~self.est, ze)

        g_accepted = False
        # floor tilt gauge: learn only from quiet frames (nothing raised anywhere), never from the far ring
        if gauge and not blind:
            ref = expected_depth(self.table, H, 0.0, 0.0, dh_tot, self.az)
            fit = self._gauge_fit(D[:, 0], S[:, 0], has0, ref)
            # IMU cross-check, every frame with a fit: the tilt in use (gauge + IMU change) against the floor's own fit
            if attitude is not None and self.gu is not None and self.gimu is not None and fit is not None:
                fp = math.asin(max(-1.0, min(1.0, -fit[0] * H))); fr = math.asin(max(-1.0, min(1.0, -fit[1] * H)))
                gpd, grd = (math.radians(v) for v in self.gauge_deg())
                dis = math.degrees(max(abs(gpd + dp - fp), abs(grd + dr - fr)))
                if dis > kw['xtol']:
                    self.xbad_since = t if self.xbad_since is None else self.xbad_since
                    self.att_fault = t - self.xbad_since >= kw['xtol_s']
                else:
                    self.xbad_since = None; self.att_fault = False
            # first fit: only the near + mid rings must be quiet (a far ring raised by a wrong table must not lock the gauge out);
            # after that every floor ring must be quiet (an object or mat edge in the far ring would leak into a partly covered mid ring)
            nm = self.gfloor & ((self.ring <= 1) if self.gu is None else True)
            quiet = not bool((np.nan_to_num(h[nm], nan=-99.0) >= kw['gauge_freeze']).any())
            e = fit if quiet else None
            accepted = False
            big = False

            def _big(c):
                gp_ = math.asin(max(-1.0, min(1.0, -c[0] * H))); gr_ = math.asin(max(-1.0, min(1.0, -c[1] * H)))
                return abs(math.degrees(gp_)) > kw['gauge_max'] or abs(math.degrees(gr_)) > kw['gauge_max']
            # the floor itself says the tilt is out of range (a nose-up step beyond gauge_max was silently ignored and
            # left the far side blind).  A QUIET fit beyond gauge_max for blind_s s -> 'unknown'.  Any other fit beyond it (taken
            # before the residual gate, something raised in view) -> only a slow-down: a 4 deg step with a 12 mm object in view
            # otherwise gave nothing, but an 8 mm rug edge along one side also fits as a 3.5 deg roll,
            # so it must not stop the robot on its own.
            if e is not None:
                big = _big(e)
                self.gbig_since = (t if self.gbig_since is None else self.gbig_since) if big else None
                self.gbig_last = t if big else None
            tf = self.tilt_fit
            if tf is not None and e is None:
                tb = _big(tf)
                self.tbig_since = (t if self.tbig_since is None else self.tbig_since) if tb else None
                self.tbig_last = t if tb else None
                if tb and self.gbig_on:
                    self.gbig_last = t   # an 'unknown' that has already qualified (from quiet fits) is not downgraded to a slow-down
                    # because something now reads raised ; before it qualifies a raised reading does not extend it
                    # (one +4 deg frame then an 8 mm rug edge kept the timer alive -> a lasting stop)
            if e is not None:
                # independent check : a real tilt moves the far ring too; an object rising in the near/mid rings
                # does not.  Use the candidate only if the far ring, corrected with it, still reads as floor.
                zc = expected_depth(self.table, H, 0.0, 0.0, dh_tot, self.az, self.gain, e)   # e is the full tilt
                fm = (ok0 | gated) & ~self.est & (self.ring == NFLOOR_COLS - 1) & np.isfinite(zc)   # median: spikes are outliers
                far_ok = int(fm.sum()) >= kw['gauge_far_min'] and \
                    abs(float(np.median(H * (1.0 - D[fm, 0] / zc[fm])))) <= kw['gauge_far_tol']
                accepted = far_ok and not big
            a = kw['gauge_a']
            g_accepted = accepted
            if accepted:
                self.gacc_t = t
            if not accepted:
                self.g0 = []
            elif self.gu is None:                                     # first adoption: gauge_n0 acceptable fits in a row
                self.g0.append(e)
                if len(self.g0) >= kw['gauge_n0']:
                    self.gu = np.mean(self.g0, axis=0); self.g0 = []
            else:
                self.gu = self.gu + a * (e - self.gu)
            if accepted and self.gu is not None and attitude is not None:
                imu = np.array([pitch, roll])
                self.gimu = imu if self.gimu is None else self.gimu + a * (imu - self.gimu)

        # slow offset: only while moving, nothing hot, cold start passed
        if kw['offset_max'] > 0 and moving and self.cold == 'ok' and not hot.any() and not blind:
            for r in range(NFLOOR_COLS):
                m = ok0 & (self.ring == r)
                if m.sum() >= 4:
                    raw = float(np.median(h[m])) + self.offset[r]
                    self.offset[r] = float(np.clip(self.offset[r] + kw['offset_a'] * (raw - self.offset[r]), -kw['offset_max'], kw['offset_max']))

        # confirmed points, base_link frame (sensor x forward; perpendicular depth Z along the sensor axis; central ray)
        pts = []
        for z in np.flatnonzero(latchable):
            Z = D[z, 0] / 1000.0
            xs, ys = Z, Z * math.tan(self.az[z])
            c, s_ = math.cos(self.sensor_yaw), math.sin(self.sensor_yaw)
            p_ = (self.sensor_xy[0] + c * xs - s_ * ys, self.sensor_xy[1] + s_ * xs + c * ys)
            if ms is not None:     # r37: the point's margin above its threshold, lane, ring (a later accepted plateau may explain it)
                p_ = p_ + (float(h[z] - thr[z]), int(z // 8), int(min(self.ring[z], NFLOOR_COLS - 1)))
            pts.append(p_)
        # the out-of-range tilt must still be current: a single big fit followed by frames without any fit does not hold the timer
        # (one +4 deg frame then level floor without a fit went 'unknown' and stayed stopped)
        if self.gbig_since is not None and (t < self.gbig_since or t < self.gbig_last):   # the clock went backwards
            self.gbig_since = self.gbig_last = None; self.gbig_on = False
        if self.gbig_last is not None and t - self.gbig_last >= kw['blind_s']:
            self.gbig_since = self.gbig_last = None
        if self.tbig_last is not None and t - self.tbig_last >= kw['blind_s']:
            self.tbig_since = self.tbig_last = None
        gbig = self.gbig_since is not None and t - self.gbig_since >= kw['blind_s']
        self.gbig_on = gbig
        tilt_caution = self.tbig_since is not None and t - self.tbig_since >= kw['blind_s']
        service = self.health == 'service'
        state = 'unknown' if (blind or gbig or (self.att_fault and kw['xstop'] == 1.0) or cov_unknown or service) else self.cold
        if kw['fold'] == 1.0 and gauge:
            caut = (kw['caution_T'] > 0 and cmm >= kw['caution_T']) or tilt_caution or (ring_blind and kw['speed'] != 1.0)
            # (with speed on, a thin ring is a speed reduction, not a caution; the gauge's own far-ring check still applies)
            # 'nothing hot' = no zone hot in 2+ consecutive frames and none confirmed (single-frame far-ring noise spikes are
            # common on empty floor -- a hot frame every few seconds -- and would keep restarting the window)
            busy = bool((hot & (self.run >= 2)).any() or confirmed.any())
            self._fold(t, pose, ok_now=(state == 'ok' and not busy and not caut and not self.att_fault))
        if self.health is not None or kw['speed'] == 1.0:          # r36 flags (also with a plain table and the r36 profile)
            hs = False
            if kw['hshift_mm'] > 0 or kw['hshift_low_mm'] > 0:
                # an even height shift of the near and mid rings (a height change moves every ring by the same mm; a tilt moves them
                # in proportion to depth).  Raised = the sensor sank; LOWER = the sensor rose / the table was learned on a raised
                # floor (a 7 mm rise silently turned a 12 mm object into 5 mm)
                with np.errstate(invalid='ignore'):
                    m0 = ok0 & ~self.est & (self.ring == 0); m1 = ok0 & ~self.est & (self.ring == 1)
                    if m0.sum() >= 6 and m1.sum() >= 6:
                        a0, a1 = float(np.median(h[m0])), float(np.median(h[m1]))
                        lo, hi_ = min(abs(a0), abs(a1)), max(a0, a1)
                        even = abs(a0 - a1) <= max(2.0, 0.3 * lo)
                        hs = even and ((kw['hshift_mm'] > 0 and min(a0, a1) >= kw['hshift_mm'])
                                       or (kw['hshift_low_mm'] > 0 and hi_ <= -kw['hshift_low_mm']))
                self.hs_since = (t if self.hs_since is None else self.hs_since) if hs else None
                hs = self.hs_since is not None and t - self.hs_since >= kw['blind_s']
                if ms is not None:     # r37 report: an accepted plateau (a mat) explains an even raise of the near + mid rings
                    extra['mat_explains_shift'] = bool(hs and float(np.mean(self.ms_level[:, :2])) >= kw['ms_lvl_min'])
            pm = False
            if kw['plane_s'] > 0:
                pm_now = (not g_accepted) and self._plane_moved(h, ok0, S[:, 0], ze)
                self.pm_since = (t if self.pm_since is None else self.pm_since) if pm_now else None
                pm = self.pm_since is not None and t - self.pm_since >= kw['plane_s']
            moved = bool(gbig or self.cold == 'refused' or hs or pm)
            cov_caut = cov_caut or (moved and (kw['hshift_low_mm'] > 0 or kw['plane_s'] > 0))   # report the mount move as caution
            conf = 'needs_service' if service else ('mount_moved' if moved else ('provisional' if self.cal_prov else 'calibrated'))
            extra.update(needs_service=service, recal_needed=moved, mount_moved=moved, confidence=conf)
            if kw['win_mm'] > 0:                                      # window obstruction (report only)
                with np.errstate(invalid='ignore'):
                    wz = np.isin(S[:, 0], (5.0, 6.0, 9.0, 10.0, 12.0)) & np.isfinite(D[:, 0]) & (D[:, 0] > 0) & (D[:, 0] < kw['win_mm'])
                self.win_since = (t if self.win_since is None else self.win_since) if wz.any() else None
                wob = self.win_since is not None and t - self.win_since >= kw['win_s']
                extra.update(window_obstructed=bool(wob), window_zones=tuple(int(z) for z in np.flatnonzero(wz)) if wob else ())
        extra['_caution'] = cov_caut
        if ms is not None:
            extra.update(floor_state=ms['state'], floor_why=ms['why'], floor_lanes=ms['lanes'], plateau_mm=ms['plateau'],
                         mat_explained=ms['explained'], r36_evidence=r36_ev, _ms_ev=ms['state'] == 'obstacle')
            extra.setdefault('mat_explains_shift', False)
            if kw['contract'] == 1.0:
                extra.update(self._contract(t, h, D[:, 0], ms, confirmed, pose, state, service, extra))
        if kw['fold'] == 1.0:
            extra.update(recal_suggest=bool(np.max(np.abs(self.fold_tot)) > kw['fold_total_warn']),
                         fold_deg=(float(self.fold_tot[0]), float(self.fold_tot[1])))
        return self._out(t, confirmed, hot, h, state, pts, pose, share, cmm, bool(fast.any()), ring_blind, tilt_caution, extra)

    def _ms_spread(self, x):
        x = np.sort(x[np.isfinite(x)])
        if len(x) < 6:
            return np.inf
        return float(x[-2] - x[1]) if self.kw['ms_trim'] == 1.0 else float(x[-1] - x[0])

    def _matsock(self, t, h, thr, confirmed):
        """r37 mat-vs-sock rule (design rule), per sensor, on r36's calibrated heights `h` relative to the
        accepted floor level.  Near (col 0) and mid (col 1) rings only, per lane (row):
          OBSTACLE  a near zone >= ms_raise and the mid zone of the same lane more than ms_beyond lower (the floor beyond it), in
                    2 adjacent lanes for ms_nobs frames; or (backstop) a near zone raised without a plateau for ms_resolve_s;
                    or the near/mid coverage lost (< 6 valid zones in a ring) while something was raised / an obstacle.
          MAT       near and mid rings both at a level ms_lvl_min..ms_lvl_max from the current floor (either sign), each flat across
                    the lanes (spread <= ms_flat), within ms_agree of each other, for ms_nplat frames -> the plateau becomes the
                    floor (one level per ring, ms_zbase 0).  The same test with a negative level steps back off a mat.
          RAISED    a near/mid zone >= ms_raise above the floor, or an r36 confirmed zone the plateau does not explain (far zones
                    with a calibrated floor depth beyond ms_far_cap excluded): unclassified, the planner should creep.
          CLEAR     otherwise ('mat' while the accepted level is a raised plateau).
        Status-12 returns and the sigma gate are treated as r36 treats them (h is r36's); plane-estimated zones are left out."""
        kw = self.kw
        nr = NFLOOR_COLS
        frozen = kw['climb_freeze'] == 1.0 and self._c9_guard(t)       # r43 C9: no plateau acceptance / re-baseline while climbing + cf_hold_s
        rz_ = np.minimum(self.ring, nr - 1)
        lane = np.arange(64) // 8
        fl = self.floor & ~self.est
        H8 = np.where(fl, h, np.nan).reshape(8, 8)[:, :nr]
        lvz = np.where(self.floor, self.ms_level[lane, rz_], 0.0)          # per-zone floor level (64,)
        with np.errstate(invalid='ignore'):
            explained = confirmed & self.floor & (np.nan_to_num(h, nan=np.inf) - lvz < thr) if np.any(self.ms_level != 0.0) \
                else np.zeros(64, bool)
        hr = H8 - self.ms_level
        nb, mb = hr[:, 0], hr[:, 1]
        farok = ~((self.ring == nr - 1) & (np.nan_to_num(self.table, nan=0.0) > kw['ms_far_cap']))
        why = None
        accepted = False
        self.hz_refused = False
        mn = mm = float('nan')
        cov = not (np.isfinite(nb).sum() < 6 or np.isfinite(mb).sum() < 6)
        if np.isfinite(nb).sum() < 6 or np.isfinite(mb).sum() < 6:
            self.ms_nplat = 0; self.ms_hist = []
            if self.ms_prev in ('raised', 'obstacle'):
                state, why = 'obstacle', 'coverage'
            else:
                state = 'raised' if (confirmed & ~explained & farok).any() else None
        else:
            with np.errstate(invalid='ignore'):
                mn, mm = float(np.nanmedian(nb)), float(np.nanmedian(mb))
                lv = 0.5 * (mn + mm)
                plat = (self._ms_spread(nb) <= kw['ms_flat'] and self._ms_spread(mb) <= kw['ms_flat'] and abs(mn - mm) <= kw['ms_agree']
                        and kw['ms_lvl_min'] <= abs(lv) <= kw['ms_lvl_max'] and mn * mm > 0)
                self.ms_nplat = self.ms_nplat + 1 if plat else 0
                self.ms_hist = (self.ms_hist + [hr[:, :2].copy()])[-int(kw['ms_nplat']):] if plat else []
                if frozen:
                    self.ms_nplat = 0; self.ms_hist = []                           # r43 C9: the count restarts after the freeze
                rz = np.isfinite(nb) & (np.nan_to_num(nb, nan=-np.inf) >= kw['ms_raise'])
                bey = rz & ~(np.nan_to_num(mb, nan=-np.inf) >= nb - kw['ms_beyond'])   # mid lower, or no mid return
                adj = bool(np.any(bey[:-1] & bey[1:]))
                self.ms_nobs = self.ms_nobs + 1 if adj else 0
                self.ms_rs = (t if self.ms_rs is None else self.ms_rs) if (rz.any() and not plat) else None
                raised = bool((np.nan_to_num(hr[:, :2], nan=-np.inf) >= kw['ms_raise']).any() or (confirmed & ~explained & farok).any())
            if self.ms_nobs >= kw['ms_nobs']:
                state, why = 'obstacle', 'beyond'
            elif kw['ms_resolve_s'] > 0 and self.ms_rs is not None and t - self.ms_rs >= kw['ms_resolve_s']:
                state, why = 'obstacle', 'timeout'
            elif self.ms_nplat >= kw['ms_nplat'] and (kw['contract'] != 1.0 or self._hz_far_guard(H8)):
                Hh = np.nanmedian(np.array(self.ms_hist), 0)                      # (8, 2) per zone over the plateau frames
                ring_d = np.nanmedian(Hh, 0)                                     # (2,) per ring
                if kw['ms_zbase'] == 1.0:
                    d = np.clip(np.where(np.isfinite(Hh), Hh, ring_d[None, :]), ring_d - kw['ms_flat'] / 2, ring_d + kw['ms_flat'] / 2)
                else:
                    d = np.broadcast_to(ring_d, (8, 2))
                self.ms_level[:, :2] = self.ms_level[:, :2] + d
                self.ms_level[:, 2] = float(np.mean(self.ms_level[:, :2]))         # far ring: the plateau level, never its own
                self.ms_nplat = 0; self.ms_hist = []; self.ms_rs = None; self.ms_n_acc += 1
                accepted = True
                state = None
            else:
                state = 'raised' if raised else None
        if accepted:
            lvz = np.where(self.floor, self.ms_level[lane, rz_], 0.0)
            with np.errstate(invalid='ignore'):
                explained = confirmed & self.floor & (np.nan_to_num(h, nan=np.inf) - lvz < thr)
            if self.ms_ep is not None and self.latch:
                # latch points added during this raised episode that the new floor level explains (the mat edge) are dropped;
                # any point standing above the plateau by its threshold (a sock) stays
                self.latch = [e for e in self.latch if not (len(e) > 5 and e[2] >= self.ms_ep
                                                         and (kw['ms_latch_drop'] == 1.0 or e[3] < self.ms_level[e[4], e[5]]))]
        if state is None:
            state = 'mat' if float(np.mean(self.ms_level[:, :2])) >= kw['ms_lvl_min'] else 'clear'
        on_mat = float(np.mean(self.ms_level[:, :2])) >= kw['ms_lvl_min']
        un = confirmed & ~explained
        if kw['ms_far_raise'] == 1.0 and on_mat and state != 'obstacle' and un.any() and not (un & (self.ring < nr - 1)).any():
            explained = explained | un                # comparison arm only: far-ring-only evidence on a mat -> 'raised'
            state = 'raised'
        if state in ('raised', 'obstacle'):
            self.ms_ep = t if self.ms_ep is None else self.ms_ep
        else:
            self.ms_ep = None
        self.ms_prev = state
        with np.errstate(invalid='ignore'):
            lanes = tuple(int(l) for l in range(8) if (np.nan_to_num(hr[l, :2], nan=-np.inf) >= kw['ms_raise']).any()
                          or (confirmed & ~explained).reshape(8, 8)[l].any())
        out = dict(state=state, why=why, lanes=lanes, explained=explained,
                   plateau=(float(np.mean(self.ms_level[:, 0])), float(np.mean(self.ms_level[:, 1]))))
        if kw['contract'] == 1.0:
            out.update(hr=hr, accepted=accepted, cov=cov, refused=self.hz_refused, on_mat=on_mat)
            self._hz_rebase(mn, mm, cov and not accepted and on_mat and not frozen)
        return out

    def _contract(self, t, h, d0, ms, un, pose, state, service, extra):
        """r38 reporting contract (module doc 'ROUND 38'), a post-process of the r37 rule and r36's heights / unexplained confirmed
        zones `un`.  It never feeds stop / evidence / latch (legacy fields); it owns its own episode, odometry and OBSTACLE latch."""
        kw = self.kw
        nr = NFLOOR_COLS
        H = kw['H']
        pose_ok = pose is not None and all(math.isfinite(float(v)) for v in pose)
        fwd = 0.0
        if pose_ok:
            px, py, pyaw = (float(v) for v in pose)
            if self.hz_pose is not None:
                lx, ly, lyaw = self.hz_pose
                fwd = max(0.0, 1000.0 * ((px - lx) * math.cos(lyaw) + (py - ly) * math.sin(lyaw)))   # reversing never subtracts
            self.hz_pose = (px, py, pyaw)
        else:
            self.hz_pose = None
        hr = ms['hr']                                                     # (8, 3) heights above the accepted level
        hr64 = np.full(64, np.nan)
        for c in range(nr):
            hr64[np.arange(8) * 8 + c] = hr[:, c]
        with np.errstate(invalid='ignore'):
            raised_nm = (self.ring <= 1) & (np.nan_to_num(hr64, nan=-np.inf) >= kw['ms_raise'])
            nb, mb = hr[:, 0], hr[:, 1]
            sl = np.isfinite(nb) & (np.nan_to_num(nb, nan=-np.inf) >= kw['hz_single_mm']) \
                & ~(np.nan_to_num(mb, nan=-np.inf) >= nb - kw['ms_beyond'])  # one lane, floor beyond (mid lower / no mid return)
        un_nm = un & (self.ring <= 1)
        un_far = un & (self.ring == nr - 1)
        nm = raised_nm | un_nm
        unresolved = bool(nm.any())
        self.hz_single = np.where(sl, self.hz_single + 1, 0)
        single = bool((self.hz_single >= kw['hz_single_n']).any())
        # unresolved near/mid episode: survives gaps <= hz_gap_s, ends when a plateau is accepted (resolved as floor)
        if ms['accepted']:
            self.hz_ep = self.hz_last_un = None; self.hz_trav = 0.0
        elif unresolved:
            if self.hz_ep is None:
                self.hz_ep, self.hz_trav, self.hz_nup = t, 0.0, 0
            else:
                self.hz_trav += fwd
            self.hz_last_un = t
            self.hz_nup += 1
        elif self.hz_ep is not None:
            if t - self.hz_last_un > kw['hz_gap_s']:
                self.hz_ep = self.hz_last_un = None; self.hz_trav = 0.0
            else:
                self.hz_trav += fwd
        D_ = kw['hz_travel_mm']
        mode = 'travel' if pose_ok else 'time'
        bs_mm = None
        fired = False
        if self.hz_ep is not None:
            bs_mm = self.hz_trav if pose_ok else 1000.0 * kw['hz_creep_mps'] * (t - self.hz_ep)
            # fires only on a frame that still shows the raise, after >= ms_nobs raised frames in the episode: the gap rule keeps
            # a flickering lane's episode (and its travel) alive, but a one-frame noise spike plus a gap is never an OBSTACLE
            # (sim replay at 0.3 m/s: 0.5 s of gap = 150 mm of travel)
            fired = kw['mem'] != 1.0 and unresolved and self.hz_nup >= kw['ms_nobs'] and                 (self.hz_trav >= D_ or (not pose_ok and t - self.hz_ep >= D_ / (1000.0 * kw['hz_creep_mps'])))
        # distances (mm from the robot front): min(footprint near edge, measured return), forward component
        with np.errstate(invalid='ignore'):
            rng = d0 * self.slant
            gr = np.sqrt(np.maximum(rng ** 2 - (H - np.nan_to_num(h, nan=0.0)) ** 2, 0.0))
            dz = np.fmin(self.hz_fp, np.where(np.isfinite(h), gr * self.hz_cos, np.nan)) + self.hz_front_mm
        dmin = lambda m: float(np.nanmin(dz[m])) if (m & np.isfinite(dz)).any() else None
        why = None
        # returns lost while raised (r37 'coverage') counts once it has lasted blind_s (r36's own blind rule): a single frame
        # without returns (the start-up frame of many static takes) is no OBSTACLE, and with the hold it would persist
        cl = ms['state'] == 'obstacle' and ms['why'] == 'coverage'
        self.hz_cov_since = (t if self.hz_cov_since is None else self.hz_cov_since) if cl else None
        if ms['state'] == 'obstacle' and ms['why'] == 'beyond':
            why = 'beyond'
        elif cl and t - self.hz_cov_since >= kw['blind_s'] - 1e-9:
            why = 'coverage'
        elif single:
            why = 'single'
        elif fired:
            why = mode
        # OBSTACLE latch: footprint points in the odometry frame, held while ahead in the corridor or under the robot (the r36
        # latch test), also standing still; without pose: held while the near/mid raise persists and hz_hold_nopose_s after it
        if why is not None and pose_ok:
            c, s_ = math.cos(pyaw), math.sin(pyaw)
            for z in np.flatnonzero(nm & np.isfinite(dz)):
                waz = self.sensor_yaw + kw['hz_az_sign'] * self.az[z]
                g = (dz[z] - self.hz_front_mm) / max(self.hz_cos[z], 1e-6) / 1000.0
                xb = self.sensor_xy[0] + g * math.cos(waz); yb = self.sensor_xy[1] + g * math.sin(waz)
                self.hz_latch.append((px + c * xb - s_ * yb, py + s_ * xb + c * yb))
            self.hz_latch = self.hz_latch[-256:]
        latched = False
        lat_d = []
        if pose_ok and self.hz_latch:
            c, s_ = math.cos(pyaw), math.sin(pyaw)
            keep = []
            for xo, yo in self.hz_latch:
                dx, dy = xo - px, yo - py
                xr, yr = c * dx + s_ * dy, -s_ * dx + c * dy
                if (0.0 <= xr <= kw['latch_reach'] and abs(yr) <= kw['latch_half_w']) or \
                        math.hypot(xr, yr) <= self.footprint_r + kw['latch_margin']:
                    keep.append((xo, yo)); lat_d.append(max(0.0, 1000.0 * (xr - self.footprint_r)))
            self.hz_latch = keep
            latched = bool(keep)
        elif self.hz_latch:
            latched = True                         # pose fault: hold, never clear blindly
        if not pose_ok:
            if why is not None or (self.hz_prev == 'OBSTACLE' and unresolved):
                self.hz_hold_until = t + kw['hz_hold_nopose_s']
            latched = latched or (self.hz_hold_until is not None and t <= self.hz_hold_until)
        if kw['mem'] == 1.0:                       # r40: the region memory decides hazard / distances (r38 code above unchanged)
            return self._mem40(t, h, d0, ms, un, nm, un_far, unresolved, why, latched, lat_d, pose_ok, pose, state, service, extra)
        rd = dmin(nm | un_far)
        if rd is None and self.hz_ep is not None:
            rd = self.hz_rd                        # in a gap: the last known distance
        self.hz_rd = rd if self.hz_ep is not None or rd is not None else None
        od = None
        if why is not None or latched:
            hazard, hwhy = 'OBSTACLE', why or 'latched'
            cand = [x for x in (dmin(nm), min(lat_d) if lat_d else None) if x is not None]
            od = min(cand) if cand else (self.hz_od if self.hz_prev == 'OBSTACLE' else rd)
        elif unresolved or un.any() or ms['state'] in ('raised', 'obstacle') or ms['refused'] or self.hz_ep is not None:
            hazard = 'RAISED'
            hwhy = 'near_mid' if unresolved else ('far' if un_far.any() else ('plateau_refused' if ms['refused'] else
                                                                            ('gap' if self.hz_ep is not None else 'raised')))
        else:
            hazard, hwhy = 'CLEAR', None
        self.hz_od = od
        self.hz_prev = hazard
        health = ('needs_service' if service else 'unknown' if state == 'unknown' else 'refused' if state == 'refused' else
                  'warming' if state == 'warming' else 'window_obstructed' if extra.get('window_obstructed') else
                  'uncalibrated' if self.health is None else 'ok')
        lvl = float(np.mean(self.ms_level[:, :2]))
        fclass = 'unknown' if (not ms['cov'] or state == 'unknown') else ('mat' if ms['on_mat'] else 'floor')
        level = 'OBSTACLE' if hazard == 'OBSTACLE' else ('FAULT' if health != 'ok' else
                                                          'RAISED' if hazard == 'RAISED' else ('MAT' if fclass == 'mat' else 'CLEAR'))
        resolve = None if hazard == 'CLEAR' else (max(0.0, D_ - bs_mm) if bs_mm is not None else D_)
        return dict(hazard=hazard, hazard_why=hwhy, floor_class=fclass, floor_level_mm=lvl, health=health, level=level,
                    raised_dist_mm=rd if hazard != 'CLEAR' else None, obstacle_dist_mm=od, resolve_mm=resolve,
                    backstop_mode=mode, backstop_mm=bs_mm, far_only=bool(un_far.any() and not unresolved),
                    capped_zones=tuple(int(z) for z in np.flatnonzero(self.hz_capped)), hz_lookahead_mm=self.hz_look, report_t=t)

    def _mem40(self, t, h, d0, ms, un, nm, un_far, unresolved, why, latched, lat_d, pose_ok, pose, state, service, extra):
        """r40 REGION MEMORY + MARGIN RULE (module doc 'ROUND 40'), the tail of _contract when mem=1.  `why` / `latched` / `lat_d`
        are r38's geometric verdicts (beyond / single / coverage) and its pose latch, unchanged; the travel/time backstop is off."""
        kw = self.kw
        H = kw['H']
        nr = NFLOOR_COLS
        R = self.footprint_r
        self.m_frame += 1
        ev = []
        hr = ms['hr']
        hr64 = np.full(64, np.nan)
        for c in range(nr):
            hr64[np.arange(8) * 8 + c] = hr[:, c]
        err = kw['mem_err_mm']
        with np.errstate(invalid='ignore'):          # live distances: lower bound over the footprint, minus the error budget
            rng = d0 * self.slant
            gr = np.sqrt(np.maximum(rng ** 2 - (H - np.nan_to_num(h, nan=0.0)) ** 2, 0.0))
            dz = np.fmin(self.m_fp, np.where(np.isfinite(h), gr * self.m_cos, np.nan)) + self.hz_front_mm - err
        dmin = lambda m: max(0.0, float(np.nanmin(dz[m]))) if (m & np.isfinite(dz)).any() else None
        # ---- pose: the frame the footprints are placed in; a jump (or a first pose after regions stored without one) voids them
        step = 0.0
        if pose_ok:
            px, py, pyaw = (float(v) for v in pose)
            if self.m_pose is None:
                if any(r['stored'] and r['nopose'] for r in self.m_regions):
                    self.m_invalid = True
                self.m_regions = [r for r in self.m_regions if r['stored'] or not r['nopose']]
            else:
                lx, ly, lyaw = self.m_pose
                step = math.hypot(px - lx, py - ly)
                dyaw = abs((pyaw - lyaw + math.pi) % (2.0 * math.pi) - math.pi)
                if (step > kw['mem_jump_m'] or dyaw > kw['mem_jump_rad']) and any(r['stored'] for r in self.m_regions):
                    self.m_invalid = True
            self.m_pose = (px, py, pyaw)
            fx, fy, fyaw = px, py, pyaw
        else:
            fx, fy, fyaw = self.m_pose if self.m_pose is not None else (0.0, 0.0, 0.0)
        c_, s_ = math.cos(fyaw), math.sin(fyaw)
        Q = np.stack([fx + c_ * self.m_quad[..., 0] - s_ * self.m_quad[..., 1],
                      fy + s_ * self.m_quad[..., 0] + c_ * self.m_quad[..., 1]], -1)            # (64, 4, 2) odometry frame
        for r in self.m_regions:
            r['trav'] += step
        # ---- r42 R4 guards: pose speed over the last ma_speed_s, climb (pitch) / slip (wheels disagree) freeze
        ma_on = kw['matahead'] == 1.0
        climb = False
        slow_ok = False
        if ma_on:
            pitch_in, wheels_in = self.m_in
            if (self.m_ph and t <= self.m_ph[-1][0]) or (self.m_wh and t <= self.m_wh[-1][0]):
                self.m_ph = []; self.m_wh = []                      # clock rewind: start the windows over
            win = kw['ma_speed_s']
            if pose_ok:
                self.m_ph = [e for e in self.m_ph if t - e[0] <= win + 0.05] + [(t, fx, fy)]
                e0 = self.m_ph[0]
                if t - e0[0] >= 0.3:
                    slow_ok = math.hypot(fx - e0[1], fy - e0[2]) / (t - e0[0]) <= kw['ma_speed'] + 1e-12
            else:
                self.m_ph = []
            try:
                if pitch_in is not None and math.isfinite(float(pitch_in)) and float(pitch_in) < kw['ma_pitch_deg']:
                    climb = True
            except (TypeError, ValueError):
                pass
            try:
                if wheels_in is not None:
                    wl, wr = float(wheels_in[0]), float(wheels_in[1])
                    if math.isfinite(wl) and math.isfinite(wr):
                        self.m_wh = [e for e in self.m_wh if t - e[0] <= win + 0.05] + [(t, wl, wr)]
                        w0 = self.m_wh[0]
                        if t - w0[0] >= 0.3 and abs((wl - w0[1]) - (wr - w0[2])) > kw['ma_wheel_mm']:
                            climb = True
            except (TypeError, ValueError, IndexError):
                pass
            self.m_ma_dbg = (bool(slow_ok), bool(climb), bool(pose_ok))      # last frame's R4 guard state (tests / audits)
        # ---- r43 C1 / C2 / C4 per-frame flags (calibrated heights h, level heights hr); only with matahead on and the option on
        H8c = h.reshape(8, 8)
        b_lane = np.zeros(8, bool)
        tall_lane = np.zeros(8, bool)
        veto_ma = False
        if ma_on and (kw['bump'] == 1.0 or kw['edge_clear'] == 1.0):
            b_lane = self._bump_lanes(H8c, hr)
            b_lane = b_lane & np.r_[b_lane[1:], False] | b_lane & np.r_[False, b_lane[:-1]]        # lanes that belong to a neighbouring pair
        if ma_on and (kw['ma_veto'] == 1.0 or kw['edge_clear'] == 1.0):
            veto_c2, tall_lane = self._tall_veto(H8c)
            veto_ma = veto_c2 and kw['ma_veto'] == 1.0
        # ---- r40 height-caution windows (heights above the accepted level; r36's own caution is untouched)
        nf, w = int(kw['caution_nf']), int(kw['caution_w'])
        lvl_now = self.ms_level.copy()
        if ms['accepted'] or getattr(self, 'm_lvl', None) is None or not np.array_equal(lvl_now, self.m_lvl):
            self.m_cbuf = []                                       # a new accepted level: heights before it are not comparable
        if kw['startgate'] == 1.0 and self.m_moved and not self.m_gate_seen:
            self.m_gate_seen = True                                # r41 G1: the frame the gate opens
            if kw['sg_flush'] == 1.0:
                self.m_cbuf = []                                   # standing frames are not part of a post-motion caution window
        self.m_lvl = lvl_now
        self.m_cbuf = (self.m_cbuf + [hr.copy()])[-nf:]
        caut_nm = np.zeros(64, bool)
        caut_far = np.zeros(64, bool)
        if kw['caution_T'] > 0 and len(self.m_cbuf) >= nf:
            Hb = np.array(self.m_cbuf)
            for cc in range(nr):
                for s0 in range(8 - w + 1):
                    v = Hb[:, s0:s0 + w, cc]
                    k = np.isfinite(v)
                    if 3 * int(k.sum()) >= 2 * w * nf and float(v[k].mean()) >= kw['caution_T']:
                        zz = np.arange(s0, s0 + w) * 8 + cc
                        (caut_far if cc == nr - 1 else caut_nm)[zz] = True
        caut_far &= self.floor & ~self.hz_capped
        # ---- observations -> candidates / regions (near + mid only; far-only raises stay live, see the module doc)
        okq = np.isfinite(Q[:, 0, 0])
        # r41 G1 start-up storage gate: until the robot has first moved, a caution-kind observation (a caution window that is no
        # raise) is NOT stored; it is reported live (RAISED 'caution_start').  Raised / unresolved evidence is stored as always.
        gate_on = kw['startgate'] == 1.0 and not self.m_moved
        gcz = (caut_nm & ~nm & (self.ring <= 1) & self.floor & okq) if gate_on else np.zeros(64, bool)
        obs = (nm | (caut_nm & ~gcz)) & (self.ring <= 1) & self.floor & okq
        touched = []
        for z in np.flatnonzero(obs):
            q = Q[z]
            bb = (float(q[:, 0].min()), float(q[:, 0].max()), float(q[:, 1].min()), float(q[:, 1].max()))
            hits = [r for r in self.m_regions if _bb_hit(r['bb'], bb, 0.005)]
            if not hits:
                if len(self.m_regions) >= kw['mem_cap']:          # full: merge into the nearest region, never evict
                    cx, cy = 0.5 * (bb[0] + bb[1]), 0.5 * (bb[2] + bb[3])
                    hits = [min(self.m_regions, key=lambda r: math.hypot(0.5 * (r['bb'][0] + r['bb'][1]) - cx,
                                                                      0.5 * (r['bb'][2] + r['bb'][3]) - cy))]
                    self.m_overflow += 1
                    ev.append(dict(id=hits[0]['id'], event='overflow_merge', t=t))
                else:
                    reg = dict(id=self.m_next_id, cells={}, n=0, t0=t, t_last=t, stored=False, trav=0.0, clr=0, nopose=not pose_ok,
                               kinds=set(), seen=-1, bb=bb, rtag=False)
                    self.m_next_id += 1
                    self.m_regions.append(reg)
                    hits = [reg]
            tgt = hits[0]
            for o in hits[1:]:                                     # one observation touching several regions joins them
                for zc, cell in o['cells'].items():
                    _cell_add(tgt, zc, cell['v'], cell['hs'])
                tgt['n'] = max(tgt['n'], o['n']); tgt['stored'] = tgt['stored'] or o['stored']; tgt['kinds'] |= o['kinds']
                tgt['nopose'] = tgt['nopose'] or o['nopose']; tgt['t0'] = min(tgt['t0'], o['t0'])
                tgt['rtag'] = bool(tgt.get('rtag') and o.get('rtag'))          # r44 V6 region tag: a merged region is traversable only if both were
                self.m_regions.remove(o)
                if o in touched:
                    touched.remove(o)
                    if tgt['seen'] != self.m_frame:
                        tgt['seen'] = self.m_frame; touched.append(tgt)
                ev.append(dict(id=o['id'], event='merged', into=tgt['id'], t=t))
            hz_ = float(h[z]) if math.isfinite(float(h[z])) else float(self.ms_level[z // 8, min(self.ring[z], nr - 1)])
            _cell_add(tgt, int(z), q, [hz_])
            tgt['kinds'].add('raised' if nm[z] else 'caution')
            if tgt['seen'] != self.m_frame:
                tgt['seen'] = self.m_frame
                touched.append(tgt)
        for r in touched:
            r['n'] += 1; r['t_last'] = t; r['trav'] = 0.0; r['clr'] = 0
            r['nopose'] = r['nopose'] or not pose_ok
            if 'caution' in r['kinds']:
                r['n'] = max(r['n'], int(kw['mem_nobs']))           # a caution window already spans caution_nf frames
            if not r['stored'] and r['n'] >= kw['mem_nobs'] and not climb:      # r42 R4: no new storage while climbing / slipping
                r['stored'] = True
                ev.append(dict(id=r['id'], event='stored', t=t))
        # candidates (not yet memory) expire after hz_gap_s without an observation; stored regions never expire
        self.m_regions = [r for r in self.m_regions if r['stored'] or (0.0 <= t - r['t_last'] <= kw['hz_gap_s'])]
        # ---- clearing, per region only, and only with a valid pose (never robot-wide, by time or by turning away)
        valid = pose_ok and not self.m_invalid
        if valid and self.m_regions:
            keep = []
            if ms['accepted']:
                pz = np.flatnonzero((self.ring <= 1) & np.isfinite(hr64) & okq)
                pbb = [(Q[z][:, 0].min(), Q[z][:, 0].max(), Q[z][:, 1].min(), Q[z][:, 1].max()) for z in pz]
                # r41 G3: valid far-ring lanes at the acceptance (the same non-capped finite set the far guard uses)
                nfar = int(np.isfinite(hr[:, nr - 1][~self.hz_capped.reshape(8, 8)[:, nr - 1]]).sum())
            cz = np.flatnonzero((self.ring <= 1) & np.isfinite(hr64) & (np.nan_to_num(hr64, nan=99.0) < kw['mem_clear_mm'])
                                & ~nm & okq)
            c10_lane = np.zeros(8, bool)
            if ms['accepted'] and kw['edge_clear'] == 1.0:           # r43 C10: lanes whose near AND mid zones now read at the accepted plateau
                hn = H8c[:, :2] - self.ms_level[:, :2]
                with np.errstate(invalid='ignore'):
                    c10_lane = (np.nan_to_num(np.abs(hn[:, 0]), nan=99.0) <= kw['ms_flat']) & (np.nan_to_num(np.abs(hn[:, 1]), nan=99.0) <= kw['ms_flat']) \
                        & ~b_lane & ~tall_lane
            for r in self.m_regions:
                gone = None
                if ms['accepted']:                                 # (a) MAT on this sensor: overlapping cells at the level
                    for zc in list(r['cells']):
                        cell = r['cells'][zc]
                        if any(_bb_hit(cell['bb'], b_, 0.0) for b_ in pbb):
                            lvl = float(self.ms_level[zc // 8, min(self.ring[zc], nr - 1)])
                            if kw['mem_mat_one'] == 1.0:             # G3: one-sided, however far below; needs the far-ring guard lanes
                                tol_hi = kw['edge_tol_hi'] if (kw['edge_clear'] == 1.0 and c10_lane[zc // 8]) else kw['mem_mat_tol_hi']
                                clears = nfar >= kw['mem_mat_far'] and _cell_h(cell) - lvl <= tol_hi
                            else:
                                clears = abs(_cell_h(cell) - lvl) <= kw['mem_mat_tol']
                            if clears:
                                del r['cells'][zc]
                            else:
                                ev.append(dict(id=r['id'], event='mat_mismatch', zone=int(zc), h=round(_cell_h(cell), 1),
                                               level=round(lvl, 1), t=t))
                    if not r['cells']:
                        gone = 'mat'
                    else:
                        _region_bb(r)
                verts = _region_verts(r) if gone is None else None
                if gone is None and r['seen'] != self.m_frame:     # (b) CLEAR FLOOR: one clear footprint holding all of it
                    inside = any(_contains(Q[z], verts) for z in cz)
                    r['clr'] = r['clr'] + 1 if inside else 0
                    if r['clr'] >= kw['mem_clear_n']:
                        gone = 'clear_floor'
                if gone is None and not climb:                     # (c) PASSED: behind the robot, beyond the body + pass (r42 R4: not while climbing)
                    vr = _to_robot(verts, fx, fy, fyaw)
                    if float(vr[:, 0].max()) < 0.0 and _poly_dist0(vr) > R + kw['mem_pass_mm'] / 1000.0:
                        gone = 'passed'
                if gone is None:
                    keep.append(r)
                elif r['stored']:
                    ev.append(dict(id=r['id'], event=gone, t=t))
            self.m_regions = keep
        # ---- distances of the stored regions (corridor ahead; the body disc), uncertainty grows with travel since observed
        stored = [r for r in self.m_regions if r['stored']]
        reg_rows = []
        reg_near = None
        reg_near_r = None
        reg_cells = ()
        for r in stored:
            u = kw['mem_unc0_mm'] + kw['mem_unc_k'] * 1000.0 * r['trav']
            vr = _to_robot(_region_verts(r), fx, fy, fyaw) * 1000.0
            hw = 1000.0 * kw['latch_half_w'] + u
            ahead = float(vr[:, 1].max()) >= -hw and float(vr[:, 1].min()) <= hw and float(vr[:, 0].max()) + u >= 0.0
            d = None
            if ahead:
                d = max(0.0, float(vr[:, 0].min()) - 1000.0 * R - u - err)
                if _poly_dist0(vr) <= 1000.0 * R + u:
                    d = 0.0
                if reg_near is None or d < reg_near:
                    reg_cells = tuple(r['cells'])
                    reg_near_r = r
                reg_near = d if reg_near is None else min(reg_near, d)
            reg_rows.append(dict(id=r['id'], kind='+'.join(sorted(r['kinds'])),
                                 x=(round(float(r['bb'][0]), 4), round(float(r['bb'][1]), 4)),
                                 y=(round(float(r['bb'][2]), 4), round(float(r['bb'][3]), 4)),
                                 height_mm=round(max(_cell_h(cl) for cl in r['cells'].values()), 1), frames=int(r['n']),
                                 unc_mm=round(u, 1), state='observed' if r['seen'] == self.m_frame else 'remembered',
                                 dist_mm=None if d is None else round(d, 1), nopose=bool(r['nopose'] or self.m_invalid)))
        # ---- r42 R1 mat-ahead candidate (per frame, this sensor); the streak counts consecutive candidate frames
        cand_ma, cand_lvl = False, None
        cand_full = relaxed = False
        bump_on = xb_on = False
        full_recent = False
        if ma_on:
            H8 = h.reshape(8, 8)
            with np.errstate(invalid='ignore'):
                mq = H8[:, 1][np.isfinite(H8[:, 1]) & (np.nan_to_num(H8[:, 1], nan=-99.0) >= kw['ma_raise'])]
            fv = H8[:, nr - 1][~self.hz_capped.reshape(8, 8)[:, nr - 1]]
            fv = fv[np.isfinite(fv)]
            few = kw['ma_few'] != 0.0 and len(fv) < kw['ma_far_min']             # r43 C8: too few far zones for the far test
            if len(mq) >= kw['ma_lanes'] and why is None and (kw['ma_msveto'] == 0.0 or ms['state'] != 'obstacle') and (len(fv) >= 2 or kw['ma_far'] == 0.0 or few):
                mqu = np.sort(mq)[-int(kw['ma_lanes']):] if kw['ma_top'] == 1.0 else mq          # r43 C6: the top ma_lanes lanes
                lv_ = float(np.median(mqu))
                base = bool(float(mqu.max() - mqu.min()) <= kw['ma_spread'] and kw['ma_lo'] <= lv_ <= kw['ma_hi'])
                far_ok = few or kw['ma_far'] == 0.0 or (float(np.median(fv)) >= lv_ - kw['ma_far_drop'] and float(fv.max()) <= lv_ + kw['ma_far_bump'])
                cand_ma = bool(base and far_ok)
                cand_full = bool(cand_ma and kw['ma_far'] == 1.0 and not few)
                relaxed = bool(cand_ma and few)
                cand_lvl = lv_ if cand_ma else None
            if veto_ma:                                                           # r43 C2: no candidate this frame
                cand_ma = cand_full = relaxed = False
                cand_lvl = None
            self.m_ma_n = self.m_ma_n + 1 if cand_ma else 0
            self.m_ma_gap = 0 if cand_ma else self.m_ma_gap + 1
            if cand_ma:
                self.m_ma_relaxed = relaxed
            full_recent = bool(cand_full or self.m_full_prev)
            self.m_full_prev = bool(cand_full)
            if kw['bump'] == 1.0:                                                 # r43 C1: floor beyond a raise (two neighbouring lanes, bump_n frames)
                bl = self._bump_lanes(H8, hr)
                self.m_bump_n = self.m_bump_n + 1 if bool(np.any(bl[:-1] & bl[1:])) else 0
                if self.m_bump_n >= kw['bump_n']:
                    self.m_bump_until = t + kw['bump_hold_s']
                bump_on = self.m_bump_until is not None and 0.0 <= self.m_bump_until - t <= kw['bump_hold_s'] + 1e-9
            if kw['exit_bump'] == 1.0:                                            # r43 C4: bump in a drop
                self.m_xb_n = self.m_xb_n + 1 if self._exit_lanes(H8) else 0
                if self.m_xb_n >= kw['xb_n']:
                    self.m_xb_until = t + kw['xb_hold_s']
                xb_on = self.m_xb_until is not None and 0.0 <= self.m_xb_until - t <= kw['xb_hold_s'] + 1e-9
        # ---- r44 rule T / keep-on-surface (per frame, this sensor); the per-frame T memory advances here
        tr = self._trav(h, hr, ms, why) if (ma_on and (kw['trav'] == 1.0 or kw['surf_bump'] == 1.0 or kw['surf_narrow'] == 1.0)) else None
        surf_on = bool(tr is not None and tr['surf_on'])
        sn_on = bool(tr is not None and tr['sn_on'])
        # ---- hazard
        margin = kw['mem_margin_mm']
        live_nm = dmin(nm)
        live_m = live_nm if (live_nm is not None and self.hz_nup >= kw['ms_nobs']) else None
        margin_fire = (reg_near is not None and reg_near <= margin) or (live_m is not None and live_m <= margin)
        rd_live = dmin(nm | un_far | caut_far | gcz)
        cand_rd = [x for x in (rd_live, reg_near) if x is not None]
        rd = min(cand_rd) if cand_rd else None
        od = None
        if why is not None:
            hazard, hwhy = 'OBSTACLE', why
        elif self.m_invalid and stored:
            hazard, hwhy = 'OBSTACLE', 'pose_reset'
        elif not pose_ok and stored:
            hazard, hwhy = 'OBSTACLE', 'no_pose_unresolved'
        elif latched:
            hazard, hwhy = 'OBSTACLE', 'latched'
        elif bump_on:
            hazard, hwhy = 'OBSTACLE', 'bump'                  # r43 C1: never deferrable
        elif xb_on:
            hazard, hwhy = 'OBSTACLE', 'exit_bump'             # r43 C4
        elif surf_on:
            hazard, hwhy = 'OBSTACLE', 'surf_bump'             # r44 V7: a bump standing on an accepted mat
        elif sn_on:
            hazard, hwhy = 'OBSTACLE', 'surf_narrow'           # r45 S1: a narrow raise standing on an accepted mat / on a surface being crawled onto
        elif margin_fire:
            hazard, hwhy = 'OBSTACLE', 'unresolved_at_margin'
            if ma_on:                                          # r42 R2: defer the margin stop for a mat-ahead candidate, never CLEAR
                # r43 C3a: a running deferral survives ma_hyst_n non-candidate frames (not past a veto / bump / NaN mid lane)
                hyst_ok = bool(kw['ma_hyst'] == 1.0 and self.m_ma_t0 is not None and not cand_ma and self.m_ma_gap <= kw['ma_hyst_n']
                               and not veto_ma and not bump_on and not xb_on and bool(np.isfinite(H8[:, 1]).all()))
                # r43 C8: a relaxed candidate (far test skipped) needs the other sensor's full candidate in this / the previous frame
                peer_ok = not (kw['ma_few'] == 1.0 and (relaxed or (hyst_ok and self.m_ma_relaxed)) and not self.m_peer)
                dfront = min(x for x in (reg_near, live_m) if x is not None)
                if self.m_ma_t0 is not None and t - self.m_ma_t0 > kw['ma_defer_s']:
                    hwhy = 'mat_unconfirmed'                   # (c) deferral too long (sticky while the margin condition holds)
                elif (self.m_ma_n >= kw['ma_persist'] or hyst_ok) and slow_ok and not climb and pose_ok and peer_ok:
                    if dfront > 0.0:
                        hazard, hwhy = 'RAISED', 'mat_ahead'
                        if self.m_ma_t0 is None:
                            self.m_ma_t0 = t
                    elif self.m_ma_t0 is not None:
                        hwhy = 'mat_unconfirmed'               # (b) the deferred region has reached the robot front
        elif unresolved or un.any() or ms['state'] in ('raised', 'obstacle') or ms['refused'] or self.hz_ep is not None \
                or reg_near is not None or caut_far.any() or gcz.any():
            hazard = 'RAISED'
            hwhy = 'near_mid' if unresolved else ('remembered' if reg_near is not None else ('far' if un_far.any() else (
                'caution_far' if caut_far.any() else ('caution_start' if gcz.any() else ('plateau_refused' if ms['refused'] else
                                                      ('gap' if self.hz_ep is not None else 'raised'))))))
        else:
            hazard, hwhy = 'CLEAR', None
        trav_conv = False
        if tr is not None and kw['trav'] == 1.0:               # r44 rule T: convert a margin OBSTACLE (the deferral above ran as in r43d)
            conv_kind = bool(hazard == 'OBSTACLE' and (hwhy in ('unresolved_at_margin', 'mat_unconfirmed') or (hwhy == 'beyond' and tr.get('beyond_low'))))
            if tr['cancel_eff']:
                for r_ in self.m_regions:
                    r_['rtag'] = False                        # a cancel clears every region tag (V6)
            tag_ok = bool(kw['trav_tag'] == 1.0 and not tr['cancel_eff'] and reg_near_r is not None and reg_near_r.get('rtag')
                          and reg_near is not None and reg_near <= margin and not (live_m is not None and live_m <= margin))
            hold = bool(tr['Tn'] or (self.m_tr_prev_T and not tr['cancel_eff']) or tag_ok
                        or (kw['trav_sticky'] == 1.0 and self.m_tr_stick and conv_kind and not tr['cancel_eff']))
            if conv_kind and hold:
                hazard, hwhy = 'RAISED', 'trav'
                trav_conv = True
                if kw['trav_tag'] == 1.0 and reg_near_r is not None and reg_near is not None and reg_near <= 2.0 * margin:
                    reg_near_r['rtag'] = True                 # V6: the nearest stored region becomes traversable
            self.m_tr_stick = bool(hold and conv_kind)
            self.m_tr_prev_T = bool(tr['Tn'])
            tr['hold'] = bool(hold)
        if ma_on and not margin_fire and not (why is not None or (self.m_invalid and stored) or (not pose_ok and stored) or latched or bump_on or xb_on):
            self.m_ma_t0 = None                                # the margin condition is gone (and no other OBSTACLE): the deferral clock restarts
        if hazard == 'OBSTACLE':
            cand = [x for x in (live_nm, min(lat_d) if lat_d else None, reg_near) if x is not None]
            od = min(cand) if cand else (self.hz_od if self.hz_prev == 'OBSTACLE' else rd)
        self.hz_od = od
        self.hz_prev = hazard
        refused = state == 'refused' and not (kw['relevel'] == 1.0 and self.rl_ok)     # r41 G2: a planar start seat is not a refusal
        health = ('needs_service' if service else 'unknown' if state == 'unknown' else 'refused' if refused else
                  'warming' if state == 'warming' else 'window_obstructed' if extra.get('window_obstructed') else
                  'uncalibrated' if self.health is None else 'ok')
        lvl = float(np.mean(self.ms_level[:, :2]))
        fclass = 'unknown' if (not ms['cov'] or state == 'unknown') else ('mat' if ms['on_mat'] else 'floor')
        level = 'OBSTACLE' if hazard == 'OBSTACLE' else ('FAULT' if health != 'ok' else
                                                          'RAISED' if hazard == 'RAISED' else ('MAT' if fclass == 'mat' else 'CLEAR'))
        resolve = None if hazard == 'CLEAR' else (max(0.0, rd - margin) if rd is not None else 0.0)
        r41 = {}
        if kw['startgate'] == 1.0:
            r41['startup_gate'] = bool(gate_on)
        if kw['distflag'] == 1.0:
            # G4: the nearest unresolved raise / obstacle (live near/mid/far zones, or the nearest remembered region's cells) is
            # seen only in INNER lanes: the true distance may be anything down to 0 (numbers unchanged)
            lanes = set()
            if hazard != 'CLEAR':
                lz = np.flatnonzero((nm | un_far | caut_far | gcz) & np.isfinite(dz))
                live_d = float(np.min(dz[lz])) if len(lz) else None
                if live_d is not None and (reg_near is None or live_d <= reg_near + 1e-9):
                    lanes |= {int(z) // 8 for z in lz if dz[z] <= live_d + kw['dist_blind_tol_mm']}     # the zones that set the live distance
                if reg_near is not None and (live_d is None or reg_near <= live_d + 1e-9):
                    lanes |= {int(z) // 8 for z in reg_cells}                                           # the nearest remembered region's cells
            r41['dist_unobserved'] = bool(lanes) and all(bool(self.inner_lane[l]) for l in lanes)
        r41['report_version'] = REPORT_VERSION_41 if (r41 or kw['relevel'] == 1.0 or kw['mem_mat_one'] == 1.0) else REPORT_VERSION
        if ma_on:
            r41.update(mat_ahead=bool(cand_ma), mat_ahead_mm=cand_lvl, mat_ahead_n=int(self.m_ma_n), mat_deferred=bool(hwhy == 'mat_ahead'),
                       mat_defer_s=None if self.m_ma_t0 is None else float(t - self.m_ma_t0))
            r41['report_version'] = REPORT_VERSION_42
            if any(kw[f] != 0.0 for f in R43_OPTS):
                r41.update(mat_full=bool(cand_full), mat_full_recent=bool(full_recent), mat_relaxed=bool(relaxed), mat_veto=bool(veto_ma),
                           climb_frozen=bool(kw['climb_freeze'] == 1.0 and self.m_c9_frz), bump_on=bool(bump_on))
                r41['report_version'] = REPORT_VERSION_43
            if any(kw[f] != 0.0 for f in R44_OPTS):
                r41.update(trav=bool(trav_conv), trav_t=bool(tr is not None and tr.get('hold', False)), surf_bump=bool(surf_on),
                           trav_cancel_recent=bool(tr is not None and tr['cancel_recent']), trav_t123_recent=bool(tr is not None and tr['t123_recent']))
                r41['report_version'] = REPORT_VERSION_44
            if any(kw[f] != 0.0 for f in R45_OPTS):
                r41.update(surf_narrow=bool(sn_on))
                r41['report_version'] = REPORT_VERSION_45
        return dict(r41, hazard=hazard, hazard_why=hwhy, floor_class=fclass, floor_level_mm=lvl, health=health, level=level,
                    raised_dist_mm=rd if hazard != 'CLEAR' else None, obstacle_dist_mm=od, resolve_mm=resolve,
                    backstop_mode='off', backstop_mm=None, far_only=bool(un_far.any() and not unresolved),
                    capped_zones=tuple(int(z) for z in np.flatnonzero(self.hz_capped)), hz_lookahead_mm=self.hz_look, report_t=t,
                    regions=tuple(reg_rows), region_events=tuple(ev),
                    n_candidates=sum(1 for r in self.m_regions if not r['stored']), mem_full=len(self.m_regions) >= kw['mem_cap'],
                    mem_overflow=self.m_overflow, pose_valid=bool(pose_ok and not self.m_invalid))

    def _trav(self, h, hr, ms, why):
        """r44 rule T terms + the V7 surface bump for this frame (module doc 'ROUND 44'); advances the per-frame T memory (previous cancel / T1-T3).
        -> dict(Tn, t123, cancel_now, cancel_eff, cancel_recent, t123_recent, surf_on)."""
        kw = self.kw
        nr = NFLOOR_COLS
        off = kw['trav_off']
        H8c = h.reshape(8, 8) + off                              # (trav_off: sweep option, 0 = the real heights)
        hr = hr + off
        out = dict(Tn=False, t123=False, cancel_now=False, cancel_eff=False, cancel_recent=False, t123_recent=False, surf_on=False, hold=False, sn_on=False)
        if kw['trav'] == 1.0:
            Hn = np.array(hr if kw['trav_lvl'] == 1.0 else H8c[:, :nr], float)
            pitch_in = self.m_in[0]
            try:
                p_ = float(pitch_in) if pitch_in is not None else float('nan')
            except (TypeError, ValueError):
                p_ = float('nan')
            if math.isfinite(p_):
                if self.m_tr_p0 is None:
                    self.m_tr_p0 = p_
                if kw['trav_pitch'] != 0.0:
                    Hn = Hn + kw['trav_pitch'] * (p_ - self.m_tr_p0)
            rmask = []
            ok = []
            for ring in (0, 1):
                z = Hn[:, ring]
                r = np.nan_to_num(z, nan=-99.0) >= kw['trav_raise']
                rmask.append(r)
                good = False
                idx = np.flatnonzero(r)
                if len(idx) >= kw['trav_lanes'] and all(r[j] or not np.isfinite(z[j]) for j in range(int(idx[0]), int(idx[-1]) + 1)):
                    top = np.sort(z[idx])[-7:]
                    good = bool(float(top.max() - top.min()) <= kw['trav_spread'])
                ok.append(good)
            veto, _ = self._tall_veto(H8c)
            bl = self._bump_lanes(H8c, hr)
            bump = bool(np.any(bl[:-1] & bl[1:]))
            beyond_low = bool(kw['trav_beyond'] == 1.0 and why == 'beyond' and ok[0] and rmask[0].any()
                              and float(np.nanmedian(Hn[:, 0][rmask[0]])) < kw['trav_beyond_max'])
            cancel_now = bool(veto or bump or (why is not None and not beyond_low))
            if kw['trav_thick'] > 0.0:                          # r45 S2: a thick surface (vs the CALIBRATED floor) is no rule-T surface
                for ring in (0, 1):
                    zt = np.nan_to_num(H8c[:, ring], nan=-99.0)
                    if np.any(np.minimum(zt[:-1], zt[1:]) >= kw['trav_thick']):
                        cancel_now = True
            t123 = bool((ok[0] or ok[1]) and not cancel_now)
            # T4 (V4): only for a raise level >= trav_t4_min
            ring_ref = 1 if ok[1] else 0
            lanes = rmask[ring_ref]
            level = float(np.nanmedian(Hn[:, ring_ref][lanes])) if lanes.any() else 0.0
            t4 = True
            t4far = t4near = None
            nfar_ = -1
            if level >= kw['trav_t4_min']:
                far = Hn[:, nr - 1].copy()
                far[self.hz_capped.reshape(8, 8)[:, nr - 1]] = np.nan
                fv = far[lanes]
                fv = fv[np.isfinite(fv)]
                t4far = len(fv) >= kw['trav_far_min'] and float(np.median(fv)) >= level - kw['trav_far_drop']
                mref = float(np.nanmedian(Hn[:, 1][rmask[1]])) if rmask[1].any() else 99.0
                t4near = int(np.sum(np.abs(np.nan_to_num(Hn[:, 0], nan=-99.0) - mref) <= kw['trav_near_tol'])) >= kw['trav_near_n']
                peer = bool(self.m_tr_peer[1])
                nfar_ = len(fv)
                t4 = bool(t4far or t4near or (len(fv) < kw['trav_far_min'] and peer))
            if kw['surf_narrow'] == 1.0:                        # r45 S1 (the T part needs T this frame or last frame; a hit cancels T like the other cancels)
                t_pre = bool((t123 and t4) or (self.m_tr_prev_T and not cancel_now))
                out['sn_on'] = self._sn_step(self._sn_hit(Hn, H8c, ms, ok, rmask, t_pre))
                if out['sn_on']:
                    cancel_now = True
                    t123 = False
            peer_cancel = bool(kw['trav_xcancel'] == 1.0 and self.m_tr_peer[0])
            cancel_eff = bool(cancel_now or self.m_tr_prev_cancel or peer_cancel) if kw['trav_xcancel'] == 1.0 else bool(cancel_now)
            both_ok = bool(kw['trav_both'] != 1.0 or self.m_tr_peer[1])
            out.update(Tn=bool(t123 and t4 and not cancel_eff and both_ok), t123=t123, cancel_now=cancel_now, cancel_eff=cancel_eff,
                       cancel_recent=bool(cancel_now or self.m_tr_prev_cancel), t123_recent=bool(t123 or self.m_tr_prev_t123),
                       beyond_low=beyond_low, level=level, t4=t4, t4far=t4far, t4near=t4near, nfar=nfar_, ok=tuple(ok))
            self.m_tr_prev_cancel = cancel_now
            self.m_tr_prev_t123 = t123
        if kw['surf_narrow'] == 1.0 and kw['trav'] != 1.0:
            out['sn_on'] = self._sn_step(self._sn_hit(None, H8c, ms, None, None, False))
        if kw['surf_bump'] == 1.0:
            hit = False
            if ms['on_mat']:                                   # heights above the accepted level AFTER this frame's acceptance (V7)
                hs = H8c[:, :2] - self.ms_level[:, :2]
                for ring in (0, 1):
                    zz = np.nan_to_num(hs[:, ring], nan=-99.0)
                    if np.any(np.minimum(zz[:-1], zz[1:]) >= kw['surf_mm']):
                        hit = True
                if not hit:
                    hit = bool(self._tall_veto(hs)[0])
            self.m_tr_surf_n = self.m_tr_surf_n + 1 if hit else 0
            out['surf_on'] = bool(self.m_tr_surf_n >= kw['surf_n'])
        return out

    def _sn_step(self, hit):
        """r45 S1: the consecutive-frame count; True once the narrow raise has been seen sn_n frames in a row."""
        self.m_sn_n = self.m_sn_n + 1 if hit else 0
        return bool(self.m_sn_n >= self.kw['sn_n'])

    def _sn_hit(self, Hn, H8c, ms, ok, rmask, t_pre):
        """r45 S1 raw frame test: one valid near / mid zone >= sn_hi above the surface level whose existing lane neighbours (same ring) are all valid and >= sn_drop lower.
        Surface level: the accepted level on an accepted mat (ms['on_mat']); while rule T holds (t_pre) the median of the ring's raised lanes (heights above the accepted level, Hn)."""
        kw = self.kw
        hi, dr = kw['sn_hi'], kw['sn_drop']

        def narrow(z, ref):
            for l in range(8):
                zl = z[l]
                if not (math.isfinite(float(zl)) and zl - ref >= hi):
                    continue
                nb = [z[j] for j in (l - 1, l + 1) if 0 <= j < 8]
                if nb and all(math.isfinite(float(x)) and float(x) <= zl - dr for x in nb):
                    return True
            return False
        if ms['on_mat']:
            hs = H8c[:, :2] - self.ms_level[:, :2]
            if narrow(hs[:, 0], 0.0) or narrow(hs[:, 1], 0.0):
                return True
        if t_pre and Hn is not None:
            for ring in (0, 1):
                if ok[ring] and rmask[ring].any() and narrow(Hn[:, ring], float(np.nanmedian(Hn[:, ring][rmask[ring]]))):
                    return True
        if kw['sn_loc'] > 0 and (t_pre or self.m_tr_stick or ms['on_mat']):       # r47 P2: local contrast (gate = S1's gate OR the sticky T conversion; NOT the region tag)
            hr = Hn if Hn is not None else (H8c[:, :2] - self.ms_level[:, :2])
            for ring in (0, 1):
                z = np.asarray(hr[:, ring], float)
                if np.isfinite(z).sum() < 6:
                    continue
                lvl = None
                if kw['sn_loc_abs'] == 1.0:                                           # the level S1 uses: 0 on an accepted mat; the raised-lane median under T (the higher one if both)
                    lv = [0.0] if ms['on_mat'] else []
                    if t_pre and Hn is not None and ok[ring] and rmask[ring].any():
                        lv.append(float(np.nanmedian(Hn[:, ring][rmask[ring]])))
                    lvl = max(lv) if lv else 0.0
                if self._sn_group(z, float(np.nanmedian(z)), kw['sn_loc'], dr, None if lvl is None else lvl + hi):
                    return True
        return False

    @staticmethod
    def _sn_group(z, ref, hi_loc, dr, abs_min):
        """r47 P2: a contiguous group of 1..3 valid lanes >= hi_loc above ref (the ring's median) whose existing flanking lanes (outside the group) are all valid and >= dr lower
        than the group's lowest lane; with abs_min (not None) the group's lowest lane must also be >= abs_min."""
        up = [bool(math.isfinite(float(x)) and x - ref >= hi_loc) for x in z]
        l = 0
        while l < 8:
            if not up[l]:
                l += 1
                continue
            r = l
            while r + 1 < 8 and up[r + 1]:
                r += 1
            if r - l + 1 <= 3:
                lo = min(float(z[j]) for j in range(l, r + 1))
                fl = [z[j] for j in (l - 1, r + 1) if 0 <= j < 8]
                if fl and all(math.isfinite(float(x)) and float(x) <= lo - dr for x in fl) and (abs_min is None or lo >= abs_min):
                    return True
            l = r + 1
        return False

    def _c9_guard(self, t):
        """r43 C9: True while the R4 climb / slip guard (pitch below ma_pitch_deg, or the wheel travels differing by more than ma_wheel_mm over
        ma_speed_s) is on and for cf_hold_s after it cleared.  Its own wheel window (the r42 guard in _mem40 is untouched)."""
        kw = self.kw
        pitch_in, wheels_in = self.m_in
        win = kw['ma_speed_s']
        if self.m_c9_wh and t <= self.m_c9_wh[-1][0]:
            self.m_c9_wh = []
        if self.m_c9_last is not None and t < self.m_c9_last:
            self.m_c9_last = None
        if self.m_c9_t0 is not None and t < self.m_c9_t0:
            self.m_c9_t0 = None
        climb = False
        try:
            if pitch_in is not None and math.isfinite(float(pitch_in)) and float(pitch_in) < kw['ma_pitch_deg']:
                climb = True
        except (TypeError, ValueError):
            pass
        try:
            if wheels_in is not None:
                wl, wr = float(wheels_in[0]), float(wheels_in[1])
                if math.isfinite(wl) and math.isfinite(wr):
                    self.m_c9_wh = [e for e in self.m_c9_wh if t - e[0] <= win + 0.05] + [(t, wl, wr)]
                    w0 = self.m_c9_wh[0]
                    if t - w0[0] >= 0.3 and abs((wl - w0[1]) - (wr - w0[2])) > kw['ma_wheel_mm']:
                        climb = True
        except (TypeError, ValueError, IndexError):
            pass
        if climb:
            self.m_c9_last = t
        self.m_c9_now = bool(climb or (self.m_c9_last is not None and t - self.m_c9_last <= kw['cf_hold_s']))
        if not self.m_c9_now:
            self.m_c9_t0 = None
        elif self.m_c9_t0 is None:
            self.m_c9_t0 = t
        frz = self.m_c9_now
        if frz and kw['cf_max_s'] > 0.0 and t - self.m_c9_t0 > kw['cf_max_s']:
            frz = False                                     # C9b: this climb episode has frozen long enough
        if frz and kw['cf_still'] == 1.0 and self.m_ph:
            e0, e1 = self.m_ph[0], self.m_ph[-1]            # (previous frames' poses: r42 R4 window)
            if e1[0] - e0[0] >= 0.3 and math.hypot(e1[1] - e0[1], e1[2] - e0[2]) / (e1[0] - e0[0]) < kw['cf_still_v']:
                frz = False                                 # C9c: standing still, nothing is being climbed
        self.m_c9_frz = bool(frz)
        return self.m_c9_frz

    def _tall_veto(self, H8):
        """r43 C2: (veto, lanes) over the near and mid rings of the calibrated heights H8 (8, 8).  Two neighbouring valid lanes >= ma_tall_near /
        ma_tall_mid, or one valid zone >= ma_narrow whose valid neighbour(s) are >= ma_narrow_drop lower, or a >= ma_narrow zone next to a dropout.
        NaN never counts as raised or as a lower neighbour."""
        kw = self.kw
        lanes = np.zeros(8, bool)
        for ring, th in ((0, kw['ma_tall_near']), (1, kw['ma_tall_mid'])):
            z = H8[:, ring]
            zz = np.nan_to_num(z, nan=-99.0)
            two = np.minimum(zz[:-1], zz[1:]) >= th
            lanes[:-1] |= two; lanes[1:] |= two
            for l in range(8):
                if zz[l] >= kw['ma_narrow']:
                    nb = [z[j] for j in (l - 1, l + 1) if 0 <= j < 8]
                    if any(not math.isfinite(float(x)) for x in nb) or (nb and all(float(x) <= zz[l] - kw['ma_narrow_drop'] for x in nb)):
                        lanes[l] = True
        return bool(lanes.any()), lanes

    def _bump_lanes(self, H8, hr):
        """r43 C1: per lane, near or mid >= bump_raise above the accepted level AND the lane's uncapped far zone >= bump_drop lower."""
        kw = self.kw
        nr = NFLOOR_COLS
        farL = np.where(self.hz_capped.reshape(8, 8)[:, nr - 1], np.nan, H8[:, nr - 1])
        b = np.zeros(8, bool)
        with np.errstate(invalid='ignore'):
            for ring in (0, 1):
                b |= (np.nan_to_num(hr[:, ring], nan=-99.0) >= kw['bump_raise']) & (np.nan_to_num(H8[:, ring] - farL, nan=-99.0) >= kw['bump_drop'])
        return b

    def _exit_lanes(self, H8):
        """r43 C4 (EDGEVETO V2 'bump-in-drop'): True if, in the near or mid ring, the median is >= xb_drop below the mean accepted level and
        a run of 1-3 interior lanes stands >= xb_rise above the median with flanks <= xb_side and >= xb_flat other lanes within +-xb_tol."""
        kw = self.kw
        ref = float(np.mean(self.ms_level[:, :2]))
        for ring in (0, 1):
            z = H8[:, ring]
            if int(np.isfinite(z).sum()) < 6:
                continue
            med = float(np.nanmedian(z))
            if med > ref - kw['xb_drop']:
                continue
            d = z - med
            hi = np.nan_to_num(d, nan=-99.0) >= kw['xb_rise']
            for w in (1, 2, 3):
                for a in range(1, 7 - w + 1):                    # interior run lanes a..a+w-1 within 1..6
                    run = np.zeros(8, bool); run[a:a + w] = True
                    if not hi[run].all():
                        continue
                    if not (np.isfinite(d[a - 1]) and d[a - 1] <= kw['xb_side'] and np.isfinite(d[a + w]) and d[a + w] <= kw['xb_side']):
                        continue
                    other = ~run
                    near_med = np.isfinite(d) & (np.abs(np.nan_to_num(d, nan=99.0)) <= kw['xb_tol']) & other
                    if int(near_med.sum()) >= kw['xb_flat']:
                        return True
        return False

    def _hz_far_guard(self, H8):
        """r38 FLOOR-BEYOND-PLATEAU guard (design idea at mat scale): at acceptance the far-ring median (non-capped zones, heights
        relative to the calibrated floor) must not read more than hz_far_guard_mm below the new level -- a block / sock ends and
        shows the floor beyond it, a mat continues.  Fewer than 2 valid far zones: no check possible, refused."""
        kw = self.kw
        Hh = np.nanmedian(np.array(self.ms_hist), 0)
        new = float(np.mean(self.ms_level[:, :2] + np.nanmedian(Hh, 0)[None, :]))
        far = H8[:, 2][~self.hz_capped.reshape(8, 8)[:, 2]]
        far = far[np.isfinite(far)]
        ok = len(far) >= 2 and float(np.median(far)) >= new - kw['hz_far_guard_mm']
        if not ok:
            self.hz_refused = True; self.hz_n_rej += 1
        return ok

    def _hz_rebase(self, mn, mm, armed):
        """r38 RE-BASELINE on a partly mounted mat: near AND mid ring medians both more than hz_rebase_mm below the accepted level
        for hz_rebase_n frames -> each ring's level moves down by its median deficit over those frames, bounded at the calibrated
        floor (0).  Ring medians over several frames, never a per-frame comparison (50 false frames on bench data)."""
        kw = self.kw
        if armed and mn < -kw['hz_rebase_mm'] and mm < -kw['hz_rebase_mm']:
            self.hz_rb.append((mn, mm))
        else:
            self.hz_rb = []
        if len(self.hz_rb) >= kw['hz_rebase_n']:
            d = np.median(np.array(self.hz_rb), 0)
            self.ms_level[:, :2] = np.maximum(self.ms_level[:, :2] + d[None, :], 0.0)
            self.ms_level[:, 2] = float(np.mean(self.ms_level[:, :2]))
            self.hz_rb = []; self.ms_nplat = 0; self.ms_hist = []; self.hz_n_rb += 1

    def _fold(self, t, pose, ok_now):
        """r36 fold-in (spec B6): after fold_m metres of forward odometry and fold_s seconds in which the gauge stayed within
        fold_stab deg of its value at the window start, kept getting accepted fits (none older than 1 s), nothing was hot (no
        zone hot 2+ frames in a row, none confirmed), no caution, no attitude fault and the state was 'ok' (metres count only in
        such frames; an interruption longer than 1 s restarts the window), move the gauge's pitch/roll (at most fold_max deg each) into the table's
        plane and re-centre the gauge.  The fold uses the same per-ring gain as the gauge, so the expected floor (every height) is
        unchanged by it (exactly when dH = 0).  Per-zone residuals never change (the fold is a plane in inverse depth).
        No pose -> no folding."""
        kw = self.kw
        pose_ok = pose is not None and all(math.isfinite(float(v)) for v in pose)
        if not pose_ok:
            self.last_pose = None
            self.fw = None
            return
        px, py, pyaw = (float(v) for v in pose)
        fwd = 0.0
        if self.last_pose is not None:
            lx, ly, lyaw = self.last_pose
            fwd = max(0.0, (px - lx) * math.cos(lyaw) + (py - ly) * math.sin(lyaw))
        self.last_pose = (px, py, pyaw)
        g = self.gauge_deg()
        fresh = self.gacc_t is not None and 0.0 <= t - self.gacc_t <= 1.0
        if g is None or not ok_now or not fresh:
            # a short interruption (a noise frame, a brief caution) pauses the window; more than 1 s of it restarts the window
            if self.fw is not None:
                self.fw_bad = t if self.fw_bad is None else self.fw_bad
                if t - self.fw_bad > 1.0 or g is None:
                    self.fw = None
            return
        self.fw_bad = None
        if self.fw is None or t < self.fw[0] or max(abs(g[0] - self.fw[2][0]), abs(g[1] - self.fw[2][1])) >= kw['fold_stab']:
            self.fw = [t, 0.0, g]
            return
        self.fw[1] += fwd
        if self.fw[1] < kw['fold_m'] or t - self.fw[0] < kw['fold_s']:
            return
        H = kw['H']
        dp = max(-kw['fold_max'], min(kw['fold_max'], g[0]))
        dr = max(-kw['fold_max'], min(kw['fold_max'], g[1]))
        uf = np.array([-math.sin(math.radians(dp)) / H, -math.sin(math.radians(dr)) / H])
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = 1.0 / self.table + self.gain * (uf[0] + uf[1] * np.tan(self.az))
            self.table = np.where(self.floor & (inv > 0), 1.0 / inv, np.nan)
        self.floor = self.floor & np.isfinite(self.table)
        self.gu = self.gu - uf
        self.fold_tot = self.fold_tot + (dp, dr)
        self.fold_n += 1
        self._cov_baseline()       # the folded pose is the new baseline: a slow drift shortens the look-ahead, it is no caution
        self.fw = [t, 0.0, self.gauge_deg()]

    def _plane_moved(self, h, ok0, s0, ze):
        """r36 mount-move signature : the near+mid heights (measured references, status 5/9) are fitted
        with a moved floor plane  h = a + Ze*(b + c*tan az)  (a = height change, b/c = pitch/roll), one 3-MAD trim pass.  It is a
        mount move if >= 12 zones and >= 80 % of them fit within plane_rms_mm rms, the far ring agrees with the plane's prediction
        (the independent check: a crosswise strip in one ring fits two rings exactly but not the far ring), and the plane implies
        >= plane_min_mm somewhere.  A local object is trimmed away or fails the fit."""
        kw = self.kw
        m = ok0 & self.gfloor & (self.ring <= 1) & np.isin(s0, (5.0, 9.0)) & np.isfinite(h)
        n = int(m.sum())
        if n < 12:
            return False
        ty = np.tan(self.az)
        A = np.c_[np.ones(n), ze[m], ze[m] * ty[m]]
        y = h[m]
        co, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ co
        mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826 + 0.3
        keep = np.abs(r - np.median(r)) <= 3.0 * mad
        if int(keep.sum()) < max(12, 0.8 * n):
            return False
        co, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y[keep] - A[keep] @ co
        if float(np.sqrt(np.mean(r ** 2))) > kw['plane_rms_mm']:
            return False
        fm = ok0 & self.gfloor & (self.ring == NFLOOR_COLS - 1) & np.isfinite(h)
        pred = co[0] + self.gain * ze * (co[1] + co[2] * ty)
        if int(fm.sum()) >= kw['gauge_far_min'] and abs(float(np.median(h[fm] - pred[fm]))) > kw['gauge_far_tol']:
            return False
        fl = self.gfloor & np.isfinite(pred)
        return bool(fl.any() and float(np.max(np.abs(pred[fl]))) >= kw['plane_min_mm'])

    def export_calib(self, calib):
        """the calibration to PERSIST after driving -- a copy of `calib` (a selfcal.Calib) whose table holds
        what was folded in (fold_deg = the total folded since the calibration), so a reboot after a slow drift starts from the
        folded table instead of the stale one ('unknown' at 3.5-4 deg).  calib itself is not changed."""
        out = calib.copy()
        meas = np.isfinite(np.asarray(calib.table, float))
        out.table = np.where(meas & self.floor, self.table, np.where(meas, np.asarray(calib.table, float), np.nan))
        out.ref_table = np.where(self.floor, self.table, np.nan)
        out.usable = np.isfinite(out.table)
        out.fold_deg = [float(self.fold_tot[0]), float(self.fold_tot[1])]
        return out

    def fold_state(self):
        """(table (64,), total folded (pitch, roll) deg since the calibration, folds this run): to persist into the stored Calib."""
        return self.table.copy(), (float(self.fold_tot[0]), float(self.fold_tot[1])), self.fold_n

    def _out(self, t, confirmed, hot, h, state, pts, pose, share, caution_mm=-99.0, fast=False, ring_blind=False, tilt_caution=False,
             extra=None):
        kw = self.kw
        latched = False
        pose_ok = pose is not None and all(math.isfinite(float(v)) for v in pose)
        if pose_ok:
            px, py, pyaw = (float(v) for v in pose)
            c, s_ = math.cos(pyaw), math.sin(pyaw)
            for p_ in pts:
                xb, yb = p_[0], p_[1]
                self.latch.append((px + c * xb - s_ * yb, py + s_ * xb + c * yb, t) + tuple(p_[2:]))   # r37: + (margin, lane, ring)
            keep = []
            for e_ in self.latch:
                xo, yo, tc = e_[0], e_[1], e_[2]
                if kw['latch_ttl'] > 0 and math.isfinite(t) and t - tc > kw['latch_ttl']:
                    continue
                dx, dy = xo - px, yo - py
                xr, yr = c * dx + s_ * dy, -s_ * dx + c * dy
                ahead = 0.0 <= xr <= kw['latch_reach'] and abs(yr) <= kw['latch_half_w']
                under = math.hypot(xr, yr) <= self.footprint_r + kw['latch_margin']   # still overlapping the robot
                if ahead or under:
                    keep.append(e_)
                    latched = True
            self.latch = keep[-256:]
        elif self.latch:
            latched = True                                     # pose fault: hold what is latched, never clear blindly
        if not pose_ok and kw['latch_nopose_s'] > 0 and math.isfinite(t):
            if confirmed.any():
                self.latch_until = t + kw['latch_nopose_s']
            latched = latched or (self.latch_until is not None and t <= self.latch_until)
        nearest = min(p[0] for p in pts) if pts else None
        extra = dict(extra or {})
        evidence = bool(confirmed.any() or extra.pop('_ms_ev', False))
        stop = bool(evidence or latched or state != 'ok')
        extra = dict(extra or {})
        caution = bool((kw['caution_T'] > 0 and caution_mm >= kw['caution_T']) or (ring_blind and kw['speed'] != 1.0) or tilt_caution
                       or extra.pop('_caution', False))
        return Result(stop=stop, evidence=evidence, confirmed=confirmed, hot=hot, height_mm=h, state=state, cold=self.cold,
                      latched=latched, nearest_x_m=nearest, offset_mm=self.offset.copy(), valid_share=share,
                      caution=caution, caution_mm=caution_mm, slow=bool(caution or stop), fast=fast, gauge_deg=self.gauge_deg(),
                      att_fault=self.att_fault, ring_blind=bool(ring_blind), tilt_caution=bool(tilt_caution), **(extra or {}))
