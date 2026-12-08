# OOMWOO near-field "eyes": release candidate 1 (rc1) - summary (2026-11-18)

Distances in mm, with inches where helpful. "X of N" = X runs out of N.
Terms are explained in the glossary at the end.

## 1. What it is
Two VL53L7CX 8x8 time-of-flight sensors at the robot's front, aimed about 30 deg left and right, look at the floor just
ahead. The detector **reports**, per frame (10 per second), CLEAR / RAISED / OBSTACLE with a distance. The planner decides
motion. The contract: on RAISED the planner crawls (50 mm/s [2 in/s] or slower); on OBSTACLE it stops.

The design rules I built it to:
1. Always stop for anything that reads tall or stands up: socks, a 20 mm (0.8 in) block, a dome (a computer mouse), pet-waste proxies.
2. Crawl onto thin mats, rugs, carpet edges and 4.5-10 mm thresholds, even if very flat items (cords, ribbons, flat socks)
   get crawled over.
3. A thick mat may stay a stop.
4. No false stops on clear floor.
5. Self-calibrate: no manual setup for mount tilt, lean or drift.

**Suggested version: profile `rc1`** (module `oomwoo_near_field/oomwoo_near_field/zone_space.py`). It is the
2026-11-17 version (round 41) plus six rounds of changes (appendix A). One choice is mine rather than the pre-set rule's:
round 47's rule picked a guarded variant (`r47h`). `rc1` is the unguarded variant (`r47g0`). It passed every check, and
the guard blocked almost all of the round's gain (appendix A).

**Status: not production-ready.** It works well on the recordings I have. It has never driven the robot live, it is not yet
wired into the ROS 2 node, and the real data covers one carpet, one thin mat and one thick mat.

## 2. Results on the real robot
Recordings of 2026-11-16 (hand pushes) and 2026-11-17 (driven by the Neato's wheels at 50 and 150 mm/s, odometry logged),
replayed offline through the detector. Every round was also checked on slowed and repeated-frame copies of these runs.

| Case | Wanted | rc1 | Round 41 |
|---|---|---|---|
| Must-stop drives: socks across (5), sock along the centre line, 20 mm block (2), approach to a sock, sock 4-8 in past a mat (4); 8 at 50 mm/s, 5 at 150 mm/s | stop | **13 of 13 stop** | 13 of 13 stop (on the 4 mat runs: at the mat edge) |
| Sock past a mat or on a mat (P4, P8d, F5d) | stop for the sock | crosses the thin mat, stops 3.9-5.4 in [98-137 mm] before the sock | stopped at the mat edge, before reaching the sock |
| Thin mat: 5 drives + 11 slowed replays | cross with no stop | **16 of 16** | 0 of 16 (a 0.4-0.8 s stop at the edge, or stayed stopped) |
| Thin mat, hand pushes P2 / P2b, 6 replay variants each | cross with no stop | 6 of 6 / 2 of 6 | 0 of 6 / 0 of 6 |
| Thick mat: 3 drives + sock 4 in past it | stop allowed | 4 of 4 stop at the edge | 4 of 4 |
| Sock lying along the thick mat (P6b) | stop | stops 2.5 in [63 mm] away | same |
| 40 min of empty carpet, robot standing | no stop | 0 OBSTACLE | 0 |
| Still takes of items and mats (2026-11-16, 2026-11-17) | unchanged | same as round 41, except 2 sensor-B frames on a sock that now read OBSTACLE instead of RAISED | - |

- The 4 P2b variants that stop are repeated-frame copies (each frame shown 2-4 times to fake a slower push). The as-recorded
  and slowed copies (each frame once) cross. Repeated frames make a still image look like a long, unchanging bump.
- 15 of the 21 2026-11-17 drives ran at 49-50 mm/s, so the contract's crawl speed is in the data. The thin mat crosses at
  both 50 and 150 mm/s.
- Stop distances on the 5 drives with a measured end gap were 2.2-4 in [56-102 mm] in round 41. rc1 is never later than round 41
  on those drives.
- Self-calibration: a slow turn in place calibrates both sensors (both days). An injected slow sag of the mount to 4 deg
  gave 0 false stops in 20 runs (round 36). How the robot sits on each placement is re-levelled at start-up (round 41).

## 3. Results in simulation
Gazebo, a 76 mm (3.0 in) level mount, real bench noise added, about 7,000 recorded trials replayed offline. Two
calibration variants (orig / recal), each at two speeds:
- **crawl:** slowed to 50 mm/s within 0.4 m (16 in) of a rug or threshold, as the contract asks;
- **full speed:** 0.2-0.3 m/s with no slow-down, the worst case (a planner that ignores RAISED).

| Row | Wanted | rc1 crawl | rc1 full speed | Round 41 crawl | Round 41 full speed |
|---|---|---|---|---|---|
| Empty rug 5 mm, crossed | cross | 174, 223 of 282 | 175, 134 of 282 | 23 of 282, 139 of 300 | 3 of 282, 33 of 300 |
| Empty rug 8 mm, crossed | cross | 84, 90 of 282 | 256, 247 of 282 | 3 of 282, 30 of 300 | 3 of 282, 21 of 300 |
| Empty rug 10 mm, crossed | cross | 156, 224 of 280 | 265, 273 of 280 | 18 of 280, 80 of 298 | 1 of 280, 9 of 298 |
| Ramps, bevels, thresholds 4.5-10 mm, crossed | cross | 46, 56 of 112 | 94, 103 of 112 | 9, 31 of 112 | 12, 25 of 112 |
| Thresholds 20 mm | (cannot be climbed) | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| Objects on open floor (18 kinds), caught | stop | 67, 59 of 72 | same | 63, 58 of 72 | same |
| Clear floor, ideal, 3.3-3.4 km | no stop | 0 | 0 | 0 | 0 |
| Clear floor degraded (thick pile, dark pile, strong light), 0.6 km | no stop | 47, 3 stops (78, 5 per km) | 47, 3 | 47, 3 | 46, 3 |
| Contacts (ran into an item) | 0 | 0, 1 (an 8 mm cord at a rug edge) | 0, 0 | - | - |
Pairs are orig, recal. Round-41 recal rows have slightly more trials (298-300), from a different set of dropped runs.

**In the sim, crawling crosses fewer rugs than full speed.** The opposite is true on the real robot, where the thin mat crosses
at 50 mm/s. Some rules count frames, so at a crawl a bump stays in view for more frames, and the sim does not tilt the robot
on a climb the way the real one does (4-6 deg). Treat the crawl rug numbers as a lower bound. A fix (distance-based counts) was
tried and dropped because it added a real false stop (appendix A).

**Tall items on or at a rug (rc1), caught / missed, both calibrations summed:**
| Item | crawl (contract) | full speed (worst case) |
|---|---|---|
| 20 mm block at a rug edge | 52 / 0 | 45 / 3 |
| Sock at a rug edge | 51 / 0 | 45 / 3 |
| Pet-waste proxy at a rug edge | 80 / 13 (mostly at the rug's far end) | 42 / 70 |
| Block, sock or pet-waste on a rug | 276 / 0 | 276 / 6 |
Only trials whose recording reached the item are counted. Many rug trials end before it, because the detector that recorded
them stopped the robot first. Round 47 cut block + sock misses on or at rugs at full speed from 18 to 9 (of 2,432 trials).

## 4. Known limits and costs (most serious first)
1. **Never run live.** All results are offline replays. The detector has not yet driven the robot together with a planner.
2. **Not wired into ROS 2.** `zone_space.py` is a Python module fed raw 8x8 frames, odometry and an optional pitch. The
   package's ROS 2 node runs an older detector. Wiring, topics and a `base_link` output are still to do.
3. **Few real surfaces.** One carpet, one thin mat, one thick mat, a few socks, the block and the dome, over two days.
   No real door thresholds, hard floor, hardwood-to-carpet edges or other rugs: those numbers are simulation only.
4. **Pet-waste proxy at a rug's far end:** 13 missed of 93 at a crawl, 70 of 112 at full speed. This breaks rule 1 in the sim,
   and it is not solved.
5. **Thin-mat margin.** The thin mat reads up to about 19 mm, 1 mm under the "too thick" line (20 mm above the calibrated
   floor). Shifting every height up 1 mm: 15 of 16 crossed; 2 mm: 14 of 16 (measured on round 45; that rule is unchanged).
   A stop here is the safe failure, but calibration drift matters.
6. **Flat items are crawled over (accepted, rule 2).** 8 mm cords at a rug edge are caught only 0-116 of 309-330 trials.
   2-5 mm blocks, a 3 mm ribbon and a 4 mm cord are caught about 1 of 223. On open floor the 8 mm cord is caught 0-4 of 6.
7. **Degraded floors in the sim** (thick or dark pile, strong light) still give 5-78 false stops per km, as in round 41.
   I have no real data for them.
8. **Centre strip.** Items straight ahead between the two sensors are seen late, and their distance reads 1-3 in long
   (flagged by `dist_unobserved`). Not re-measured since round 41, which had one false early stop there (7.8 in).
9. **Speed.** At 150 mm/s stops are confirmed late. The planner must slow on RAISED.
10. **20 mm thresholds are a stop**, like the 20 mm block: height alone cannot tell them apart.
11. **Mount height.** The sim mount is 76 mm; the OOMWOO CAD mount is about 66-69 mm (2.6-2.7 in), close to my 65 mm
    bench. Sim catch distances are about 10-13 % optimistic.
12. **Tuned on this data.** The 2026-11-17 drives were used for tuning from round 44, and the 2026-11-16 pushes from round 45.
    There is no untouched real test set yet. A held-out simulation set is kept privately and has not been used.
13. **One extra sim stop from rc1's choice:** the empty 8 mm rug at a crawl, 85 -> 84 of 282 crossed.

## 5. Coverage of the RFC's requirements
| RFC item | Status |
|---|---|
| Detect below-LiDAR obstacles (cable, sock, low threshold) | Socks, block, dome: yes (real). Pet-waste proxy: yes on open floor and on rugs, gaps at rug ends (sim). Cables: flat ones accepted as missed. 20 mm threshold: reported as an obstacle |
| Publish distance and bearing in `base_link` | Distance per sensor and robot-level; remembered regions in the odometry frame. Not yet published as a ROS topic |
| Robot does not run over flagged items | Not tested closed-loop (open-loop replays only) |
| Low false-positive rate on clear floor | Real: 0 in 40 min standing; driving, see section 2. Sim: 0 in 3.4 km ideal, 5-78 per km on degraded floors |
| Vacuum-Wars-style 24-object score | Not computed. Sim open floor: torture mix (5 items in one robot width) 16 of 16, shoes 39 of 40, pet-waste proxies 55-80 mm 45 of 48, a low 15 mm pet-waste dome 7 of 16. Real: socks, block, dome only |
| Light and darkness | ToF uses its own infrared light; no real runs in the dark. The sim does not model light except one strong-light floor |
| Two or more floor types | Real: one carpet (plus two mats). Sim: several |
| Min detection and reaction distance | Stop distances in section 2. Reaction depends on the planner |
| FoV coverage and the seam between sensors | About 126 deg total; the centre strip is a known weak spot (limit 8) |
| Latency, frame rate, compute | 10 frames per second per sensor. Compute per frame and on a Pi: not measured |
| Headless regression tests | 504 passed, 1 skipped, 1 expected failure in this repo (`python -m pytest -q`); the per-round sim and real replay scripts are not included |
| Documented and reproducible | This summary plus the bounce-room results; per-round specs and replay scripts are kept privately |

## 6. What I propose next
1. **Live, closed-loop test on the robot** with `rc1` frozen and the expected results written down first: the same socks,
   block, dome and both mats, with the planner crawling on RAISED and stopping on OBSTACLE (wheels only, short and slow,
   someone present).
2. **Wire `zone_space` into the ROS 2 node**, publish its output, and measure latency and compute per frame.
3. **Real recordings of new surfaces** when convenient: a door threshold, hard floor, a hardwood-to-carpet edge, another rug.
4. **IMU pitch into the heights** (an option exists, `trav_pitch`, off). It would correct the rug-lip height drop directly.
5. **Planner decisions** for the team: what a sensor FAULT means, the speed rule near RAISED, and the crawl speed.

## 7. How it was tested
- Each round: a written plan, reviewed independently by two AI reviewers before building. Pass criteria and a tie-break were set before
  measuring, and the winner was picked mechanically (one stated exception: `rc1`, section 1).
- Older versions are kept bit-identical, checked by hash every round, so any result can be re-run.
- The key numbers were re-run separately from the build of each round.

## Appendix A. How I got here
| Round | What changed | Why | Result |
|---|---|---|---|
| 41 | Remembered regions, start-up gate, re-level for how the robot sits, distance flags | False early stops (9 of 42 sensor-runs) | 1 of 42 left; mats and rugs stopped at the edge |
| 42 | "Mat ahead": defer the edge stop on a thin rug | Rugs refused | Small gain |
| 43 | Bump stop, tall / narrow veto, freeze the floor level while the nose pitches up on a climb | Make crawling safe before allowing it | Building blocks for 44 |
| 44 | **Crawl onto wide, flat, low surfaces** (my design decision) | Rugs and thin mats must be crossed | Thin mat 16 of 16; sim rugs and thresholds mostly crossed. Lost P6b |
| 45 | Thick mat stays a stop (20 mm or more above the calibrated floor in two neighbouring lanes) | Restore P6b; the thick mat reads like the 20 mm block | P6b stops again |
| 46 | Narrow bump on a mat (one lane 8 mm above the mat, both neighbours lower, 2 frames) | A sock on the thin mat was caught late | P4 sock stops 1 in earlier (3.9 -> 4.9 in [99 -> 124 mm]) |
| 47 / rc1 | Local contrast: 1-3 lanes 12 mm above the median of their own ring, on or at a mat or rug | At a rug's lip the nose pitches up and every height reads 10-25 mm low, so a block reads like the rug | Sim block + sock misses 18 -> 9; F5d sock stops 4.0 -> 5.4 in [102 -> 137 mm] |

**Tried and dropped:**
- *Distance-based counts* (round 47 plan). They fixed a sim-only effect, but added a real false stop (P2b) and delayed real
  stops by 0.8-1 in [20-25 mm].
- *A guard on the round-47 test* (`r47h`): the lowest lane must also be 8 mm above the floor level in use. At the rug lip
  those lanes read only 5-8 mm, so it blocked 8 of the 9 block catches. The mat-corner case it was meant to prevent
  already stops (48 of 48 synthetic cases).
- *More sensitive round-46 settings* (6 mm): each cost a few sim rug items or crossings.
- *Telling a sock lying flat along a mat from the mat* (P6b): about 2 mm of height difference, not possible.

## Appendix B. Glossary and where things are
- **Lane / ring:** each sensor's floor view is 8 lanes across and 3 rings deep (near, mid, far).
- **Round / profile:** each round adds options to `zone_space.py`. A profile (`r41`, `rc1`, ...) is a named set of options.
- **Open-loop replay:** recorded frames are fed to the detector afterwards. Its output does not steer the recorded robot.
- **Slowed / repeated-frame copies:** a recording replayed with a slower clock (each frame once), or with each frame repeated
  to fake a slower move. The repeated-frame copies exaggerate still images.
- **Run codes:** P = hand push or slow drive, F = fast (150 mm/s) drive, d = driven. For example: P4 = sock on the thin mat,
  P6b = sock along the thick mat, F5d = fast drive with a sock 8 in past the thin mat.
- **Code:** `oomwoo_near_field/oomwoo_near_field/zone_space.py` (profile `rc1`); tests `tests/test_round4*.py`.
- **Real recordings:** `bench/data/` (see its README).
- **Per-round specs and replay scripts:** kept privately, available on request.
