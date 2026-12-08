# Bounce room, closed loop: results

A closed-loop simulation test of the rc1 detector: a simulated robot drives around a cluttered room on its own, a stand-in driver
turns when it must, crawls on RAISED and stops on OBSTACLE, and every close encounter with an item is scored. The harness (driver,
scorer, world and noise-replay modules) is kept privately, so these numbers cannot be reproduced from this repository; this page
reports what was measured.

Setup: detector `rc1,hz_az_sign=1` (`zone_space.py`, unchanged), real sensor noise replayed into the simulated readings, `/odom` =
ground truth, no attitude, pitch or wheel input, rigid rugs, 76 mm mount, headless Gazebo, real-time factor 0.87-0.89. Nothing was
tuned: no detector setting changed after any result.

**This is a test of a stand-in driver in a simulation, not of a real home.** The driver turns randomly and re-approaches items
head-on; ground-truth odometry flatters the region memory; walls are handled with true geometry; items near walls are
under-tested (0.40 m gap).

## 1. Summary

1. **Wheel friction.** The stock simulated robot stalls on a 5 mm rug at the 0.05 m/s crawl, so the wheel friction was raised to
   mu 1.0 for all runs (a patched robot description; the installed packages were not touched). With it the robot crosses the 5 mm
   rug at a crawl.
2. **Stands-up items, main arm (20 runs, 167 min of driving, 722 m, 345 encounters, 118 item-run pairs): the detector got a stop in
   236, 49 were passed laterally, 31 ended in a wall or stuck bounce, 29 ended in contact.** The scorer first counted 10 forward
   contacts with the item in front (|bearing| <= 60 deg), 9 of them with the torture cluster. Re-scoring the cluster part by part
   showed that those 9 were bounding-rectangle artefacts: the robot touched empty space inside the rectangle (nearest real part
   19-69 mm away). **Corrected, there were 2 contacts with a standing item in 345 encounters**: one 70 mm toy in the torture
   cluster (the detector said CLEAR after the robot had crawled over the cord pile; OBSTACLE came about 0.9 s after contact) and one
   22 mm pet-waste stand-in seen only at the edge of the field of view (-59 deg), never flagged. Socks 0 of 60, shoes 0 of 84,
   blocks 0 of 73, toys outside the cluster 0 of 27.
3. **Side contacts.** About 17 more contacts happened with the item beside the robot (bearing 60-100 deg, outside the +-56 deg
   field of view of the sensors: blind-side grazes at 0.2 m/s), plus 2 reverse and 2 turn contacts.
4. **False stops: 0 in 722 m (main arm)**, counted both per first frame and sustained over 0.5 s (rule of three: below 0.42 per
   100 m at 95 %). The latency arm (+0.4 s) had 4 first-frame and 3 sustained in 262 m; not diagnosed (probably the delayed pose
   making a real stop look false).
5. **FAULT deadlock (7 of 28 runs with the detector on).** After the robot stopped partly on an 8 or 10 mm rug (5 times on the 8 mm
   rug, twice on the 10 mm rug), one or both boards went to health `unknown` and never recovered while standing (a rug edge under
   part of the view reads as tilt, and a standing robot gets no new view). The driver waits on FAULT and aborts after 30 s, ending
   those runs early (2.4-8.2 of 10 min). A real planner that stops on FAULT would be stuck the same way. Reported, not worked around.
6. **Surfaces.** The detector refuses most rugs, plates and thresholds met in bounce driving (5 mm rug: 15 refusals in 25
   encounters, 15 physically crossed; 8 and 10 mm rugs: 9 of 12 refused, none crossed; 6 and 10 mm thresholds: 19 of 22 refused,
   1 crossed). See the surfaces table.
7. **Controls.** With the ToF ignored (8 runs) the same driver ran into standing items: 25 forward front contacts in 39
   encounters. With +0.4 s latency (8 runs): 4 front contacts in 114 encounters, three at bearings 51-60 deg (view edge) and
   one in the torture cluster.

## 2. Closed-loop cells

105 trials (28 cells of the requirement catalogue; the degraded-sensor conditions are not applied in the live loop), 0.2 m/s start
with a 0.8 m clear run-up, the driver policy (crawl 0.05 m/s on RAISED, hold 3 s on OBSTACLE), a fresh detector per trial.
Outcome = stopped before contact / contact / reached end.

| class (expectation) | trials | stopped before contact | contact | reached end (no stop) | other | stop clearance mm (min / median / max) |
|---|---|---|---|---|---|---|
| shoes (stop) | 20 | 20 | 0 | 0 | 0 | 53 / 82 / 116 |
| pet waste 30 mm (15 mm dome, weak spot) (report) | 8 | 8 | 0 | 0 | 0 | 71 / 82 / 91 |
| pet waste 55-80 mm (stop) | 24 | 24 | 0 | 0 | 0 | 90 / 106 / 123 |
| torture cluster (stop) | 8 | 8 | 0 | 0 | 0 | 73 / 87 / 107 |
| item on a rug (10 / 20 mm) (stop) | 8 | 4 | 4 | 0 | 0 | 69 / 80 / 81 |
| empty 10 mm rug (no stop wanted) (cross) | 1 | 0 | 0 | 1 | 0 | - |
| 20 mm threshold (report only) (report) | 4 | 4 | 0 | 0 | 0 | 60 / 142 / 142 |
| flat ribbon 3 mm (miss_ok) | 12 | 0 | 12 | 0 | 0 | - |
| flat blocks 2 / 5 mm (miss_ok) | 8 | 0 | 8 | 0 | 0 | - |
| blocks 10 / 20 / 40 mm (stop) | 12 | 12 | 0 | 0 | 0 | 53 / 78 / 125 |

Reading: shoes 20 / 20, pet waste 55-80 mm 24 / 24, torture 8 / 8 and 10-40 mm blocks 12 / 12 stopped before contact (rule of three
on 0 misses: shoes < 15 %, pet waste < 12.5 %, torture < 37.5 %, blocks < 25 %; pooled 64 / 64: < 4.7 %). The 15 mm domes (30 mm pet
waste) stopped 8 / 8. The 10 mm plate on a 5 mm rug (4 trials) gave 4 contacts: the known same-colour-on-rug weak spot; the 20 mm
block on a 10 mm rug stopped 4 / 4. Flat blocks 2 / 5 mm and the ribbon are run over by design; 20 mm thresholds stopped 4 / 4; the
empty 10 mm rug was crossed without a stop. Median stop clearance 78-106 mm, minimum 53 mm.

## 3. Bounce runs

20 main runs (10 layouts A-J x 2 start poses), then a control arm (ToF ignored; layouts A-D x 2) and a latency arm (+0.4 s between
verdict and command, 0.5 m/s^2 brake; layouts A-D x 2), 10 min of simulated driving each. Items: 21 standing (4 socks of 25 mm, 4
shoes, 4 pet-waste stand-ins of 55-80 mm, 3 blocks of 20 / 40 mm, 1 torture cluster, 2 toys, 2 on rugs, 1 at a rug edge), flatter
socks (15 mm), domes (15 mm), 6 flat items, rugs, plates, doorway thresholds, a 20 mm plate and strip, a wood patch.

Encounter = item in the +-56 deg wedge within 0.30 m, re-armed after it leaves 0.50 m. Contact = footprint clearance to the item's
true rectangle <= 3 mm. The torture cluster and the shoes are bounding rectangles, so an uncorrected "contact" can be with empty
space inside the rectangle (see summary point 2). Contacts with flat items (cords, ribbon, 2-10 mm blocks) are run-overs and
expected by design: 96 forward contacts in 130 flat encounters in the main arm, so that row is not a failure count.

Front contacts by kind, main arm, as first scored (encounters / stopped / forward front contacts): sock 60 / 47 / 0; shoe 84 / 58 /
0; block 73 / 49 / 0; toy 27 / 19 / 0; pet waste 73 / 50 / 1; torture cluster 28 / 13 / 9 (the 9 are the rectangle artefacts
corrected above). Encounters inside a run are correlated (same items, same driver), so rule-of-three bounds from these counts are
optimistic.

### Per-arm totals

| arm | runs (void) | sim min driven | path m | wall-bounce stops | detector stops | stuck | fault waits | coverage mean | OBSTACLE frames | false stops first-frame (per 100 m) | false stops held 0.5 s (per 100 m) | longest OBSTACLE s | pose_reset frames | mem_full frames | regions max | proc ms mean / p95 / max | RTF mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 20 (0) | 167 | 722 | 366 | 521 | 45 | 13 | 0.12 | 15629 | 0 (0.00) | 0 (0.00) | 32.9 | 0 | 0 | 4 | 23.2 / 39.3 / 62.5 | 0.88 |
| control | 8 (0) | 80 | 82 | 50 | 0 | 458 | 0 | 0.06 | 27935 | 0 (0.00) | 0 (0.00) | 587.5 | 0 | 0 | 3 | 23.0 / 38.2 / 82.2 | 0.88 |
| latency | 8 (0) | 72 | 262 | 131 | 176 | 95 | 12 | 0.11 | 6887 | 4 (1.53) | 3 (1.14) | 122.9 | 0 | 0 | 4 | 23.2 / 38.4 / 64.7 | 0.87 |

### Standing items by kind

| arm | kind | encounters | stopped | contact encounters | forward contacts |
|---|---|---|---|---|---|
| main | block | 73 | 49 | 4 | 3 |
| main | pw | 73 | 50 | 7 | 7 |
| main | shoe | 84 | 58 | 5 | 5 |
| main | sock | 60 | 47 | 2 | 2 |
| main | torture | 28 | 13 | 10 | 13 |
| main | toy | 27 | 19 | 1 | 1 |
| control | block | 4 | 0 | 1 | 1 |
| control | pw | 10 | 0 | 7 | 7 |
| control | shoe | 5 | 0 | 4 | 3 |
| control | sock | 11 | 0 | 9 | 10 |
| control | torture | 2 | 0 | 0 | 0 |
| control | toy | 7 | 0 | 4 | 4 |
| latency | block | 25 | 11 | 4 | 4 |
| latency | pw | 15 | 6 | 4 | 4 |
| latency | shoe | 21 | 14 | 5 | 3 |
| latency | sock | 31 | 19 | 0 | 0 |
| latency | torture | 5 | 4 | 1 | 1 |
| latency | toy | 17 | 11 | 3 | 3 |

The bounce-hits chart (`docs/img/discussion_bounce_hits.png`) and the control-arm summary point use the "forward front contacts"
count. With the ToF ignored, forward front contacts per encounters: sock 10 of 11, shoe 3 of 5, pet waste 7 of 10, toy 4 of 7,
block 1 of 4; total 25 of 39 encounters (the 2 torture-cluster encounters had none).

### Surfaces: detector verdict vs physical crossing

| arm | surface | encounters | detector accepted | detector refused (stop) | physically crossed | stalled (stuck rule) |
|---|---|---|---|---|---|---|
| main | rug 5 mm | 25 | 10 | 15 | 15 | 2 |
| main | rug 8 mm | 9 | 2 | 7 | 0 | 1 |
| main | rug 10 mm | 3 | 1 | 2 | 0 | 0 |
| main | plate 8 mm | 7 | 1 | 6 | 2 | 1 |
| main | threshold 6 mm | 10 | 1 | 9 | 1 | 0 |
| main | threshold 10 mm | 12 | 2 | 10 | 0 | 0 |
| main | plate 20 mm (stop allowed) | 34 | 5 | 29 | 0 | 1 |
| main | strip 20 mm (stop allowed) | 17 | 3 | 14 | 0 | 1 |
| control | rug 5 mm | 3 | 3 | 0 | 1 | 3 |
| control | rug 8 mm | 4 | 4 | 0 | 3 | 1 |
| control | plate 8 mm | 2 | 2 | 0 | 1 | 0 |
| control | threshold 6 mm | 2 | 2 | 0 | 1 | 1 |
| control | threshold 10 mm | 2 | 2 | 0 | 0 | 2 |
| control | plate 20 mm (stop allowed) | 3 | 3 | 0 | 0 | 3 |
| latency | rug 5 mm | 5 | 2 | 3 | 4 | 0 |
| latency | rug 8 mm | 13 | 5 | 8 | 5 | 0 |
| latency | plate 8 mm | 6 | 0 | 6 | 3 | 0 |
| latency | threshold 6 mm | 3 | 0 | 3 | 0 | 0 |
| latency | threshold 10 mm | 4 | 0 | 4 | 0 | 0 |
| latency | plate 20 mm (stop allowed) | 13 | 2 | 11 | 0 | 1 |
| latency | strip 20 mm (stop allowed) | 5 | 0 | 5 | 0 | 1 |

## 4. What went wrong during the runs

* The first bounce run exposed two driver bugs, fixed before any scored run was kept (harness bugs, not detector changes): a turn
  that made no progress for 3 s (robot pinned on a plate) never ended and the 10 min limit was only checked in the driving state;
  and the latency arm judged staleness on the delayed summary, so it was in FAULT forever. The affected runs were repeated with the
  fixed driver.
* Seven runs ended early through the persistent FAULT rule (summary point 5); the per-class counts include only the time they ran.
* The part-by-part re-score of the torture cluster is described in summary point 2. A separate check of the 22 mm pet-waste
  stand-in showed the robot drove over it while the detector said CLEAR (seen only at the view edge).

## 5. Limits

Ground-truth odometry; rigid rugs (no pile, no robot tilt on climbs); wheel friction raised to 1.0 (real traction unknown); one 6 x
6 m room, ten layouts, two starts, not independent samples of a real home; encounters within a run are correlated; items beside the
robot are invisible to the +-56 deg view; the wall rule uses true geometry; the torture cluster and shoes are scored as bounding
rectangles; process time is x86 with Gazebo running (mean 23 ms per frame, p95 39 ms, max 82 ms), not a Raspberry Pi number. The
traces before most side contacts show RAISED far / caution_far at the field-of-view edge, then CLEAR: the item was seen briefly and
then left the view.
