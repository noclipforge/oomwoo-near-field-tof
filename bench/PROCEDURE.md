# Bench procedure (non-programmer version)

Read `README.md` first (wiring, install, safety). Time estimates are guesses (UNSURE), not measured. One frame is 1/15 s, so 100 frames take about 7 s.

## Physical setup
- Sensor looks straight down-forward at a flat floor sample, board LEVEL (use a phone/angle gauge, write the reading down).
- Height of the sensor lens above the floor: about 65 mm (the rig's height; the OOMWOO CAD is about 66-69 mm) for the main runs, and repeat with 46 mm. Measure with calipers.
- Two sensors (E): lens centres about 25 mm apart, yaw +30 and -30 degrees.
- Floor: plain bare floor tile or board first; carpet samples later.
- Keep the room lighting the same during a recording; note it (no sun / window / lamp).
- Strip and cord: tape the sensor and strip rig down so only the strip moves. Use a ruler or a stack of 2 mm spacers so every step is 2 mm.

## How recording works
1. Plug in the ESP32, close Arduino Serial Monitor.
2. `python bench/tools/capture.py COM5`. Type a label like `A_4mm_h76_tile` and Enter. Wait for `#READY` (up to about 30 s).
3. While recording, type and Enter: `p N` (mark position N), `p move` (while you are moving things), `n text` (note), `q` (stop and save). File: `bench/data/<label>_<time>.csv`.
4. Summary: `python bench/tools/summarize.py bench/data/<file>.csv --valid` (also run once without `--valid`).
Rule for every position: type `p move`, change the setup, type `p N`, wait 10 s, repeat.

## Step 0: check zones (5 min)
Record `Z0_check`. Hold a card 20 cm in front of the sensor on its left half, then right half, then top, then bottom; type `p left`, `p right`, `p top`, `p bottom`. Summarize: this shows which zone numbers are which side. Write it in the log sheet.

## A. Foreground-strip sweep (about 30 min per strip, 3 strips, 2 heights: about 3 h)
Goal: does a zone report the strip, the floor, a blend, or flip between them?
1. Sensor at 76 mm. Lay a 4 mm cord across the floor at 0.30 m from the sensor, parallel to the sensor's width.
2. Start with the cord just outside the edge of one zone's footprint (watch the printed means; the zone changes when it gets covered).
3. Move the cord 2 mm toward the zone, `p move`, then `p 1`, wait 10 s; continue to position 30.
4. Repeat with an 8 mm cord and a 20 mm flat strip. Label each `A_<strip>_h<height>_<floor>`.
5. Result to look at: the `mean` and `std` of the zones at the edge across positions 1..30: a sudden jump, a smooth slide, or high `std` (switching).

## B. Paired scans (about 1 h per floor type per height)
Distances 0.20, 0.30, 0.45, 0.60 m. For each distance, in a shuffled order (draw from a hat): floor only, 4 mm cord, 8 mm cord, 3 mm shim, 6 x 60 mm bar. One label per scan: `B_<object>_d<mm>_h<height>_<floor>`; record about 10 s (100+ frames), then stop with `q`. That is 20 scans per floor type. Repeat on carpet samples.

## C. Noise and warm-up (about 1.5 h, mostly waiting)
1. Floor only, nothing moving, 0.30 m. Label `C_warm1`. Record 30 minutes, press `q`.
2. Unplug USB, wait 10 s, replug, label `C_warm2`, record 10 minutes. Compare per-zone means between runs (summarize) to see fixed offsets.

## D. Tilt (about 20 min)
Floor only, 0.30 m. Start level (angle gauge). Shim or rotate by 0.1 degree steps, about 10 steps one way and back. Per step: `p move`, change, `p <angle in tenths>`, wait 10 s. Label `D_tilt_h76_<floor>`. Note the angle for each position in the log sheet.

## E. Two sensors (about 45 min, optional)
Set `NUM_SENSORS 2` and rewire per README; re-upload. Yaw +30 / -30 degrees, lens centres about 25 mm apart. Record floor only, then a 4 mm cord across the overlap, 10 s each. Label `E_...`. The file has a `sensor` column (0 and 1).

## Log sheet (copy one row per recording; keep with the CSV files)
| Label / file | Height mm | Pitch deg | Yaw deg | Object | Position (N or distance) | Floor | Lighting | Frames (approx) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| A_4mm_h76_tile | 76 | 0.0 | 0 | 4 mm cord | 1..30 | tile | lamp | 3000 | |

When done, keep the `bench/data` CSV files together with the filled log sheet.
