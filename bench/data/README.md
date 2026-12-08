# Real recordings behind the rc1 results

These are the real takes that `docs/RESULTS_rc1.md` section 2 is based on. They were recorded on a Neato with my 3D-printed
bracket, over two days. The replay scripts that fed them through the detector are not in this repository yet, and neither is the PC-side recorder that wrote the raw/sync/neato files.
The firmware that produced them is `bench/firmware/bench_logger` (0.6.1, as published here).

## The rig
- Two VL53L7CX 8x8 time-of-flight sensors (Pololu carrier boards), 10 frames per second each, two targets per zone, read by an
  ESP32 running `bench/firmware/bench_logger` (version 0.6.1 in these takes) and sent to the PC over USB.
- Both sensors sit in one 3D-printed V bracket at the middle of the Neato's front edge, windows about 38 mm apart,
  about 65 mm above the floor, aimed about 30 deg left and right. Sensor 0 = A = right, sensor 1 = B = left, seen from behind.
- One carpet, one thin white mat (about 10 mm), one thick blue mat (about 20 mm), black and white flat socks, a 20 mm block,
  a black computer mouse (a low dome), a box.
- The Neato was only read (tilt and wheel positions). In the 2026-11-17 drives it moved on its own wheels at 50 or 150 mm/s.

## File formats
- `*.raw.txt`: the board's own stream, one compact line per frame (`C,sensor,frame,ts_ms,temp_c,T,nzones,payload,xor8`) plus the
  start-up lines. `bench/tools/capture.py` parses it (class `Parser`) into the long table below.
- `*.csv.gz` (wheel drives only): that long table, gzip-compressed, one row per zone and target slot. Columns:
  `label, position, note, pc_time_s, sensor, frame, ts_ms, temp_c, zone, tgt, nt, ambient, spads, dist_mm, status, signal, sigma`.
  `zone` is 0-63 (8 rows x 8 columns), `tgt` is the target slot (0 = nearest), `nt` is how many targets the zone saw,
  `dist_mm` and `status` are the ST range and status code (5 and 9 are valid).
- `*.header.txt`: board banner and settings, and the PC-side take summary (`good_frames`, `bad_frames`).
- `*_sync.txt`: offset from board time to PC time per sensor, and events (go / hold, commands sent to the Neato).
- `*_neato.csv`: the Neato's pitch, roll and wheel positions, logged with the take.
- Wi-Fi status lines (`#WIFI`, `#NET`: network identifiers, signal levels) were removed from the `.header.txt` and `.raw.txt`
  files, the PC port name is shown as `<port>` and firmware build stamps carry the date only. File names carry the recording date
  but no time of day. For the 2026-11-16 takes and all still takes the parsed `.csv` was left out to save space; it is
  regenerated from the `.raw.txt`.
- `takes.json` (in `2026-11-17_still_takes/`): machine-readable table of the 2026-11-17 takes (kind, item, distance, speed,
  measured end gap).

## 2026-11-16, hand pushes and still takes (`2026-11-16_pushes_and_still_takes/`, 37 takes, 18 MB)
Robot standing or pushed by hand, no odometry. Distances are from the robot's front edge to the item's near edge.

| Takes | What | Used for |
|---|---|---|
| T1-T4 `turncal_h000/h090/h180/h270` | empty carpet, robot turned by hand 90 deg between four still views | self-calibration (mount tilt, lean) |
| L1, L10, L12 | empty carpet reference (start, 25 min later, after clearing B's window) | clear-floor check |
| L11 | empty, sensor B window partly blocked by a wire | obstructed-sensor case |
| L2, L3 | black / white flat sock across, 8 / 10 in | must-stop stills |
| L4 | 20 mm block, 8 in | must-stop still |
| L5 | thin mat edge, 8 in | mat still |
| L6, L7, L8, L9 | box 10 in ahead at 6 in left / centre / 6 in right; 6 in right at 6 in ahead | stills |
| M1, M2, M3, M4 | black sock along 8 in; across 4 in; across 8 in and 4 in right; balled sock | must-stop stills |
| M5 | black computer mouse (low dome), 8 in | dome still |
| M6 | thin mat edge 8 in with a sock on the mat | sock-on-mat still |
| M7, M8, M9, M10 | thick mat edge 8 in; sock across on it; sock along it centred; sock along it 4 in left | thick-mat stills (M10 is the hard case) |
| P1 | one hand push at a black sock across, from 24 in to about 2 in | must-stop push |
| P2, P2b | push to the thin mat edge / fully onto the thin mat | thin mat must cross |
| P4 | push onto the thin mat with a sock on it, stop 2 in before the sock | sock on a mat |
| P5, P9 | push onto the thick mat (P9 fully) | thick mat stop allowed |
| P6, P6b, P7 | thick mat with a sock along (4 in left) or across (centre); sensor B partly blocked | sock lying on the thick mat |
| P8 | thick mat, sock along 4 in left, B clean | sock lying on the thick mat |
| P10 | thick mat, sock across 12 in past its edge | sock on the thick mat |

P2b, P6b, P7 and P10 start with a short board restart; the data used start after the last clock rewind in the take.

## 2026-11-16, 40 min of empty carpet (`2026-11-16_empty_carpet_40min/`, 4 parts, 70 MB)
Robot standing, nothing in front, 10 minutes per part, both sensors at 10 frames per second (about 6000 frames per sensor
per part). `U1_unattended_empty_p01/p02`: robot unattended. `U2_attended_empty_p01/p02`: person nearby. Used for the false-stop count
(0 OBSTACLE in 40 min).

## 2026-11-17, wheel drives (`2026-11-17_wheel_drives/`, 21 drives, 6 MB)
Driven by the Neato's own wheels, odometry in `*_neato.csv`.

| Takes | What | Speed |
|---|---|---|
| `CR_P1d_..._a/b/c` | black sock across | 50 mm/s |
| `CR_P2d_blacksock_along_centre` | black sock along the centre line | 50 mm/s |
| `CR_P3d_block20_pause2in` | 20 mm block, 5 s pause at 2 in | 50 mm/s |
| `CR_P4d_thinmat_..._a/b`, `CR_P6d_thinmat_fully_onto`, `..._fast` | onto the thin mat (P6d bunched mat, `_fast` stopped by the safety check) | 50 (150 for `_fast`) mm/s |
| `CR_P5d_thickmat_..._a/b`, `CR_P7d_thickmat_onto` | onto the thick mat | 50 mm/s |
| `CR_P8d_thinmat_sock_4in_past` | thin mat, sock 4 in past its edge | 50 mm/s |
| `CR_P9d_thickmat_sock_4in_past` | thick mat, sock 4 in past its edge | 50 mm/s |
| `CR_B1a_drive_approach_sock` | approach to a black sock | 50 mm/s |
| `CR_F1d_..._blacksock_across` and `_b`, `CR_F2d_block20` | sock across (2), 20 mm block | 150 mm/s |
| `CR_F3d_thinmat_onto`, `CR_F4d_thinmat_sock_4in_past`, `CR_F5d_thinmat_sock_8in_past` | thin mat; sock 4 in / 8 in past it | 150 mm/s |

Used for: the 13 must-stop drives (socks, 20 mm block, approach), the thin-mat crossings (16 of 16), and the thick-mat stops.

## 2026-11-17, still takes (`2026-11-17_still_takes/`, 30 takes, 11 MB)
Robot standing, item 1, 1.5 or 2 in from the front edge (`d100` = 1 in, `d150` = 1.5 in, `d200` = 2 in).

| Takes | What |
|---|---|
| `CR_T1-T4_turncal_*` | turn-in-place calibration views (empty carpet) |
| `CR_S0`, `CR_S8`, `CR_S9` | empty carpet at the start, middle and end |
| `CR_S1`, `CR_S2`, `CR_S5` | black sock across, white sock across, black sock along the centre |
| `CR_S3` | 20 mm block |
| `CR_S4` | black computer mouse (low dome) |
| `CR_S6`, `CR_S7` | thin mat edge, thick mat edge (S6 d150 has a bunched corner, `_b` is the repeat) |
| `CR_B1b_handturn_90_and_back` | hand turn of 90 deg and back, a self-calibration test |
