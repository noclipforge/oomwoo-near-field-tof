# OOMWOO near-field ToF detector (rc1)

Detection of low obstacles just in front of the robot, from two VL53L7CX time-of-flight sensors. This is release
candidate 1 (rc1). I built it for the OOMWOO robot vacuum project. It is a work in progress, not production-ready.

## What it does
It looks at the floor just ahead and reports one of three things, with a distance:

- **CLEAR**: nothing there.
- **RAISED**: something low and flat, like a rug edge or a mat.
- **OBSTACLE**: something that stands up, like a sock, a block or a shoe.

It only detects. It never drives the robot and never publishes `cmd_vel`. The idea is that the planner crawls (50 mm/s or
slower) on RAISED so the robot can climb onto rugs and mats, and stops on OBSTACLE. The design rules: always stop for things
that stand up; cross thin mats, rugs and low thresholds; no false stops on clear floor; calibrate itself (mount tilt, lean and
drift need no manual setup).

## Hardware I used
Two VL53L7CX 8x8 sensors (Pololu carrier boards) in a 3D-printed bracket on the front of a Neato, about 65 mm above the
floor and aimed about 30 deg left and right, close to level. The OOMWOO CAD puts them at about 66-69 mm, so this is close but not
the final robot. An ESP32 reads both sensors (10 frames per second each) and sends them to a PC. The firmware, wiring and
recording tools are in `bench/`.

## Results
rc1 against my earlier version (round 41). Full numbers and the limits are in [`docs/RESULTS_rc1.md`](docs/RESULTS_rc1.md).

![rc1 in three numbers](docs/img/discussion_rc1_headline.png)

![Earlier version vs rc1](docs/img/discussion_rc1_versions.png)

- Real robot, replayed recordings: 13 of 13 must-stop drives stop (socks, a 20 mm block), the thin mat is crossed in 16 of 16
  (earlier version: 0 of 16), the thick mat stays a stop, and 40 minutes of empty carpet gave 0 OBSTACLE.
- Gazebo, about 7,000 recorded trials (scored with a harness that is kept privately): rugs of 5-10 mm and low thresholds are crossed 2.5-5 times as often at a crawl.
- Bounce room (the simulated robot drives around a cluttered room on its own, 20 runs of 10 minutes): rc1 ran into a standing
  item 2 times in 345 meetings, against 25 of 39 with the detector switched off, and made no false stops in 722 m.
  See [`docs/RESULTS_bounce_room.md`](docs/RESULTS_bounce_room.md).

![Bounce room: hits on standing items, detector off vs rc1](docs/img/discussion_bounce_hits.png)

Trade-offs I chose: very flat things (cords, ribbons) get crawled over, and the thick mat (about 20 mm) stays a stop.

## How it was tested
- **Real recordings, replayed offline:** hand pushes, still takes and drives on the Neato's own wheels at 50 and 150 mm/s,
  plus 40 minutes of empty carpet. The recordings are in `bench/data/` (see `bench/data/README.md`). The replay scripts that
  fed them through the detector are not in this repository yet.
- **Gazebo (ROS 2 Jazzy, gz-sim 8):** about 7,000 trials of 18 kinds of objects, rugs, thresholds, ramps and degraded floors.
  The world files and the world and scenario generators are here; the scoring harness is kept privately.
- **Bounce room:** closed-loop runs in a simulated cluttered room. The harness for it is kept privately; the results are in
  `docs/RESULTS_bounce_room.md`.
- **Unit tests:** `python -m pytest -q`.

## Status and what is left
- It has never driven the real robot live. All results are offline replays.
- The ROS 2 node in `oomwoo_near_field/` still runs an older detector (`core.py`). The rc1 detector is the Python module
  `oomwoo_near_field/oomwoo_near_field/zone_space.py` (profile `rc1`), fed raw 8x8 frames, odometry and an optional pitch. Wiring
  it into the node, publishing its output and measuring latency and compute are still to do.
- Real surfaces so far: one carpet, one thin mat, one thick mat. No real door thresholds, hard floor or other rugs.
- Weak spots: a low 15 mm dome (a computer mouse) and doorway thresholds or rug edges approached at full speed (the thresholds
  are tuned for a crawl); a pet-waste stand-in at a rug's far end; the strip straight ahead between the two sensors.
- Tuned on this data, so there is no untouched real test set yet.
- Next: ROS 2 wiring, then a live closed-loop test with the planner crawling on RAISED and stopping on OBSTACLE.

## Repo layout
```
oomwoo_near_field/   ROS 2 ament_python package (zone_space.py = rc1; core.py = the older detector the node runs)
  oomwoo_near_field/   detector modules
  config/ launch/      node parameters and launch file
  worlds/              Gazebo test worlds and their ground truth
  test/                package unit tests
tests/               tests for the detector, calibration, sensor model and world generators
tools/               zone sensor model (zone_sensor.py, zone_world.launch.py), rug texture, world and scenario generators
bench/               ESP32 logger firmware, capture / build / OTA tools, and bench/data (real recordings)
docs/                results (rc1, bounce room) and images
```

## Running things
- Tests, from the repo root (Python 3.10+ with numpy, pandas and pytest; no ROS needed): `python -m pytest -q`.
  Currently 504 passed, 1 skipped, 1 expected failure; the skipped test needs ROS.
- Gazebo world: needs ROS 2 Jazzy, gz-sim 8 and the OOMWOO `oomwoo_gazebo` package. `tools/zone_world.launch.py` starts a world
  with the dense two-board ToF sensor (`ros2 launch tools/zone_world.launch.py headless:=true world:=...`); the worlds are in
  `oomwoo_near_field/worlds/` and are rebuilt by `tools/gen_worlds.py`, `tools/gen_scenarios.py` and `tools/gen_rfc_cells.py`.
  The harness that drove and scored the trials, and the bounce-room harness, are kept privately.
- Firmware and recording: `bench/README.md` and `bench/PROCEDURE.md` (record with `bench/tools/capture.py`). Copy
  `bench/firmware/bench_logger/wifi_secrets.example.h` to `wifi_secrets.h` and fill in your own Wi-Fi if you use Wi-Fi, and set
  your own `OTA_PASS` (OTA stays off without it).
- Security: the logger's TCP stream (port 3333) has no authentication and OTA is protected only by that password. Use them on a
  trusted LAN only, never on an open or shared network.

## License
Apache-2.0, see `LICENSE`.

## AI assistance
Built with AI assistance (Claude, via Claude Code). I directed the work, and I tested and reviewed it. Commits carry
`Co-Authored-By` trailers.
