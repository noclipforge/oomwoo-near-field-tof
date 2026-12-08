# Bench logger: real VL53L7CX sensor test kit

Status: this kit, with the firmware in `firmware/bench_logger` (0.6.1), recorded the real data in `bench/data/` (two sensors, USB or Wi-Fi). The setup text below is the original guide written before the first recording; lines marked UNSURE were not verified.
Purpose: record every zone of a real VL53L7CX so we can see how a zone reports a thin object on a floor. Steps: `PROCEDURE.md`. Record with `tools/capture.py` (serial or Wi-Fi; one file per take, labelled when you start it).

## What you have and what it does
- Sensor board: Pololu item #3418, "VL53L7CX Time-of-Flight 8x8-Zone Wide FOV Distance Sensor Carrier with Voltage Regulator, 350cm Max". Title and item number match the Pololu page. Check the item number printed on your board or packaging.
- ESP32 board: reads the sensor and sends numbers to your PC over the USB cable.
- PC: `bench/tools/capture.py` saves the numbers to a file; `summarize.py` gives per-zone averages and spread of distance, signal, sigma and ambient light, how often each zone had a valid reading and how many targets it saw, plus one summary line for each of the 8 rows of zones.

## Facts verified on the Pololu product page
- VIN: "main 3.3 V to 5.5 V" supply. The spec list separately says operating voltage 2.5 V to 5.5 V (the two differ; we stay at 3.3 V).
- On-board regulator makes VDD = 3.3 V (about 100 mA available for outside parts).
- SDA and SCL are level-shifted: their HIGH level equals VIN (not VDD).
- LPn, I2C_RST: not level-shifted, NOT 5 V tolerant. INT: open-drain, at VDD level.
- Defaults: LPn pulled up to VDD (I2C enabled), I2C_RST pulled down to GND, I2C address 7-bit 0x29 (0101001b), changeable by software until power-off/reset, max I2C 1 MHz.
- Pin list on the page: VIN, VDD, GND, SDA, SCL, LPn, INT, I2C_RST. No PWREN pin is mentioned (not on this board as far as the page says).
- NOT stated on the page (UNSURE): whether SDA/SCL pull-up resistors are on the board and their values; regulator dropout; whether pins ship soldered.

## Safety checklist (read before wiring)
1. Unplug USB (and the power bank) while you connect or change any wire.
2. Use ONLY the ESP32 pin labelled `3V3` for sensor VIN. Do NOT use the ESP32 `5V` / `VIN` pin: the sensor's SDA/SCL would then idle at 5 V, and the ESP32 pins are not 5 V tolerant.
3. Do not connect anything to the sensor's VDD pin (it is an output) and leave INT and I2C_RST unconnected.
4. LPn goes only to an ESP32 GPIO (3.3 V). Never to 5 V.
5. Check each wire against the table, GND first. Look for stray strands touching neighbouring pins.
6. Power on: nothing should get hot. If a chip is warm within seconds, unplug at once.
7. Pin labels on 30-pin ESP32 boards differ. The table uses the common labels D21, D22, D25, D26. If yours differ, check your board's pinout before wiring.

## Wiring: ONE sensor
| Sensor pin | Wire to ESP32 pin | Note |
|---|---|---|
| VIN | 3V3 | NOT 5V |
| GND | GND | |
| SDA | D21 (GPIO21) | |
| SCL | D22 (GPIO22) | |
| LPn | D25 (GPIO25) | on/off line used to set the address; the sketch needs it connected |
| VDD, INT, I2C_RST | nothing | |

## Wiring: TWO sensors (A and B), one I2C bus each (the rig behind `bench/data/`)
| Sensor pin | Sensor A (sensor 0) to | Sensor B (sensor 1) to |
|---|---|---|
| VIN | 3V3 | 3V3 (same pin, split the wire) |
| GND | GND | GND |
| SDA | GPIO21 (`Wire`) | GPIO32 (`Wire1`) |
| SCL | GPIO22 (`Wire`) | GPIO33 (`Wire1`) |
| LPn | GPIO25 | GPIO26 |
| VDD, INT, I2C_RST | nothing | nothing |

Each sensor has its own I2C bus and keeps the default address 0x52 (8-bit style; 7-bit 0x29), so nothing is moved at boot and a board restart cannot leave a sensor at a stale address. This is the default in the sketch (`NUM_SENSORS 2`, `TWO_BUSES 1`, 10 frames per second per sensor). For one sensor set `#define NUM_SENSORS 1` and use the one-sensor table. `TWO_BUSES 0` is the older shared-bus wiring (both sensors on GPIO21/22, sensor A moved to another address at boot). The serial speed is 460800 baud (921600 overran the USB-serial chip).

## Soldering (do this before wiring)
Verified on the Pololu page: the board ships with header strips included but LOOSE (one 1x8 straight, one 1x7 right-angle, 0.1 inch spacing). The page does not say they come soldered, and says you "solder the header strip of your choice" or solder wires directly. Pins you need: VIN, GND, SDA, SCL, LPn (add LPn only because the sketch uses it; the page says at least VIN, GND, SCL, SDA are required). VDD, INT, I2C_RST stay unsoldered/unused.
Options: (a) solder a header strip, then use jumper wires to the ESP32 (easy to undo, recommended); (b) solder short wires straight to the five pads. Both need a soldering iron and good ventilation. Do not tape or "hold" wires against the pads: it will fail intermittently and give false data. If you have never soldered, ask someone to do the five joints (it takes minutes). UNSURE: which side of the board the header goes on for your mounting; the sensor lens must face the floor and nothing may block it.

## Expansion shield (HW-777 style) and power
Recommended for the FIRST bench test: do not use the shield. Plug the ESP32 dev board directly on a breadboard or use jumper wires on the dev board pins: 3V3, GND, D21 = SDA, D22 = SCL, D25 (and D26 for a second sensor) = LPn; a second sensor also uses D32 = SDA and D33 = SCL.
If you do use the shield:
1. Set the yellow jumper to 3.3V (not 5V) before anything else. At 5V its signal pins/rails would put 5 V on the sensor's VIN and idle SDA/SCL at 5 V.
2. Wire with USB unplugged.
3. Use only ONE power input at a time: USB-C, micro-USB, or the DC jack. Never two together.
UNSURE: shield layouts differ by maker; check that the shield's 3V3 pin is really the ESP32's 3V3 and which pin label is which.

## Installing on Windows (beginner steps; first time about 30-45 minutes, UNSURE)
1. Arduino IDE 2 (free): go to arduino.cc/en/software, download "Arduino IDE 2.x" for Windows, run the installer, accept the defaults.
2. Open Arduino IDE. File > Preferences. In "Additional boards manager URLs" paste exactly: `https://espressif.github.io/arduino-esp32/package_esp32_index.json` (checked against Espressif's current install page). OK.
3. Tools > Board > Boards Manager. Search `esp32`, install the one named "esp32" by Espressif Systems (several hundred MB; wait for "installed"). The Espressif page does not mention Arduino IDE 2 specifically, so UNSURE the menu labels match; the idea is the same.
4. Tools > Manage Libraries. Search `VL53L7CX`. Install "STM32duino VL53L7CX" by STMicroelectronics, version 1.0.3. If asked to install dependencies, say Yes. Ignore a warning that it may be incompatible with ESP32 (UNSURE it compiles).
5. Plug the ESP32 into the PC with a USB data cable (some cables are charge-only). Tools > Board > esp32 > "ESP32 Dev Module". Tools > Port > pick the new COM port.
6. No COM port appears? Open Windows Device Manager > Ports. If the ESP32 shows with a yellow warning or as "unknown", it likely needs the USB-serial driver for its chip. Look at the small chip near the USB socket: "CH340" needs the CH340 driver (search "CH340 driver WCH", download from the chip maker wch.cn; UNSURE of the exact current link); "CP2102" needs the Silicon Labs CP210x driver. Windows 10/11 often installs these itself. Replug the cable and check again.
7. Python: download from python.org (any 3.x recent), run the installer, TICK "Add python.exe to PATH" on the first screen. Then open "Command Prompt" and run `pip install pyserial pandas numpy`.
8. Open `bench/firmware/bench_logger/bench_logger.ino` in Arduino IDE. For one sensor change `#define NUM_SENSORS 2` to `1`. Click the Upload arrow (right-pointing). Some boards need the BOOT button held while "Connecting..." appears. Wait for "Done uploading".
9. Close Arduino's Serial Monitor (if open), then in Command Prompt: `python bench/tools/capture.py COM5` (use your COM number). Type a label, press Enter, wait for `#READY`.
10. Summaries: `python bench/tools/summarize.py bench/data/<file>.csv --valid`. It prints tables and also saves `<file>_summary.csv` (per zone) and `<file>_rows_summary.csv` (per row) next to your recording. "Valid" means the sensor's status code is 5 or 9; the `valid_frac` column always counts all frames, with or without `--valid`.
If you see `# ERROR` lines, check the wiring and the baud rate.

## Wi-Fi and OTA: trusted LAN only
Wi-Fi is optional: copy `firmware/bench_logger/wifi_secrets.example.h` to `wifi_secrets.h` (git-ignored) and fill in your network. The board then serves
the same text stream on TCP port 3333 (`python bench/tools/capture.py tcp:<host>`). That stream has no authentication, and over-the-air upload (OTA) is
protected only by a password, so use both on a trusted LAN only. OTA is off unless `wifi_secrets.h` defines your own long random `OTA_PASS`: with the
placeholder from the example file, or no `OTA_PASS`, the board prints `ota=off(no password)` and never starts OTA. The Wi-Fi status lines do not print the board's MAC address or the access point's BSSID unless you set `#define PRINT_NET_IDS 1` in the sketch; with it on, logs and header files can contain network identifiers, so do not share them. `WIFI_COMPAT_PMF_OFF 1` (default 0) joins with protected management frames off, for networks where the board keeps dropping. `tools/build_fw.py` builds with
`arduino-cli` (set `ARDUINO_CLI` and `ARDUINO_LIBRARIES` if they are not on the default paths) and `tools/ota_upload.py` uploads.

## Logging more than one target per zone (optional, recommended for aggregation tests)
By default the library returns 1 target per zone. To log 2 or 3 (maximum is 4), change ONE number in the library, then re-upload the sketch. The sketch and capture tools adapt automatically; no change in them.
1. In Arduino IDE: File > Preferences, note the "Sketchbook location" (usually `Documents\Arduino`). Open `...\libraries\` and find the folder for STM32duino VL53L7CX (name UNSURE, probably `STM32duino_VL53L7CX` or `VL53L7CX`), then `src`.
2. Open `vl53l7cx_platform_config_default.h` in Notepad. Find `#define   VL53L7CX_NB_TARGET_PER_ZONE   1U` and change `1U` to `2U` (or `3U`). Save. (The library also supports a file named `vl53l7cx_platform_config_custom.h` in the same folder holding just `#define VL53L7CX_NB_TARGET_PER_ZONE 2U`, which survives a library update; both read from library source, not tested by us.)
3. Re-upload. The board header prints `targets_per_zone=2`. Each frame then has 2 slots per zone; slot 1 is real only when `nt` is 2 or more. Data volume roughly doubles (about 4 KB per frame at 2 targets), so two sensors at 15 Hz do not fit at 460800 baud (the two-sensor default is 10 Hz).
4. To go back, set it to `1U` again. The recordings in `bench/data/` used 2 targets per zone.
CSV columns (one row per zone, target slot and frame): label, position, note, pc_time_s, sensor, frame, ts_ms, temp_c, zone, tgt, nt, ambient, spads, dist_mm, status, signal, sigma.

## Compact output and 1 MHz I2C (firmware 0.5 and later)
- New defaults in `bench_logger.ino`: `I2C_HZ 1000000UL` (sensor maximum; if init fails or frames drop, go back to `400000UL`, the speed proven on the bench) and `OUT_COMPACT 1`.
- Compact mode sends ONE line per frame: `C,sensor,frame,ts_ms,temp_c,T,nzones,payload,xor8`. The payload is fixed-width base-64 text (nt, then per target slot: distance, status, signal, sigma); the last field is an XOR checksum so `capture.py` can detect and count damaged frames. The exact layout is in the sketch header comment and in the `#CFG_FMT` line printed at boot. Roughly 0.8 / 1.5 / 2.9 KB per frame for 1 / 2 / 4 targets per zone, against about 1.7 / 2.7 / 4.5 KB in the old text format.
- `FULL_FIELDS 1` adds ambient and spads per zone (about +0.45 KB per frame). Without it those two CSV columns are empty.
- To get the old F/Z text lines back, set `OUT_COMPACT 0` and re-upload. `capture.py` reads both formats and writes the same long CSV, so `summarize.py` needs no change. It prints the number of bad compact frames (checksum or length failures) at the end.

## Files
`firmware/bench_logger/bench_logger.ino`, `tools/capture.py`, `tools/summarize.py`, `tools/test_offline.py` (no-hardware self-test, passes), `PROCEDURE.md`, `data/` (the recordings behind the rc1 results, see `data/README.md`).
