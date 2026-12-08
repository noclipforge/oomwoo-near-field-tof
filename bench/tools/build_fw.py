"""build_fw.py -- build bench_logger for 1, 2 or 4 targets per zone, always from a CLEAN build.

Usage:  python bench/tools/build_fw.py 2        -> bench/firmware/bench_logger/build/t2/bench_logger.ino.bin
Environment: ARDUINO_CLI (default: arduino-cli on PATH), ARDUINO_LIBRARIES (default: ~/Documents/Arduino/libraries).

Why: the target count lives in the STM32duino_VL53L7CX library's vl53l7cx_platform_config_custom.h.  Changing it and
re-building incrementally once reused library objects compiled for the OLD count while the sketch used the new one:
the class layouts disagree and the board crashes in init_sensor (Guru Meditation, LoadProhibited in WrMulti).  So this
script writes the header, compiles with --clean into a per-count build path, checks the count inside the .bin, and
leaves the header at the count it built.
"""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SKETCH = os.path.normpath(os.path.join(HERE, "..", "firmware", "bench_logger"))
CLI = os.environ.get("ARDUINO_CLI", "arduino-cli")        # default: arduino-cli on PATH
LIB = "STM32duino_VL53L7CX"
HDR_REL = os.path.join(LIB, "src", "vl53l7cx_platform_config_custom.h")


def find_header():
    """ARDUINO_LIBRARIES = the Arduino libraries folder; default: ~/Documents/Arduino/libraries."""
    roots = [os.environ["ARDUINO_LIBRARIES"]] if os.environ.get("ARDUINO_LIBRARIES") else [
        os.path.expanduser(os.path.join("~", "Documents", "Arduino", "libraries"))]
    for r in roots:
        p = os.path.join(r, HDR_REL)
        if os.path.isdir(os.path.dirname(p)):
            return p
    sys.exit("library %s not found under %s; set ARDUINO_LIBRARIES to your Arduino libraries folder" % (LIB, ", ".join(roots)))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    if n not in (1, 2, 4):
        sys.exit("targets per zone must be 1, 2 or 4")
    hdr = find_header()
    with open(hdr, "w") as f:
        f.write(f"/* written by bench/tools/build_fw.py */\n#define VL53L7CX_NB_TARGET_PER_ZONE {n}U\n")
    out = os.path.join(SKETCH, "build", f"t{n}")
    tmp = os.path.join(SKETCH, "build", f"_work_t{n}")
    r = subprocess.run([CLI, "compile", "--clean", "--fqbn", "esp32:esp32:esp32", "--build-path", tmp,
                        "--output-dir", out, SKETCH], capture_output=True, text=True)
    print("\n".join((r.stdout + r.stderr).strip().splitlines()[-2:]))
    if r.returncode:
        sys.exit("compile FAILED")
    b = open(os.path.join(out, "bench_logger.ino.bin"), "rb").read()
    v = re.search(rb"bench_logger [ -~]{3,100}?build [A-Z][a-z]{2} [ 0-9]{2} [0-9]{4} [0-9:]{8}", b)
    print("built :", v.group(0).decode() if v else "?", f"| targets per zone {n}")
    print("bin   :", os.path.join(out, "bench_logger.ino.bin"))


if __name__ == "__main__":
    main()
