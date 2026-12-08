"""ota_upload.py -- flash a compiled bench_logger .bin over Wi-Fi (ArduinoOTA), no BOOT button.

Usage:  python bench/tools/ota_upload.py path/to/bench_logger.ino.bin [ip]     (default ip oomwoo-bench.local)
Build first, e.g.  arduino-cli compile --fqbn esp32:esp32:esp32 --output-dir build bench/firmware/bench_logger
Reads OTA_PASS from the git-ignored bench/firmware/bench_logger/wifi_secrets.h.  Waits until the board's data
stream answers (the board must be fully booted: an upload during start-up times out), then retries up to 3 times.
Success is judged by the BOARD, not by espota: after each attempt the tool reads the "#FW," header line the board
replays to every new client and compares it with the version + build stamp found inside the .bin.  (espota often
misses the final "OK" and reports a time-out although the board flashed and rebooted fine.)
"""
import glob, os, re, socket, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SECRETS = os.path.join(HERE, "..", "firmware", "bench_logger", "wifi_secrets.h")


def espota():
    c = []
    for base in ("~/AppData/Local/Arduino15", "~/.arduino15", "~/Library/Arduino15"):
        c += glob.glob(os.path.expanduser(base + "/packages/esp32/hardware/esp32/*/tools/espota.*"))
    c = sorted(c)
    exe = [p for p in c if p.endswith(".exe")] or [p for p in c if p.endswith(".py")]
    if not exe:
        sys.exit("espota not found (install the esp32 core with arduino-cli)")
    return [exe[-1]] if exe[-1].endswith(".exe") else [sys.executable, exe[-1]]


def wait_stream(ip, secs=90):
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            s = socket.create_connection((ip, 3333), timeout=4); s.settimeout(2)
            data = s.recv(4096); s.close()
            if data:
                return True
        except OSError:
            time.sleep(2)
    return False


def bin_version(binf):
    m = re.search(rb"bench_logger [ -~]{3,100}?build [A-Z][a-z]{2} [ 0-9]{2} [0-9]{4} [0-9:]{8}", open(binf, "rb").read())
    return m.group(0).decode() if m else None


def board_version(ip, secs=60):
    """Wait for the stream and return the board's '#FW,' header line (None if not seen in `secs`)."""
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            s = socket.create_connection((ip, 3333), timeout=4); s.settimeout(1); buf = b""; t1 = time.time()
            while time.time() - t1 < 6:
                try:
                    d = s.recv(65536)
                except socket.timeout:
                    continue
                if not d:
                    break
                buf += d
                m = re.search(rb"#FW,([^\r\n]*)\r?\n", buf)
                if m:
                    s.close(); return m.group(1).decode("ascii", "replace").strip()
            s.close()
        except OSError:
            pass
        time.sleep(2)
    return None


def main():
    if len(sys.argv) < 2:
        print(__doc__); return 1
    binf, ip = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "oomwoo-bench.local")
    m = re.search(r'OTA_PASS\s+"(.*?)"', open(SECRETS).read()) if os.path.exists(SECRETS) else None
    if not m or m.group(1) == "change-me-to-a-long-random-password":
        print("set your own OTA_PASS in bench/firmware/bench_logger/wifi_secrets.h (the firmware keeps OTA off without one)"); return 3
    auth = ["-a", m.group(1)]
    want = bin_version(binf)
    if not want:
        print("no 'bench_logger ... build <date> <time>' string in the .bin (firmware older than 0.5.2?): cannot verify"); return 4
    print("image  :", want)
    for attempt in range(1, 4):
        print(f"waiting for the board on {ip} ...")
        have = board_version(ip, 90)
        if have is None:
            print("board not reachable over Wi-Fi"); return 2
        print("board  :", have)
        if have == want:
            print("the board already runs this build" + (" (OTA OK, attempt %d)" % (attempt - 1) if attempt > 1 else "")); return 0
        time.sleep(1)
        t0 = time.time()
        r = subprocess.run(espota() + ["-i", ip, "-t", "30", "-f", binf] + auth, capture_output=True, text=True)
        ok = "Success" in (r.stdout + r.stderr)
        print(f"attempt {attempt}: espota says {'Success' if ok else 'FAILED'} after {time.time() - t0:.0f} s; checking the board ...")
        time.sleep(8)                                   # reboot + sensor init + Wi-Fi join take ~10-20 s
    have = board_version(ip, 90)
    if have == want:
        print("OTA OK (verified on the board)"); return 0
    print("OTA FAILED: board runs", have); return 3


if __name__ == "__main__":
    sys.exit(main())
