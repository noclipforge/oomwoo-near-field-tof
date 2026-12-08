"""capture.py -- read bench_logger CSV from the ESP32 and save one long-format CSV.

Usage:  python capture.py COM5            (Windows)   |   python capture.py /dev/ttyUSB0
        python capture.py tcp:oomwoo-bench.local      (Wi-Fi; or tcp:HOST, optional :port, default 3333)
Then type an experiment label when asked. While recording, type a line + Enter:
    p 12        mark "strip position 12" (applies to all following rows)
    n some text set a free-text note (e.g. "4mm cord, 0.30 m, tile")
    q           stop and save
Output: bench/data/<label>_<YYYYmmdd_HHMMSS>.csv  (one row per zone, target slot, frame).
Understands the old F/Z text lines and the compact one-line-per-frame C lines (firmware 0.5, default);
both give the same CSV. Compact frames failing the checksum are dropped and counted (reported at the end).
Header lines from the board (#...) are copied into <same name>.header.txt.
"""
import csv, os, re, sys, threading, time, datetime

COLS = ["label", "position", "note", "pc_time_s", "sensor", "frame", "ts_ms", "temp_c",
        "zone", "tgt", "nt", "ambient", "spads", "dist_mm", "status", "signal", "sigma"]
# One output row per (frame, zone, target slot). nt = targets detected in that zone;
# slots with tgt >= nt are not real targets (junk values): summarize.py --valid drops them.


HEXCH = set("0123456789ABCDEFabcdef")
B64 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
B64IDX = {c: i for i, c in enumerate(B64)}


def b64int(s):
    v = 0
    for c in s:
        v = v * 64 + B64IDX[c]
    return v


def xor8(text):
    x = 0
    for b in text.encode("ascii"):
        x ^= b
    return x


class Parser:
    """Turns F/Z lines (old text format) and C lines (compact, firmware 0.5) into long rows.
    feed(line) returns a LIST of rows (one per zone and target slot) or None.
    Z line = Z,zone,nt,ambient,spads + 4 values (dist,status,signal,sigma) per target slot.
    C line = C,sensor,frame,ts_ms,temp_c,T,nzones,payload,xor8hex; payload (fixed width base-64 text, alphabet
      0-9A-Za-z-_, most significant digit first) is per zone nt(1 char) [ambient|spads<<24 (7 chars), only if the
      zone chunk is that long = firmware FULL_FIELDS] then per slot ONE 11-char number = dist_mm(int16, bits 0-15)
      | status(8 bits, 16-23) | signal(24 bits, 24-47) | sigma(16 bits, 48-63). Checksum (2 hex) = XOR of the bytes from 'C' to the payload end.
    Missing fields (ambient, spads when not sent) come out as empty strings."""
    SLOT = 11
    def __init__(self):
        self.cur = None      # (sensor, frame, ts_ms, temp)
        self.errors = 0      # every unusable line (old or compact)
        self.bad_frames = 0  # compact frames rejected (checksum, length or syntax)
        self.good_frames = 0 # compact frames accepted

    def _compact(self, line):
        body, sep, ck = line.rpartition(",")
        if not sep or len(ck) != 2 or not set(ck) <= HEXCH or int(ck, 16) != xor8(body):
            return None
        p = body.split(",")
        if len(p) != 8 or p[0] != "C":
            return None
        sensor, frame, ts, temp, T, nz, payload = p[1:8]
        T, nz = int(T), int(nz)
        int(frame); int(ts); int(temp)
        if T < 1 or nz < 1 or not set(payload) <= set(B64) or len(payload) % nz:
            return None
        zl = len(payload) // nz
        extra = zl - 1 - self.SLOT * T          # 0 = default layout, 7 = ambient+spads present
        if extra not in (0, 7):
            return None
        rows = []
        for z in range(nz):
            c = payload[z * zl:(z + 1) * zl]
            nt = str(b64int(c[0])); amb = spads = ""; o = 1
            if extra:
                a = b64int(c[1:8]); amb = str(a & 0xFFFFFF); spads = str((a >> 24) & 0xFFFF); o = 8
            for t in range(T):
                q = c[o + t * self.SLOT:o + (t + 1) * self.SLOT]
                v = b64int(q)
                d = v & 0xFFFF
                if d >= 0x8000: d -= 0x10000
                rows.append([sensor, frame, ts, temp, str(z), str(t), nt, amb, spads,
                             str(d), str((v >> 16) & 0xFF), str((v >> 24) & 0xFFFFFF), str((v >> 48) & 0xFFFF)])
        return rows

    def feed(self, line):
        line = line.strip()
        if not line or line.startswith("#"):
            return None
        p = line.split(",")
        try:
            if p[0] == "C":
                try:
                    rows = self._compact(line)
                except Exception:
                    rows = None
                if rows is not None:
                    self.good_frames += 1
                    return rows
                self.bad_frames += 1
                self.errors += 1
                return None
            if p[0] == "F" and len(p) == 5:
                self.cur = tuple(p[1:5]); return None
            if p[0] == "Z" and len(p) >= 9 and (len(p) - 5) % 4 == 0 and self.cur:
                zone, nt, amb, spads = p[1:5]
                return [list(self.cur) + [zone, str(t), nt, amb, spads] + p[5 + 4 * t:9 + 4 * t]
                        for t in range((len(p) - 5) // 4)]
        except Exception:
            pass
        self.errors += 1          # garbled/partial line: skip, but count it
        return None


class TcpLines:
    """Minimal stand-in for serial.Serial: readline() over a TCP socket (Wi-Fi build of bench_logger)."""
    def __init__(self, spec, timeout=1.0):
        import socket
        host, _, port = spec.partition(":")
        self.sock = socket.create_connection((host, int(port or 3333)), timeout=10)
        self.sock.settimeout(timeout)
        self.buf = b""

    def readline(self):
        import socket
        while b"\n" not in self.buf:
            try:
                d = self.sock.recv(65536)
            except socket.timeout:
                return b""
            if not d:
                raise ConnectionError("board closed the Wi-Fi connection")
            self.buf += d
        line, _, self.buf = self.buf.partition(b"\n")
        return line + b"\n"


def open_source(port):
    if port.startswith("tcp:"):
        return TcpLines(port[4:])
    import serial                  # imported here so parsing can be tested without pyserial
    return serial.Serial(port, int(os.environ.get("BENCH_BAUD", "460800")), timeout=1)   # opening the port usually reboots the board


def main():
    if len(sys.argv) < 2:
        print(__doc__); return 1
    port = sys.argv[1]
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", input("Experiment label (e.g. A_4mm_h76_tile): ").strip()) or "run"
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(outdir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(outdir, f"{label}_{stamp}.csv")
    state = {"pos": "", "note": "", "stop": False}

    def keys():
        while not state["stop"]:
            try:
                s = input().strip()
            except EOFError:
                return
            if s == "q": state["stop"] = True
            elif s.startswith("p "): state["pos"] = s[2:].strip(); print("  position ->", state["pos"])
            elif s.startswith("n "): state["note"] = s[2:].strip(); print("  note ->", state["note"])
            else: print("  commands: p <N> | n <text> | q")
    threading.Thread(target=keys, daemon=True).start()

    ser = open_source(port)
    print("Waiting for the board (init takes several seconds; need #READY)... type q to quit.")
    parser, nrows, frames, hdr = Parser(), 0, 0, []
    t0 = time.time(); last = t0
    with open(path, "w", newline="") as f, open(path[:-4] + ".header.txt", "w") as hf:
        w = csv.writer(f); w.writerow(COLS)
        while not state["stop"]:
            raw = ser.readline()
            if not raw: continue
            line = raw.decode("ascii", "replace").strip()
            if line.startswith("#"):
                hf.write(line + "\n"); hf.flush(); print(line); continue
            rows = parser.feed(line)
            for row in rows or []:
                w.writerow([label, state["pos"], state["note"], f"{time.time()-t0:.3f}"] + row)
                nrows += 1
                if row[4] == "0" and row[5] == "0": frames += 1      # zone 0, target 0 = one frame (approx counter)
            if time.time() - last > 5:
                last = time.time(); print(f"  {nrows} rows, ~{frames} frames, position={state['pos'] or '-'}, bad lines={parser.errors}, bad compact frames={parser.bad_frames}")
    if parser.good_frames or parser.bad_frames:
        print(f"Compact frames: {parser.good_frames} good, {parser.bad_frames} bad (checksum/length failures)")
    print(f"Saved {nrows} rows to {os.path.abspath(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
