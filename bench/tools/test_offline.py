"""Offline self-test (no hardware): synthesises board output, runs capture's Parser, then summarize."""
import csv, os, random, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
import capture, summarize
import pandas as pd

random.seed(1)
lines = ["#FW,test", "garbage line,,", "Z,3,1,100,5,1,1,1,1"]       # stray Z before any F: must be ignored
for fr in range(1, 21):
    lines.append(f"F,0,{fr},{fr*67},31")
    for z in range(64):
        d = 300 + z + random.randint(-2, 2)
        # Z,zone,nt,ambient,spads, then 2 target slots x (dist,status,signal,sigma); slot 1 only real if nt=2
        nt = 2 if z == 9 else 1
        lines.append(f"Z,{z},{nt},8,40,{d},5,120,3,{d+150},9,60,4")
    if fr == 10: lines.append("Z,5,1,12,5")                           # truncated line: must be counted as bad
p = capture.Parser(); rows = [r for r in map(p.feed, lines) if r]
assert sum(len(r) for r in rows) == 20 * 64 * 2, len(rows)
rows = [x for r in rows for x in r]
assert p.errors == 3, p.errors   # garbage + stray Z + truncated Z
path = os.path.join(tempfile.mkdtemp(), "t.csv")
with open(path, "w", newline="") as f:
    w = csv.writer(f); w.writerow(capture.COLS)
    for r in rows: w.writerow(["t", "7", "", "0.0"] + r)
df = pd.read_csv(path, keep_default_na=False); df["position"] = df["position"].astype(str)
out = summarize.summarize(df)
assert len(out) == 128 and (out["frames"] == 20).all()
assert abs(out[(out.zone == 10) & (out.tgt == 0)]["mean"].iloc[0] - 310) < 3
v = summarize.summarize(df, valid_only=True)          # tgt 1 is real only in zone 9
assert len(v) == 65 and (v[(v.tgt == 1)].zone == 9).all(), len(v)
assert abs(v[(v.zone == 9) & (v.tgt == 1)]["mean"].iloc[0] - 459) < 3
# --- new fields: signal, sigma, ambient, valid fraction, nt distribution, row summary ---
z10 = out[(out.zone == 10) & (out.tgt == 0)].iloc[0]
assert abs(z10["signal_mean"] - 120) < 1e-9 and z10["signal_std"] == 0
assert abs(z10["sigma_mean"] - 3) < 1e-9 and abs(z10["ambient_mean"] - 8) < 1e-9
assert abs(z10["valid_frac"] - 1.0) < 1e-9
# zone 9 slot 1 is a real target (nt=2) so valid; zone 10 slot 1 is junk (nt=1) so not valid
assert abs(out[(out.zone == 9) & (out.tgt == 1)]["valid_frac"].iloc[0] - 1.0) < 1e-9
assert abs(out[(out.zone == 10) & (out.tgt == 1)]["valid_frac"].iloc[0]) < 1e-9
ntd = summarize.nt_distribution(df)
assert abs(ntd[ntd.zone == 9]["nt2_frac"].iloc[0] - 1.0) < 1e-9 and abs(ntd[ntd.zone == 10]["nt1_frac"].iloc[0] - 1.0) < 1e-9
rs = summarize.row_summary(out)
r0 = rs[(rs.tgt == 0) & (rs.row == 0)].iloc[0]
assert len(rs[rs.tgt == 0]) == 8 and abs(r0["dist_mean"] - 303.5) < 3 and abs(r0["valid_frac"] - 1.0) < 1e-9
# half of zone 0 frames get status 4 and signal 200 -> valid_frac 0.5, signal std > 0
d2 = df.copy(); m = (d2.zone == 0) & (d2.tgt == 0) & (d2.frame % 2 == 0)
d2.loc[m, "status"] = 4; d2.loc[m, "signal"] = 200
o2 = summarize.summarize(d2); z0 = o2[(o2.zone == 0) & (o2.tgt == 0)].iloc[0]
assert abs(z0["valid_frac"] - 0.5) < 1e-9 and abs(z0["signal_mean"] - 160) < 1e-9 and z0["signal_std"] > 0
o3 = summarize.summarize(d2, valid_only=True); z0v = o3[(o3.zone == 0) & (o3.tgt == 0)].iloc[0]
assert z0v["frames"] == 10 and abs(z0v["valid_frac"] - 0.5) < 1e-9     # valid_frac counts all frames
# old capture with distance only (no new columns): must still work
old = df[["label", "position", "note", "pc_time_s", "sensor", "frame", "zone", "tgt", "dist_mm"]]
op = os.path.join(os.path.dirname(path), "old.csv"); old.to_csv(op, index=False)
oo = summarize.summarize(old); assert len(oo) == 128 and oo["valid_frac"].isna().all() and oo["signal_mean"].isna().all()
assert summarize.nt_distribution(old).empty and len(summarize.row_summary(oo)) == 16
assert summarize.main([op, "--valid"]) == 0
summarize.main([path])
print("OK, parser errors counted:", p.errors)

# --- compact line (firmware 0.5) round trip: encode exactly like the firmware's emitFrame() ---
def enc_compact(sensor, frame, ts, temp, T, zones, full=False):
    """zones[z] = dict(nt, amb, spads, slots=[(dist, status, signal, sigma)] * T)."""
    A = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"      # same alphabet as the firmware
    def b64(v, n): return "".join(A[(v >> (6 * k)) & 63] for k in range(n - 1, -1, -1))
    clamp = lambda v, m: min(v, m)
    pl = ""
    for zn in zones:
        pl += b64(clamp(zn["nt"], 63), 1)
        if full: pl += b64(clamp(zn["amb"], 0xFFFFFF) | (clamp(zn["spads"], 0xFFFF) << 24), 7)
        for d, st, sg, sd in zn["slots"]:
            pl += b64((d & 0xFFFF) | (st << 16) | (clamp(sg, 0xFFFFFF) << 24) | (clamp(sd, 0xFFFF) << 48), 11)
    body = f"C,{sensor},{frame},{ts},{temp},{T},64,{pl}"
    x = 0
    for b in body.encode(): x ^= b
    return body + "," + format(x, "02X")

def synth(T, seed):
    r = random.Random(seed)
    return [dict(nt=r.randint(0, T), amb=r.randint(0, 40), spads=r.randint(16, 64),
                 slots=[(r.randint(-5, 3900), r.choice([0, 5, 6, 9, 255]), r.randint(0, 99999999), r.randint(0, 70000))
                        for _ in range(T)]) for _ in range(64)]

for T in (1, 2, 4):
    for full in (False, True):
        zs = synth(T, T * 10 + full)
        line = enc_compact(0, 42, 123456, -3, T, zs, full)
        cp = capture.Parser(); got = cp.feed(line)
        assert got is not None and len(got) == 64 * T and cp.good_frames == 1 and cp.bad_frames == 0
        for z in range(64):
            for t in range(T):
                row = got[z * T + t]; d, st, sg, sd = zs[z]["slots"][t]
                assert row[:4] == ["0", "42", "123456", "-3"] and row[4:7] == [str(z), str(t), str(zs[z]["nt"])]
                assert row[7:9] == ([str(zs[z]["amb"]), str(zs[z]["spads"])] if full else ["", ""])
                assert row[9:] == [str(d), str(st), str(min(sg, 0xFFFFFF)), str(min(sd, 0xFFFF))], (row, zs[z]["slots"][t])
        assert len(got[0]) == len(capture.COLS) - 4          # same long-row width as the old F/Z path
        # corrupted line: flip one payload char, drop a char, truncate, bad checksum, garbage: all rejected + counted
        bad = line[:60] + ("0" if line[60] != "0" else "1") + line[61:]
        for b in (bad, line[:60] + line[61:], line[:-5], line[:-2] + "00" if line[-2:] != "00" else line[:-2] + "01", "C,0,1,2,3,4"):
            assert cp.feed(b) is None
        assert cp.bad_frames == 5 and cp.good_frames == 1 and cp.errors == 5, (cp.bad_frames, cp.errors)
# compact rows give the same CSV rows as the equivalent old F/Z lines (full fields), and survive summarize
zs = synth(2, 99); cp = capture.Parser(); crow = cp.feed(enc_compact(1, 7, 500, 30, 2, zs, True))
op_ = capture.Parser(); op_.feed("F,1,7,500,30"); orow = []
for z, zn in enumerate(zs):
    orow += op_.feed(f"Z,{z},{zn['nt']},{zn['amb']},{zn['spads']}," + ",".join(f"{d},{st},{min(sg, 0xFFFFFF)},{min(sd, 0xFFFF)}" for d, st, sg, sd in zn["slots"]))
assert crow == orow
frames = []
for fr in range(1, 6):
    cp = capture.Parser(); frames += cp.feed(enc_compact(0, fr, fr * 67, 30, 2, synth(2, fr)))   # default layout: empty ambient/spads
cpath = os.path.join(os.path.dirname(path), "c.csv")
with open(cpath, "w", newline="") as f:
    w = csv.writer(f); w.writerow(capture.COLS)
    for r in frames: w.writerow(["c", "1", "", "0.0"] + r)
cdf = pd.read_csv(cpath, keep_default_na=False); cdf["position"] = cdf["position"].astype(str)
co = summarize.summarize(cdf); assert len(co) == 128 and (co["frames"] == 5).all()
assert summarize.main([cpath, "--valid"]) == 0
print("OK compact round trip + checksum rejection")

