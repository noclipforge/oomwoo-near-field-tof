"""summarize.py -- per-zone statistics for each capture file.

Usage: python summarize.py data/A_4mm_xxx.csv [more files] [--valid]
  --valid : use only rows with a valid status (VALID_STATUS below) and tgt < nt (real target)
Groups by (position, sensor, tgt, zone); tgt = target slot (0 = first).
Per zone it reports: frames, distance mean/std/min/max, signal, sigma and ambient mean/std,
valid_frac (share of frames whose target is valid: status in VALID_STATUS and tgt < nt; always
counted over ALL frames, even with --valid), and the share of frames with 0, 1, 2... targets (nt).
It prints 8x8 grids (row 0 = zones 0-7), a one-line-per-row summary (mean over the 8 zones of
each row), and writes <file>_summary.csv (per zone) and <file>_rows_summary.csv (per row).
Older captures that lack signal/sigma/ambient/status/nt still work: those columns come out empty.
Needs: pandas, numpy.
"""
import sys
import numpy as np
import pandas as pd

# ST status codes counted as "valid range": 5 and 9 (per the driver comment quoted in
# bench_logger.ino). All other codes are logged as-is but not counted valid.
VALID_STATUS = (5, 9)

# csv column -> short name used in the summary
STAT_FIELDS = [("dist_mm", "dist"), ("signal", "signal"), ("sigma", "sigma"), ("ambient", "ambient")]
NUM_COLS = ["sensor", "zone", "tgt", "nt", "dist_mm", "status", "signal", "sigma", "ambient"]


def _prepare(df):
    """Make sure every numeric column exists (NaN if the capture lacks it) and flag valid rows."""
    d = df.copy()
    for c in NUM_COLS:
        if c not in d.columns:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ok = d["status"].isin(VALID_STATUS)
    if d["nt"].notna().any():
        ok &= d["tgt"] < d["nt"]
    d["is_valid"] = ok.astype(float)
    d.loc[d["status"].isna(), "is_valid"] = np.nan      # no status column: valid fraction unknown
    return d


def summarize(df, valid_only=False):
    d = _prepare(df)
    if valid_only and d["is_valid"].notna().any():
        d = d[d["is_valid"] == 1.0]
    keys = ["position", "sensor", "tgt", "zone"]
    g = d.groupby(keys)
    out = g["dist_mm"].agg(frames="count", mean="mean", std="std", min="min", max="max")
    for col, short in STAT_FIELDS[1:]:
        out[short + "_mean"] = g[col].mean()
        out[short + "_std"] = g[col].std()
    out = out.reset_index()
    # valid fraction is always over all frames, so --valid does not hide how often a zone failed
    allg = _prepare(df).groupby(keys)["is_valid"].mean().rename("valid_frac").reset_index()
    return out.merge(allg, on=keys, how="left")


def nt_distribution(df):
    """Per (position, sensor, zone): share of frames with nt = 0, 1, 2, ... targets. Empty if no nt column."""
    d = _prepare(df)
    d = d[d["tgt"] == 0].dropna(subset=["nt"])
    if d.empty:
        return pd.DataFrame()
    cnt = d.groupby(["position", "sensor", "zone", "nt"]).size().unstack("nt", fill_value=0)
    frac = cnt.div(cnt.sum(axis=1), axis=0)
    frac.columns = [f"nt{int(c)}_frac" for c in frac.columns]
    return frac.reset_index()


def row_summary(out):
    """Mean over the 8 zones of each row (row = zone // 8), per (position, sensor, tgt)."""
    cols = ["mean", "std", "signal_mean", "sigma_mean", "ambient_mean", "valid_frac"]
    o = out.copy()
    o["row"] = (o["zone"] // 8).astype(int)
    r = o.groupby(["position", "sensor", "tgt", "row"])[cols].mean().reset_index()
    return r.rename(columns={"mean": "dist_mean", "std": "dist_std"})


def grid(out, pos, sensor, tgt, col):
    sub = out[(out["position"] == pos) & (out["sensor"] == sensor) & (out["tgt"] == tgt)].set_index("zone")[col]
    return np.array([sub.get(z, np.nan) for z in range(64)], dtype=float).reshape(8, 8)


def _show(title, arr, prec=1):
    print(f"  {title}")
    print(np.array2string(arr, precision=prec, suppress_small=True, max_line_width=200))


def main(argv):
    valid = "--valid" in argv
    files = [a for a in argv if not a.startswith("--")]
    if not files:
        print(__doc__); return 1
    pd.set_option("display.width", 200)
    for fn in files:
        df = pd.read_csv(fn, keep_default_na=False)
        df["position"] = df["position"].astype(str)
        for c in NUM_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["zone", "dist_mm"])
        out = summarize(df, valid)
        ntd = nt_distribution(df)
        rows = row_summary(out)
        print(f"\n=== {fn}  rows={len(df)}  {'valid-only' if valid else 'all rows'}  (valid status = {VALID_STATUS})")
        for (pos, s, t), sub in out.groupby(["position", "sensor", "tgt"]):
            print(f"\n-- position='{pos}' sensor={s} target slot={t} frames~{int(sub['frames'].max())}")
            _show("distance mean (mm), 8x8 grid in zone-number order (row 0 = zones 0-7):", grid(out, pos, s, t, "mean"))
            _show("distance std (mm):", grid(out, pos, s, t, "std"))
            for col, short in STAT_FIELDS[1:]:
                if out[short + "_mean"].notna().any():
                    _show(f"{short} mean:", grid(out, pos, s, t, short + "_mean"), 2)
                    _show(f"{short} std:", grid(out, pos, s, t, short + "_std"), 2)
            if out["valid_frac"].notna().any():
                _show("valid fraction (0-1):", grid(out, pos, s, t, "valid_frac"), 2)
            if t == 0 and not ntd.empty:
                nsub = ntd[(ntd["position"] == pos) & (ntd["sensor"] == s)]
                share = nsub[[c for c in nsub.columns if c.endswith("_frac")]].mean()
                print("  targets per zone (nt), share of zone-frames: " +
                      ", ".join(f"{k.split('_')[0]}={v:.2f}" for k, v in share.items()))
            rsub = rows[(rows["position"] == pos) & (rows["sensor"] == s) & (rows["tgt"] == t)]
            print("  per-row summary (mean over the 8 zones of each row):")
            print(rsub.drop(columns=["position", "sensor", "tgt"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        merged = out
        if not ntd.empty:
            merged = out.merge(ntd, on=["position", "sensor", "zone"], how="left")
        merged.to_csv(fn[:-4] + "_summary.csv", index=False)
        rows.to_csv(fn[:-4] + "_rows_summary.csv", index=False)
        print(f"wrote {fn[:-4]}_summary.csv and {fn[:-4]}_rows_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
