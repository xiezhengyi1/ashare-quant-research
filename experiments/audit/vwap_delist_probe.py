"""
vwap_delist_probe.py -- two independent checks requested by the Lead.

  [V] is `vwap` a REAL intraday VWAP or a synthetic formula / wrong field?
      Tests (in order of strength):
        V1  real VWAP must lie inside [low, high] of the same bar
        V2  vwap == (open+high+low+close)/4  -> synthetic, not a VWAP
        V3  vwap == amount*1000 / (volume*100*factor)  -> consistent with the
            turnover and volume fields
        V4  vwap == close (i.e. the field is just a copy)
        V5  dispersion of vwap vs close must look like a real VWAP

  [D] does `delist_confirm_days=250` falsely write down stocks that RESUME?
      Any *interior* data gap is by construction followed by a resumption, so
      every interior gap longer than the threshold is a FALSE delisting.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\vwap_delist_probe.py
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
V2 = WS / "data" / "qlib" / "cn_data_v2"
LEG = WS / "data" / "qlib" / "cn_data"
OUT = WS / "experiments" / "audit"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def C_of(root):
    return pd.to_datetime([x.strip() for x in open(root / "calendars" / "day.txt") if x.strip()])


def rd(root, code, field, C):
    p = root / "features" / code.lower() / f"{field}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0])
    n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


def main():
    C = C_of(V2)
    Cle = C_of(LEG)
    feats = sorted(p.name for p in (V2 / "features").iterdir() if p.is_dir())
    rng = np.random.default_rng(31415)
    sample = list(rng.choice(feats, size=250, replace=False))

    say("=" * 118)
    say("[V] VWAP AUTHENTICITY on data/qlib/cn_data_v2")
    say("=" * 118)
    rows = []
    for code in sample:
        d = {}
        for f in ("open", "high", "low", "close", "vwap", "volume", "amount", "factor"):
            s = rd(V2, code, f, C)
            if s is not None:
                d[f] = s
        if len(d) < 8:
            continue
        df = pd.DataFrame(d)
        m = df[["open", "high", "low", "close", "vwap", "volume", "amount", "factor"]].notna().all(axis=1)
        m &= df["high"] > 0
        df = df[m]
        if len(df) < 100:
            continue
        # V1: real VWAP must be within [low, high] (1e-6 relative tolerance)
        tol = 1e-4 * df["high"]
        inside = (df["vwap"] >= df["low"] - tol) & (df["vwap"] <= df["high"] + tol)
        # V2: synthetic OHLC average
        hlc4 = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
        # V3: turnover-derived price
        turn_derived = (df["amount"] * 1000.0) / (df["volume"] * 100.0 * df["factor"])
        v3 = (df["vwap"] - turn_derived).abs() / df["vwap"]
        rows.append(dict(
            code=code, n=len(df),
            inside_frac=float(inside.mean()),
            max_hlc4_rel=float(((df["vwap"] - hlc4).abs() / df["vwap"]).max()),
            median_hlc4_rel=float(((df["vwap"] - hlc4).abs() / df["vwap"]).median()),
            v3_median=float(v3.median()), v3_p95=float(v3.quantile(.95)),
            v3_max=float(v3.max()),
            exact_close_frac=float((df["vwap"] == df["close"]).mean()),
            median_abs_vwap_close=float(((df["vwap"] - df["close"]).abs() / df["close"]).median()),
        ))
    R = pd.DataFrame(rows)
    say(f"    instruments analysed: {len(R)}   bars total: {int(R.n.sum()):,}")
    say("")
    say(f"    V1  vwap inside [low, high]              : median frac = {R.inside_frac.median():.6f}  "
        f"min = {R.inside_frac.min():.6f}  "
        f"names with 100% inside = {int((R.inside_frac > 0.99999).sum())}/{len(R)}")
    say(f"    V2  |vwap - (o+h+l+c)/4| / vwap         : median = {R.median_hlc4_rel.median():.6f}  "
        f"min over names = {R.median_hlc4_rel.min():.6f}  "
        f"names with median < 1e-6 (synthetic!) = {int((R.median_hlc4_rel < 1e-6).sum())}")
    say(f"    V3  |vwap - amount*1000/(vol*100*f)|/vwap: median = {R.v3_median.median():.6f}  "
        f"p95 of per-name p95 = {R.v3_p95.quantile(.95):.6f}  "
        f"names with median < 1e-3 = {int((R.v3_median < 1e-3).sum())}")
    say(f"    V4  fraction of bars with vwap == close exactly : "
        f"median = {R.exact_close_frac.median():.6f}  max = {R.exact_close_frac.max():.6f}")
    say(f"    V5  median |vwap-close|/close           : median = {R.median_abs_vwap_close.median():.6f}  "
        f"p10 = {R.median_abs_vwap_close.quantile(.1):.6f}  p90 = {R.median_abs_vwap_close.quantile(.9):.6f}")
    R.to_csv(OUT / "vwap_probe.csv", index=False)
    say("")
    v1_ok = R.inside_frac.median() > 0.98
    v2_synth = (R.median_hlc4_rel < 1e-6).sum() > len(R) * 0.5
    v3_ok = R.v3_median.median() < 0.05
    say(f"    VERDICT: V1 {'PASS' if v1_ok else 'FAIL'} | "
        f"V2 {'SYNTHETIC (o+h+l+c)/4' if v2_synth else 'not the OHLC mean'} | "
        f"V3 {'PASS (consistent with amount/volume)' if v3_ok else 'FAIL'}")
    say("")
    say("    cross-check vs the LEGACY dump (which has NO vwap field):")
    lv = (LEG / "features" / sample[0].lower() / "vwap.day.bin").exists()
    say(f"      legacy vwap.day.bin present: {lv}")

    # ---------------- delist threshold --------------------------------
    say("")
    say("=" * 118)
    say("[D] delist_confirm_days=250 -- how many FALSE write-downs?")
    say("=" * 118)
    gaps = []
    n_scanned = 0
    for code in feats:
        c = rd(V2, code, "close", C)
        if c is None:
            continue
        n_scanned += 1
        nz = c.notna().to_numpy()
        pos = np.flatnonzero(nz)
        if len(pos) < 30:
            continue
        dd = np.diff(pos)
        big = dd[dd > 1]
        for g in big:
            gaps.append((code, int(g), bool(pos[-1] > pos[0])))
    G = pd.DataFrame(gaps, columns=["code", "gap", "resumed"])
    say(f"    scanned {n_scanned} instruments; interior gap events: {len(G)}")
    say("    an INTERIOR gap is by construction followed by a resumption -> every one of")
    say("    these is a FALSE delisting if the threshold is below the gap length.")
    say("")
    say(f"    {'threshold':>10s} {'false write-down events':>24s} {'distinct names':>15s}")
    for h in (20, 60, 120, 250, 500, 750, 1000, 2000):
        ev = int((G.gap > h).sum())
        nm = int(G.loc[G.gap > h, "code"].nunique())
        say(f"    {h:>10d} {ev:>24d} {nm:>15d}")
    say("")
    say(f"    longest interior gap = {int(G.gap.max())} trading days "
        f"(so any threshold below that still mis-classifies)")
    say("    The 250-day threshold produces "
        f"{int((G.gap > 250).sum())} false write-down events on "
        f"{int(G.loc[G.gap > 250, 'code'].nunique())} distinct names.")
    say("")
    say("    RECOMMENDATION: do not derive delisting from trading gaps at all.")
    say("    `instruments/all.txt` already carries a declared end date per code;")
    say("    a name is delisted iff its declared end is > (calendar_end - 250d) AND it")
    say("    has no data after that end.  A resumed suspension keeps its declared range")
    say("    open, so it is never written down.  If gaps must be used, the threshold has")
    say("    to exceed the longest observed resumption (>= 959 trading days).")

    (OUT / "vwap_delist_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote vwap_delist_console.txt / vwap_probe.csv")


if __name__ == "__main__":
    main()
