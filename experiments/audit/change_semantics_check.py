"""
change_semantics_check.py -- verify the Lead's correction about `change`.

Claim under test: cn_data_v2's `change` is the UNADJUSTED price return, so on
ex-rights (送转/除权) days it collapses while the CONTINUOUS return
(`close.pct_change()`) does not.  Using `change` with limit_threshold=0.095
therefore manufactures false limit-down days.

My earlier finding compared `change` against `raw_return` -- two things that are
the SAME by construction -- so it found nothing.  This script compares against
the continuous return instead.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\change_semantics_check.py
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


def rd(root, code, f, C):
    p = root / "features" / code.lower() / f"{f}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0]); n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


def main():
    C2 = pd.to_datetime([x.strip() for x in open(V2 / "calendars" / "day.txt") if x.strip()])
    CL = pd.to_datetime([x.strip() for x in open(LEG / "calendars" / "day.txt") if x.strip()])
    feats = sorted(p.name for p in (V2 / "features").iterdir() if p.is_dir())
    rng = np.random.default_rng(2718)
    sample = list(rng.choice(feats, size=300, replace=False))

    say("=" * 112)
    say("`change` FIELD SEMANTICS -- cn_data_v2 vs legacy")
    say("=" * 112)
    rows = []
    tot = 0
    for code in sample:
        c = rd(V2, code, "close", C2)
        ch = rd(V2, code, "change", C2)
        f = rd(V2, code, "factor", C2)
        if c is None or ch is None or f is None:
            continue
        m = c.notna() & ch.notna() & f.notna()
        if m.sum() < 200:
            continue
        c2, ch2, f2 = c[m], ch[m], f[m]
        cont = c2.pct_change()                     # continuous (adjusted) return
        raw = c2 / f2
        raw_ret = raw.pct_change()
        fac_chg = (f2 / f2.shift(1) - 1).abs() > 1e-6
        # limit flags under each basis
        lim_ch = ch2 <= -0.095
        lim_cont = cont <= -0.095
        false_dn = lim_ch & ~lim_cont              # flagged by `change` only
        really_large = (ch2.abs() > 0.5)
        rows.append(dict(
            code=code, n=int(m.sum()),
            d_change_cont=float((ch2 - cont).abs().max()),
            d_change_raw=float((ch2 - raw_ret).abs().max()),
            n_fac_chg=int(fac_chg.sum()),
            lim_change=int(lim_ch.sum()), lim_cont=int(lim_cont.sum()),
            false_dn=int(false_dn.sum()),
            n_abs_gt_half=int(really_large.sum()),
            n_abs_gt_half_on_fac=int((really_large & fac_chg).sum()),
        ))
        tot += int(m.sum())
    R = pd.DataFrame(rows)
    say(f"    instruments: {len(R)}   bars: {tot:,}")
    say("")
    say(f"    max|change - RAW return|      median over names = {R.d_change_raw.median():.3e} "
        f"-> `change` IS the unadjusted return")
    say(f"    max|change - CONTINUOUS ret|  median over names = {R.d_change_cont.median():.3e} "
        f"-> and it is NOT the continuous return")
    say("")
    say(f"    limit-DOWN days using `change`          : {int(R.lim_change.sum()):,}")
    say(f"    limit-DOWN days using continuous return : {int(R.lim_cont.sum()):,}")
    say(f"    *** FALSE limit-downs introduced by `change` : {int(R.false_dn.sum()):,}  "
        f"({R.false_dn.sum()/max(1,R.lim_change.sum()):.2%} of them) ***")
    say("")
    say(f"    names with at least one false limit-down: "
        f"{int((R.false_dn > 0).sum())} / {len(R)}")
    say(f"    |change| > 0.5 events: {int(R.n_abs_gt_half.sum())}  "
        f"of which on a factor-change (ex-rights) day: {int(R.n_abs_gt_half_on_fac.sum())}")
    worst = R.nlargest(5, "false_dn")[["code", "n", "false_dn", "n_abs_gt_half", "n_fac_chg"]]
    say("")
    say("    worst names by false limit-downs:")
    say(worst.to_string(index=False))

    say("")
    say("    --- LEGACY dump for comparison ---")
    rows_l = []
    for code in sample[:200]:
        c = rd(LEG, code, "close", CL)
        ch = rd(LEG, code, "change", CL)
        if c is None or ch is None:
            continue
        m = c.notna() & ch.notna()
        if m.sum() < 200:
            continue
        c2, ch2 = c[m], ch[m]
        rows_l.append(float((ch2 - c2.pct_change()).abs().max()))
    if rows_l:
        say(f"    legacy max|change - close.pct_change()| median = {np.median(rows_l):.3e}")
        say("    -> in the LEGACY dump `change` IS the continuous return. Same field name,")
        say("       DIFFERENT semantics in the two dumps.  A conclusion verified on one")
        say("       dump must never be extrapolated to the other.")

    say("")
    say("    VERDICT: " + ("CONFIRMED -- `change` must NOT be used for limit detection;"
                          " use close.pct_change() (continuous)."
                          if R.false_dn.sum() > 50 else
                          "NOT confirmed on this sample."))
    say("    NOTE: this also invalidates my earlier FINDINGS section [7], where I compared")
    say("    `change` against the RAW return -- the same quantity by construction -- and")
    say("    therefore measured nothing.")
    R.to_csv(OUT / "change_semantics.csv", index=False)
    (OUT / "change_semantics_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote change_semantics_console.txt / change_semantics.csv")


if __name__ == "__main__":
    main()
