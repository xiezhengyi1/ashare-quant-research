"""
bj_migration_check.py -- verify (or refute) research-scout's claim that the 241
BJ names ending 2025-09-30 are a CODE MIGRATION to 920xxx rather than a data gap.

This directly tests MY OWN earlier finding (H4 in FINDINGS.md), so a refutation
is as valuable as a confirmation.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\bj_migration_check.py
"""
from __future__ import annotations

import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
D = WS / "data" / "qlib" / "cn_data_v2"
OUT = WS / "experiments" / "audit"
C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def rd(code, field="close"):
    p = D / "features" / code.lower() / f"{field}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0])
    n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


def main():
    feats = sorted(p.name.upper() for p in (D / "features").iterdir() if p.is_dir())
    rows = []
    for line in open(D / "instruments" / "all.txt", encoding="utf-8"):
        p = line.strip().split("\t")
        if len(p) >= 3:
            rows.append((p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2])))
    A = pd.DataFrame(rows, columns=["code", "start", "end"])

    say("=" * 112)
    say("BJ CODE-MIGRATION CHECK  (refuting or confirming research-scout)")
    say("=" * 112)

    bj = A[A.code.str.startswith("BJ")]
    old = bj[bj.end == pd.Timestamp("2025-09-30")]
    say(f"    BJ codes in all.txt                 : {len(bj)}")
    say(f"    BJ ending exactly 2025-09-30        : {len(old)}")
    say(f"    '920xxx' codes present in features/ : "
        f"{sum(1 for c in feats if c.startswith('BJ920') or c.startswith('920'))}")

    # where do 920 codes live?  BJ prefix or not?
    c920 = [c for c in feats if "920" in c[:5]]
    say(f"    codes containing '920' in the first 5 chars: {len(c920)}  e.g. {c920[:8]}")

    say("")
    say("    --- mapping test: new_code = '920' + old_code[-3:] ---")
    hit = miss = nodata = 0
    examples = []
    for i, r in enumerate(old.itertuples()):
        for cand in (f"BJ920{r.code[-3:]}", f"SH920{r.code[-3:]}", f"SZ920{r.code[-3:]}", f"920{r.code[-3:]}"):
            s = rd(cand)
            if s is not None:
                nz = s.dropna()
                if len(nz) == 0:
                    nodata += 1
                    break
                hit += 1
                if len(examples) < 8:
                    examples.append((r.code, cand, str(nz.index[0].date()), str(nz.index[-1].date()),
                                     int(len(nz)), float(nz.iloc[-1])))
                break
        else:
            miss += 1
    say(f"    920-mapped code FOUND with data : {hit} / {len(old)}")
    say(f"    mapped code exists but empty    : {nodata}")
    say(f"    NO mapped code found            : {miss}")
    for e in examples:
        say(f"       {e[0]} -> {e[1]}   data {e[2]} .. {e[3]}  n={e[4]}  last={e[5]}")

    say("")
    say("    --- does the 920 cohort cover the post-2025-09-30 window? ---")
    cov = []
    for c in c920:
        s = rd(c)
        if s is None:
            continue
        nz = s.dropna()
        if len(nz) == 0:
            continue
        cov.append((c, str(nz.index[0].date()), str(nz.index[-1].date()), int(len(nz))))
    say(f"    920-ish codes with data: {len(cov)}")
    last_dates = Counter(x[2] for x in cov)
    say(f"    their last data dates (top 6): {last_dates.most_common(6)}")
    after = sum(1 for x in cov if x[2] >= "2026-06-01")
    say(f"    covering at least to 2026-06-01: {after}")

    say("")
    say("    --- totals: is the whole-market breadth continuous? ---")
    for d in ("2025-06-30", "2025-10-31", "2026-03-31", "2026-09-29"):
        t = pd.Timestamp(d)
        if t not in C:
            continue
        n = 0
        for c in feats:
            s = rd(c)
            if s is not None and t in s.index and np.isfinite(s.loc[t]):
                n += 1
        say(f"       {d}: {n} instruments with a valid close")

    say("")
    say("    VERDICT")
    if hit > len(old) * 0.5:
        say("    ✅ MIGRATION CONFIRMED -- my FINDINGS.md H4 ('BJ has no data for the last")
        say("       year') was WRONG in its interpretation.  The series continue under")
        say("       920xxx codes; only the CODE changed.  Any survivorship / universe")
        say("       statistic that keys on the old BJ code will falsely read them as")
        say("       'delisted on 2025-09-30'.")
        say("       CORRECTIVE ACTION: the universe must treat BJ<old> and 920<new> as the")
        say("       SAME instrument (map them), otherwise the pool silently drops 241 live")
        say("       names in the last year.")
    else:
        say("    ❌ MIGRATION NOT CONFIRMED -- the 241 BJ names still look like a genuine")
        say("       data gap.  research-scout's claim does not hold.")

    say("")
    say("    NOTE: 'BJ920...' codes do not exist for every old code; the mapping may be")
    say("    partial or use a different rule.  See the miss list below.")
    (OUT / "bj_migration_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("wrote bj_migration_console.txt")


if __name__ == "__main__":
    main()
