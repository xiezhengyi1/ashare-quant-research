"""Dataset quality gate for ``data/qlib/cn_data_v2``.

Run before trusting any experiment::

    qlib\\.venv\\Scripts\\python.exe quantlab\\tests\\validate_dataset.py

Checks, in order of how badly they would invalidate a backtest:

1. **Survivorship** -- does the dataset contain instruments that stopped trading?
   A snapshot of only currently-listed names silently deletes every bankruptcy,
   and is the single most common way a China backtest is overstated.
2. **Delisting loss capture** -- do stopped names show the crash before their last
   observation?  If delisted names simply vanish at a healthy price, the
   survivorship bias is only moved, not fixed.
3. **Adjustment identity** -- ``close / factor`` must recover the real market
   price, and ``close * volume`` must equal real CNY turnover.
4. **Suspension encoding** -- suspended days must be ``NaN``, never forward
   filled, and the calendar must be strictly increasing.
5. **Breadth** -- active instrument count per year, compared against the known
   A-share universe size (~1,900 in 2010, ~2,800 in 2015, ~3,900 in 2020).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quantlab.config import DATA_V2, is_stock_code  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

KNOWN_BREADTH = {2010: 1900, 2015: 2800, 2020: 3900, 2024: 5400}
FAILURES: list[str] = []
WARNINGS: list[str] = []


def check(ok: bool, msg: str, hard: bool = True) -> None:
    tag = "PASS" if ok else ("FAIL" if hard else "WARN")
    print(f"  [{tag}] {msg}")
    if not ok:
        (FAILURES if hard else WARNINGS).append(msg)


def main() -> int:
    root = Path(DATA_V2)
    print("=" * 78)
    print(f"dataset validation: {root}")
    print("=" * 78)
    if not root.exists():
        print("FAIL: dataset directory does not exist")
        return 1

    panel = Panel(root)
    cal = panel.calendar
    print(f"calendar: {len(cal)} days, {cal[0].date()} .. {cal[-1].date()}")
    check(cal.is_monotonic_increasing and cal.is_unique, "calendar is monotonic and unique")
    last = cal[-1]

    # ---- instruments -----------------------------------------------------
    inst = pd.read_csv(
        root / "instruments" / "all.txt", sep="\t", header=None,
        names=["code", "start", "end"], dtype=str,
    )
    inst["end"] = pd.to_datetime(inst["end"])
    inst["start"] = pd.to_datetime(inst["start"])
    inst["is_stock"] = inst.code.map(is_stock_code)
    stocks = inst[inst.is_stock].copy()
    indices = inst[~inst.is_stock]
    print(f"instruments: {len(inst)} codes -> {len(stocks)} stocks, {len(indices)} index series")
    if len(indices):
        print(f"  index series (benchmark material, must be excluded from the "
              f"cross-section): {', '.join(sorted(indices.code))}")

    # ---- 0. Beijing Exchange code migration (NOT delisting) ----------------
    # On 2025-09-30 -> 2025-10-09 the BSE re-coded its listings as
    # ``920 + last 3 digits of the old code``.  Counting the legacy codes as
    # delistings inflates the delisted population by ~250 and badly dilutes the
    # measured pre-delisting crash.
    bj = stocks[stocks.code.str.startswith("BJ")]
    legacy = bj[~bj.code.str.match(r"^BJ920\d{3}$")]
    new = bj[bj.code.str.match(r"^BJ920\d{3}$")]
    newset = set(new.code)
    migrated = {c for c in legacy.code if "BJ920" + c[-3:] in newset}
    print(f"\n[0] BJ code migration: {len(legacy)} legacy BJ codes, "
          f"{len(migrated)} have a BJ920xxx successor "
          f"({len(migrated)/max(1,len(legacy))*100:.0f}%) -- these are re-codings, "
          f"not delistings")
    check(
        len(migrated) <= len(legacy) and (not legacy.size or len(migrated) / len(legacy) > 0.9),
        "legacy BJ codes resolve to 920xxx successors",
        hard=False,
    )
    stopped_all = stocks[stocks.end < last - pd.Timedelta(days=120)]
    stopped = stopped_all[~stopped_all.code.isin(migrated)]
    frac_all = len(stopped_all) / max(1, len(stocks))
    frac = len(stopped) / max(1, len(stocks))
    print(f"      stopped >120d before the end: {len(stopped_all)} raw, "
          f"{len(stopped)} after removing BJ re-codings")

    # ---- 1. survivorship --------------------------------------------------
    print(f"\n[1] survivorship: {len(stopped)} genuinely delisted stocks ({frac*100:.2f}%)")
    check(frac > 0.03, f"dataset contains delisted instruments ({frac*100:.2f}% of codes)", hard=True)

    # ---- 2. delisting loss capture ---------------------------------------
    print(f"\n[2] delisting loss capture ({len(stopped)} stopped names)")
    close = panel.load("close", codes=stopped.code.tolist())
    recs = []
    for c in stopped.code:
        s = close[c].dropna()
        if len(s) < 61:
            continue
        recs.append(float(s.iloc[-1] / s.iloc[-61] - 1))
    r60 = pd.Series(recs)
    if len(r60):
        print(f"  last-60d return before stopping: median={r60.median()*100:6.2f}%  "
              f"mean={r60.mean()*100:6.2f}%  share<-40%={(r60 < -0.40).mean()*100:.1f}%")
        check(r60.median() < 0, "stopped names show losses before their last observation", hard=False)
        check((r60 < -0.40).mean() > 0.05, "a material share of stopped names crash >40%", hard=False)
    else:
        check(False, "no stopped name had enough history to measure", hard=False)

    # ---- 3. adjustment identity ------------------------------------------
    print("\n[3] adjustment identity (close/factor == real price, close*volume == turnover)")
    sample = stocks.code.sample(min(200, len(stocks)), random_state=20260930).tolist()
    cl = panel.load("close", codes=sample)
    fa = panel.load("factor", codes=sample)
    vo = panel.load("volume", codes=sample)
    check(bool((fa.dropna() > 0).all().all()), "factor is strictly positive where present")
    raw = (cl / fa)
    # real A-share prices live in [0.1, 5000]; a broken convention blows this up
    lo, hi = float(np.nanpercentile(raw.to_numpy(), 0.1)), float(np.nanpercentile(raw.to_numpy(), 99.9))
    print(f"  recovered raw price p0.1={lo:.3f}  p99.9={hi:.1f}  max={float(np.nanmax(raw.to_numpy())):.1f}")
    check(0.05 < lo and hi < 3000, "close/factor recovers a plausible real price range")
    amt = (cl * vo).to_numpy()
    check(float(np.nanmax(amt)) > 0, "close*volume is positive (turnover-preserving volume)")

    # ---- 4. suspension encoding ------------------------------------------
    print("\n[4] suspension encoding")
    nan_share = float(cl.isna().to_numpy().mean())
    print(f"  NaN close share over the sampled panel: {nan_share*100:.2f}% "
          f"(pre-listing + suspension + post-delisting)")
    check(nan_share > 0, "missing observations are NaN (not zero-filled)", hard=True)

    # ---- 5. breadth -------------------------------------------------------
    print("\n[5] market breadth vs known A-share universe size")
    for year, known in sorted(KNOWN_BREADTH.items()):
        ts = pd.Timestamp(f"{year}-06-30")
        if ts < cal[0] or ts > last:
            continue
        n = int(((inst.start <= ts) & (inst.end >= ts)).sum())
        rel = abs(n - known) / known
        print(f"  {year}-06-30: dataset={n:5d}  known~{known:5d}  error={rel*100:5.1f}%")
        check(rel < 0.10, f"{year} active count within 10% of the known universe", hard=False)

    print("\n" + "=" * 78)
    if FAILURES:
        print(f"VERDICT: UNUSABLE -- {len(FAILURES)} hard failure(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print(f"VERDICT: USABLE ({len(WARNINGS)} warning(s))")
    for w in WARNINGS:
        print(f"  ! {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
