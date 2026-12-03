"""
horizon_probe.py -- if a signal has positive 1-day IC but the portfolio holds ~10
days, the P&L is driven by IC at 5-20 days, NOT by the IC being reported.

Measures, for each alpha-lab run, using close-to-close forward returns (what the
portfolio actually earns):
  * IC and long-short spread at horizons 1/2/5/10/20 trading days
  * mean forward return of the TOP-50 bucket vs the UNIVERSE (equal weight)
  * the implied P&L sign at the realised average holding period

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\horizon_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_V2  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

LAB = WS / "experiments" / "alpha_lab"
RUNS = ["v2_base_alpha158_lgbm", "v2_base_next1", "lab_next_h2"]
OUT = WS / "experiments" / "audit"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def main():
    panel = Panel(DATA_V2)
    say("=" * 118)
    say("HORIZON PROBE -- is the P&L driven by IC at the HOLDING horizon, not the label horizon?")
    say("=" * 118)

    for run in RUNS:
        d = LAB / run
        if not (d / "pred.parquet").exists():
            say(f"  !! {run}: no pred.parquet")
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        pred = pd.read_parquet(d / "pred.parquet").sort_index()
        codes = list(pred.columns)
        close = panel.load("close", codes=codes, start=pred.index.min(), end=pred.index.max())
        close = close.reindex(index=pred.index, columns=codes)
        univ = cfg["data"].get("base_market", "all")
        elig = panel.instruments(univ).mask(close.index, codes) & close.notna()

        topk = cfg["portfolio"]["top_k"]
        n_drop = cfg["portfolio"]["n_drop"]
        avg_hold = topk / max(1, n_drop)          # ~10 days at 5 replacements/day
        say("")
        say(f"  --- {run} ---  top_k={topk} n_drop={n_drop}  => average holding ~{avg_hold:.1f} days")
        say(f"      {'h':>3s} {'IC':>10s} {'RankIC':>10s} {'top50 fwd':>11s} {'univ fwd':>10s} "
            f"{'top - univ':>11s} {'bottom50':>10s}")
        for h in (1, 2, 5, 10, 20):
            fwd = close.shift(-h) / close - 1.0
            ics, rics, tops, unis, bots = [], [], [], [], []
            for t in pred.index[:-h]:
                s = pred.loc[t].to_numpy(dtype=float)
                f = fwd.loc[t].to_numpy(dtype=float)
                e = elig.loc[t].to_numpy()
                m = np.isfinite(s) & np.isfinite(f) & e
                if m.sum() < 60:
                    continue
                x, y = s[m], f[m]
                dx, dy = x - x.mean(), y - y.mean()
                den = np.sqrt((dx * dx).sum() * (dy * dy).sum())
                if den:
                    ics.append((dx * dy).sum() / den)
                rx = pd.Series(x).rank().to_numpy()
                ry = pd.Series(y).rank().to_numpy()
                drx, dry = rx - rx.mean(), ry - ry.mean()
                d2 = np.sqrt((drx * drx).sum() * (dry * dry).sum())
                if d2:
                    rics.append((drx * dry).sum() / d2)
                order = np.argsort(-x)
                k = min(50, len(order))
                tops.append(y[order[:k]].mean())
                bots.append(y[order[-k:]].mean())
                unis.append(y.mean())
            say(f"      {h:>3d} {np.mean(ics):>10.6f} {np.mean(rics):>10.6f} "
                f"{np.mean(tops):>11.6f} {np.mean(unis):>10.6f} "
                f"{np.mean(tops)-np.mean(unis):>11.6f} {np.mean(bots):>10.6f}")
        say(f"      (forward returns are close-to-close over h days; the label used for")
        say(f"       training may be a different window -- the point is which horizon the")
        say(f"       PORTFOLIO actually earns)")

    say("")
    say("=" * 118)
    say("READING")
    say("=" * 118)
    say("    If IC is positive at h=1 but ~0 or NEGATIVE at h=10..20 (the holding horizon),")
    say("    then the strategy earns a NEGATIVE long-side return while reporting a positive")
    say("    IC: the signal predicts the FIRST day only, and the remaining 9 days of holding")
    say("    are noise or adverse.  A long-only book then bleeds no matter how good the")
    say("    1-day IC looks, and the bleed compounds -- exactly the -75%/-95% drawdowns.")
    say("")
    say("    This is a TERM-STRUCTURE mismatch, not a look-ahead and not a broken signal.")
    say("    The fix is to align the label horizon with the holding period (or shorten the")
    say("    holding period), not to add more features.")

    (OUT / "horizon_probe_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote horizon_probe_console.txt")


if __name__ == "__main__":
    main()
