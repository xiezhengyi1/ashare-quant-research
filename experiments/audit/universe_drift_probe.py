"""
universe_drift_probe.py -- is the -70% drawdown the POOL, not the portfolio?

Decisive test requested by the Lead:
  1 NAV and max drawdown of an equal-weight hold of EVERY member of
    `univ_liquid300` (daily rebalanced, no cost) -- i.e. the pool itself
  2 correlation / tracking error against the strategy NAV
  3 same for csi300.txt as a reference

If the pool's own drawdown is ~-65..-75%, the unresolved -94.7% is explained:
the strategy was simply tracking a collapsing pool.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\universe_drift_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_V2  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

D = DATA_V2
LAB = WS / "experiments" / "alpha_lab"
OUT = WS / "experiments" / "audit"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def load_inst(name):
    rows = []
    for line in open(D / "instruments" / f"{name}.txt", encoding="utf-8"):
        p = line.strip().split("\t")
        if len(p) >= 3:
            rows.append((p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2])))
    return pd.DataFrame(rows, columns=["code", "start", "end"])


def main():
    panel = Panel(D)
    C = panel.calendar
    say("=" * 116)
    say("POOL-DRIFT PROBE -- is the drawdown the universe, not the portfolio?")
    say("=" * 116)

    # ---- 1. equal-weight pool NAV ----------------------------------------
    pools = {}
    for name in ("univ_liquid300", "csi300", "csiall"):
        f = D / "instruments" / f"{name}.txt"
        if not f.exists():
            say(f"    ({name}.txt not present)")
            continue
        A = load_inst(name)
        lo = max(C.searchsorted(A.start.min(), "left"), C.searchsorted(pd.Timestamp("2013-01-01"), "left"))
        hi = C.searchsorted(pd.Timestamp("2026-09-29"), "right")
        days = C[lo:hi]
        codes = sorted(A.code.unique())
        close = panel.load("close", codes=codes, start=days[0], end=days[-1])
        close = close.reindex(index=days, columns=codes)
        ret = close.pct_change()
        mask = np.zeros(close.shape, dtype=bool)
        for code, s, e in A.itertuples(index=False):
            if code not in close.columns:
                continue
            j = close.columns.get_loc(code)
            a = days.searchsorted(s, "left")
            b = days.searchsorted(e, "right")
            if b > a:
                mask[a:b, j] = True
        mask &= close.notna().to_numpy()
        r = np.where(mask, ret.to_numpy(), np.nan)
        with np.errstate(invalid="ignore"):
            eq = np.nanmean(r, axis=1)
        eq = pd.Series(eq, index=days).fillna(0.0)
        nav = (1 + eq).cumprod()
        dd = (nav / nav.cummax() - 1).min()
        ppy = len(nav) / max(1, (days[-1] - days[0]).days) * 365.25
        ann = nav.iloc[-1] ** (ppy / len(nav)) - 1
        pools[name] = dict(nav=nav, ret=eq, mdd=float(dd), ann=float(ann),
                           n_days=len(days), mean_names=float(mask.sum(axis=1).mean()))
        say(f"    {name:16s} days={len(days):5d}  mean members/day={mask.sum(axis=1).mean():7.1f}  "
            f"ann={ann*100:8.3f}%  MDD={dd*100:9.3f}%  finalNAV={nav.iloc[-1]:.4f}x")

    # ---- 2. compare with strategy NAVs -----------------------------------
    say("")
    say("=" * 116)
    say("STRATEGY vs POOL")
    say("=" * 116)
    runs = sorted([p.name for p in LAB.iterdir() if p.is_dir() and (p / "nav.parquet").exists()])
    say(f"    alpha-lab runs found: {runs}")
    rows = []
    for run in runs:
        nav = pd.read_parquet(LAB / run / "nav.parquet")
        s = nav[nav.columns[0]]
        s.index = pd.to_datetime(s.index)
        s = s.dropna()
        sdd = float((s / s.cummax() - 1).min())
        say("")
        say(f"    --- {run} ---   strategy MDD = {sdd*100:.3f}%  "
            f"finalNAV={s.iloc[-1]/s.iloc[0]:.4f}x  n={len(s)}")
        for name, P in pools.items():
            c = s.index.intersection(P["nav"].index)
            if len(c) < 100:
                continue
            a = s.loc[c].pct_change().dropna()
            b = P["ret"].reindex(a.index)
            m = a.notna() & b.notna()
            a, b = a[m], b[m]
            rho = float(np.corrcoef(a, b)[0, 1])
            te = float((a - b).std() * np.sqrt(243.6))
            beta = float(np.cov(a, b)[0, 1] / np.var(b))
            say(f"        vs {name:16s} corr={rho:6.3f}  beta={beta:6.3f}  "
                f"tracking_err={te*100:7.3f}%  poolMDD={P['mdd']*100:8.3f}%")
            rows.append(dict(run=run, pool=name, corr=rho, beta=beta, te=te,
                             pool_mdd=P["mdd"], strat_mdd=sdd))
    R = pd.DataFrame(rows)

    # ---- 3. verdict ------------------------------------------------------
    say("")
    say("=" * 116)
    say("VERDICT")
    say("=" * 116)
    ul = pools.get("univ_liquid300")
    if ul is not None and len(R):
        sub = R[R.pool == "univ_liquid300"]
        mdd = ul["mdd"]
        say(f"    univ_liquid300 equal-weight MDD = {mdd*100:.3f}%  (ann {ul['ann']*100:.3f}%)")
        for r in sub.itertuples(index=False):
            say(f"    {r.run}: strategy MDD {r.strat_mdd*100:.3f}%  corr {r.corr:.3f}  beta {r.beta:.3f}")
        worst_strat = float(sub.strat_mdd.min())
        say("")
        if abs(mdd) > 0.5:
            say(f"    => CONFIRMED: the POOL ITSELF draws down {mdd*100:.1f}%.  The strategy's")
            say(f"       drawdown is not a portfolio/engine defect -- it is tracking a")
            say(f"       collapsing pool.  Residual gap = {abs(worst_strat)-abs(mdd):.1%} of DD.")
        else:
            say(f"    => NOT confirmed: pool MDD is only {mdd*100:.1f}% while the strategy")
            say(f"       reaches {worst_strat*100:.1f}% -> there IS a portfolio-level problem.")
    else:
        say("    insufficient data for a verdict")

    if len(R):
        R.to_csv(OUT / "universe_drift_probe.csv", index=False)
    (OUT / "universe_drift_probe_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote universe_drift_probe_console.txt / .csv")


if __name__ == "__main__":
    main()
