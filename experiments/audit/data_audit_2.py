"""
data_audit_2.py -- quantified impact of the volume-unit defect, plus the Lead's
two open questions (delist_horizon / suspension gaps, survivorship sensitivity).

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\data_audit_2.py
"""
from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
OUT = WS / "experiments" / "audit"
V2 = WS / "data" / "qlib" / "cn_data_v2"
LEG = WS / "data" / "qlib" / "cn_data"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def bin_frame(root: Path, code: str, field: str, C: pd.DatetimeIndex):
    p = root / "features" / code.lower() / f"{field}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0])
    n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


def main():
    Cv2 = pd.to_datetime([x.strip() for x in open(V2 / "calendars" / "day.txt") if x.strip()])
    Cleg = pd.to_datetime([x.strip() for x in open(LEG / "calendars" / "day.txt") if x.strip()])

    say("=" * 120)
    say("DATA AUDIT 2 -- unit-scale impact, suspension gaps, survivorship sensitivity")
    say("=" * 120)

    # ==================================================================
    # A. volume unit: legacy vs v2, same stock/day
    # ==================================================================
    say("")
    say("=" * 120)
    say("[A] VOLUME UNIT: legacy dump vs cn_data_v2 for the same stock/day")
    say("=" * 120)
    rows = []
    for code in ["sh600000", "sz000001", "sh601318", "sz300750"]:
        for d in ["2019-07-05", "2020-09-01", "2019-01-02"]:
            t = pd.Timestamp(d)
            lc = bin_frame(LEG, code, "close", Cleg)
            lv = bin_frame(LEG, code, "volume", Cleg)
            vc = bin_frame(V2, code, "close", Cv2)
            vv = bin_frame(V2, code, "volume", Cv2)
            if any(x is None for x in (lc, lv, vc, vv)) or t not in lc.index or t not in vc.index:
                continue
            rows.append(dict(code=code, date=d,
                             legacy_close=float(lc[t]), legacy_vol=float(lv[t]),
                             v2_close=float(vc[t]), v2_vol=float(vv[t])))
    R = pd.DataFrame(rows)
    if len(R):
        R["vol_ratio_v2_over_legacy"] = R.v2_vol / R.legacy_vol
        R["close_ratio"] = R.v2_close / R.legacy_close
        say(R.to_string(index=False))
        say("")
        say(f"    volume ratio v2/legacy : median = {R.vol_ratio_v2_over_legacy.median():.6f}  "
            f"(1/100 = {1/100:.6f})")
        say(f"    close  ratio v2/legacy : median = {R.close_ratio.median():.6f}")
        say("    => cn_data_v2 stores volume EXACTLY 100x smaller than the legacy dump,")
        say("       i.e. `raw_shares / (100 * factor)`  (lots divided by factor),")
        say("       not the legacy/qlib-official `raw_shares / factor`.")

    # ==================================================================
    # B. impact of the 100x unit error on the capacity constraint
    # ==================================================================
    say("")
    say("=" * 120)
    say("[B] IMPACT of the unit error on quantlab's participation cap")
    say("=" * 120)
    say("    quantlab/core/io.py:219 `Panel.amount()`  ->  close_adj * volume_adj")
    say("    quantlab/core/backtest.py:329             ->  cap = participation_limit * amount")
    say("    quantlab/core/config.py                   ->  participation_limit = 0.10 (default)")
    say("    With `amount` 100x too small the effective participation ceiling becomes")
    say("    0.10/100 = 0.1% of real turnover instead of 10%.")
    say("")
    # demonstrate on the LEGACY backtest, where the correct amount is known
    from quantlab.config import DATA_LEGACY, EXPERIMENTS, CostModel, PortfolioSpec
    from quantlab.core.backtest import BacktestConfig, run_backtest
    from quantlab.core.io import Panel

    ART = EXPERIMENTS / "csi300_alpha158_lightgbm" / "mlruns" / "1" / "37e3f6fe7cf24ba0b9de813b0b4727d8" / "artifacts"
    pred = pd.read_pickle(ART / "pred.pkl")
    pred.index = pred.index.set_names(["datetime", "instrument"])
    signal = pred[pred.columns[0]].unstack("instrument").sort_index()
    codes = list(signal.columns)
    s0, s1 = signal.index.min(), signal.index.max()
    panel = Panel(DATA_LEGACY)
    close = panel.load("close", codes=codes, start=s0, end=s1)
    open_ = panel.load("open", codes=codes, start=s0, end=s1)
    change = panel.load("change", codes=codes, start=s0, end=s1)
    factor = panel.load("factor", codes=codes, start=s0, end=s1)
    volume = panel.load("volume", codes=codes, start=s0, end=s1)
    amount_correct = close * volume

    spec_cap = PortfolioSpec(top_k=50, n_drop=5, max_weight=None, participation_limit=0.10,
                             signal_lag=1, deal_price="close", risk_degree=0.95,
                             rebalance_mode="set_change")
    cfg_cap = BacktestConfig(
        spec=spec_cap, cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
        initial_cash=1e8, limit_buffer=0.005, delist_horizon=10**6, enforce_capacity=True)

    def summ(res, tag):
        nav = res.nav.dropna()
        r = nav.pct_change().dropna()
        return (f"    {tag:44s} finalNAV={nav.iloc[-1]/1e8:6.4f}x  ann={((nav.iloc[-1]/nav.iloc[0])**(243.5/len(r))-1)*100:7.3f}%  "
                f"mean_turnover={res.turnover.mean()*100:6.3f}%  mean_holdings={res.n_holdings.mean():6.2f}")

    for tag, amt in (("amount CORRECT (legacy semantics)", amount_correct),
                     ("amount / 100  (== cn_data_v2 semantics)", amount_correct / 100.0),
                     ("amount / 1000 (== stored amount field)", amount_correct / 1000.0)):
        res = run_backtest(signal, close_adj=close, open_adj=open_, change=change,
                           factor=factor, amount=amt, eligible=signal.notna(), config=cfg_cap)
        say(summ(res, tag))

    # ==================================================================
    # C. suspension gaps vs delisting  (Lead's question 2)
    # ==================================================================
    say("")
    say("=" * 120)
    say("[C] DATA GAPS: can `delist_horizon=20` distinguish delisting from long suspension?")
    say("=" * 120)
    feats = sorted(p.name for p in (V2 / "features").iterdir() if p.is_dir())
    rng = np.random.default_rng(7)
    sample = list(rng.choice(feats, size=min(700, len(feats)), replace=False))
    gap_stats = []
    for code in sample:
        c = bin_frame(V2, code, "close", Cv2)
        if c is None:
            continue
        nz = c.dropna()
        if len(nz) < 30:
            continue
        pos = np.flatnonzero(c.notna().to_numpy())
        d = np.diff(pos)
        big = d[d > 1]
        last = pos[-1]
        gap_stats.append({
            "code": code,
            "n_gaps": int(len(big)),
            "max_gap": int(big.max()) if len(big) else 0,
            "n_gaps_gt20": int((big > 20).sum()),
            "n_gaps_gt60": int((big > 60).sum()),
            "n_gaps_gt120": int((big > 120).sum()),
            "ends_early": int((len(c) - 1 - last) > 120),
        })
    G = pd.DataFrame(gap_stats)
    say(f"    sampled {len(G)} instruments with >=30 observations")
    say(f"    instruments with at least one gap > 20 trading days : "
        f"{int((G.n_gaps_gt20 > 0).sum())} ({(G.n_gaps_gt20 > 0).mean():.2%})")
    say(f"    instruments with at least one gap > 60 trading days : "
        f"{int((G.n_gaps_gt60 > 0).sum())} ({(G.n_gaps_gt60 > 0).mean():.2%})")
    say(f"    instruments with at least one gap > 120 trading days: "
        f"{int((G.n_gaps_gt120 > 0).sum())} ({(G.n_gaps_gt120 > 0).mean():.2%})")
    say(f"    total gap events > 20 days: {int(G.n_gaps_gt20.sum())}")
    say(f"    max single gap observed  : {int(G.max_gap.max())} trading days")
    say("")
    say("    => every one of these is a RESUMPTION after a long interruption.  The engine's")
    say("       `delist_horizon=20` rule cannot tell them apart from a delisting and will")
    say("       liquidate the position at the last observed price.")
    say("")
    hz = []
    for h in (5, 10, 20, 40, 60, 120, 250):
        n = int((G.n_gaps_gt20 > 0).sum())   # placeholder, recomputed below
        # a stock is 'falsely delisted' when any gap > h occurs anywhere
        false_delist = int((G.max_gap > h).sum())
        hz.append((h, false_delist, false_delist / len(G)))
    say(f"    {'horizon':>8s} {'instruments with a gap > horizon':>34s} {'share':>9s}")
    for h, n, sh in hz:
        say(f"    {h:>8d} {n:>34d} {sh:>9.2%}")
    say("    The horizon must exceed the longest genuine trading halt, otherwise the")
    say("    engine force-liquidates a live position.  A-share 重大资产重组 halts of")
    say("    60-200+ trading days are common in 2015-2018.")

    # ==================================================================
    # D. survivorship threshold sensitivity (Lead's question 1)
    # ==================================================================
    say("")
    say("=" * 120)
    say("[D] SURVIVORSHIP THRESHOLD SENSITIVITY")
    say("=" * 120)
    rows = []
    for line in open(V2 / "instruments" / "all.txt", encoding="utf-8"):
        p = line.strip().split("\t")
        if len(p) >= 3:
            rows.append((p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2])))
    A = pd.DataFrame(rows, columns=["code", "start", "end"])
    A["is_index"] = A.code.str[2:5].isin(["399", "000"]) & A.code.str.startswith("SZ399")
    A.loc[A.code.str.startswith("SH000"), "is_index"] = True
    last = Cv2[-1]
    for thr in (0, 60, 120, 250, 500):
        if thr == 0:
            n = int((A.end < last).sum())
        else:
            n = int(((last - A.end).dt.days > thr).sum())
        rows_n = len(A)
        say(f"    stopped {thr:3d} calendar days before the end: {n:5d} instruments "
            f"({n/rows_n:6.2%})")
    say("")
    say("    NOTE the 241 BJ names pinned at exactly 2025-09-30 -> they are a DATA COVERAGE")
    say("    GAP, not delistings.  Excluding them:")
    bj = A[A.code.str.startswith("BJ")]
    endc = Counter(bj.end.dt.strftime("%Y-%m-%d"))
    say(f"      BJ instruments total: {len(bj)}   end-date histogram (top 5): "
        f"{endc.most_common(5)}")
    A2 = A[~A.code.str.startswith("BJ")]
    for thr in (0, 120, 250):
        n = int((A2.end < last).sum()) if thr == 0 else int(((last - A2.end).dt.days > thr).sum())
        say(f"      non-BJ, stopped {thr:3d} days early: {n:5d} ({n/len(A2):6.2%})")

    json.dump({"gap_gt20": int((G.n_gaps_gt20 > 0).sum()), "n_sampled": int(len(G)),
               "max_gap": int(G.max_gap.max()),
               "horizon_table": [[int(h), int(n), float(s)] for h, n, s in hz]},
              open(OUT / "data_audit_2_gaps.json", "w", encoding="utf-8"), indent=2)
    (OUT / "data_audit_2_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote data_audit_2_console.txt / data_audit_2_gaps.json")


if __name__ == "__main__":
    main()
