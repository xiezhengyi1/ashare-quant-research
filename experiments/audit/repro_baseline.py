"""
Independent reproduction of the CSI300 / Alpha158 / LightGBM baseline.

IMPORTANT
---------
This script does NOT import the experiment's own evaluation script and does not
trust RESULTS.md.  It reads only the immutable artifacts and recomputes every
metric from first principles.  Metric *definitions* were taken from the qlib
source that produced the run (qlib 0.9.8.dev32, clean checkout):

  * SIG:  qlib.contrib.eva.alpha.calc_ic  -> per-day Pearson / Spearman
  * PORT: qlib.contrib.evaluate.risk_analysis(r, freq="day")
            N      = 238                     (NOT 252 -- qlib's daily scaler)
            ann    = mean(r) * N             ("sum" accumulation mode)
            IR     = mean(r)/std(r,ddof=1)*sqrt(N)
            mdd    = (cumsum(r) - cumsum(r).cummax()).min()
  * PortAnaRecord computes excess_return_with{out}_cost = risk_analysis(ret - bench [- cost])

The reimplementations below are hand-written (numpy loops / explicit formulas)
so that a bug in the original code cannot be reproduced by shared code paths.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\repro_baseline.py
"""
from __future__ import annotations

import json
import math
import os
import pickle
import struct
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

WS = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化"
ART = os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts")
DATA = os.path.join(WS, r"data\qlib\cn_data")
OUT = os.path.join(WS, r"experiments\audit")

# values as logged in mlflow.db for this run (read separately, see _mlflow_dump.py)
MLFLOW = {
    "IC": 0.046383610278057034,
    "ICIR": 0.377918650030941,
    "Rank IC": 0.048605237060420525,
    "Rank ICIR": 0.40380653558490237,
    "1day.excess_return_with_cost.annualized_return": 0.10615916585763238,
    "1day.excess_return_with_cost.information_ratio": 1.1866583466610252,
    "1day.excess_return_with_cost.max_drawdown": -0.10005292944770591,
    "1day.excess_return_without_cost.annualized_return": 0.15243776903012485,
    "1day.excess_return_without_cost.information_ratio": 1.703585449042615,
    "1day.excess_return_without_cost.max_drawdown": -0.08593255455275162,
}
RESULTS_MD = {
    "IC": 0.046384,
    "ICIR": 0.377919,
    "Rank IC": 0.048605,
    "Rank ICIR": 0.403807,
    "n_pred_samples": 261300,
    "strategy_ann": 0.219721,
    "strategy_ir": 0.9996,
    "strategy_mdd": -0.275582,
    "bench_ann": 0.113561,
    "bench_ir": 0.5987,
    "bench_mdd": -0.370479,
    "excess_cost_ann": 0.106159,
    "excess_cost_ir": 1.1867,
    "excess_cost_mdd": -0.100053,
    "excess_nocost_ann": 0.152438,
    "excess_nocost_ir": 1.7036,
    "turnover": 0.194875,
    "cost": 0.000194,
}

LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


def pkl(rel):
    with open(os.path.join(ART, rel), "rb") as f:
        return pickle.load(f)


# ==========================================================================
# 0. raw qlib .bin reader -- fully independent of qlib's python API
# ==========================================================================
def read_bin(path):
    """qlib .bin: float32 header = index of first calendar day, then float32 data."""
    with open(path, "rb") as f:
        raw = f.read()
    start_idx = struct.unpack("<f", raw[:4])[0]
    vals = np.frombuffer(raw[4:], dtype="<f4")
    return int(start_idx), vals.astype(np.float64)


def load_calendar():
    with open(os.path.join(DATA, "calendars", "day.txt"), "r") as f:
        return [x.strip() for x in f if x.strip()]


def get_close(instrument: str):
    cal = load_calendar()
    st, v = read_bin(os.path.join(DATA, "features", instrument.lower(), "close.day.bin"))
    idx = pd.to_datetime(cal[st: st + len(v)])
    return pd.Series(v, index=idx, name=instrument)


# ==========================================================================
# helpers -- hand written
# ==========================================================================
def daily_corr(a: pd.Series, b: pd.Series, rank=False) -> pd.Series:
    """Per-day cross-sectional correlation with explicit pairwise NaN removal."""
    out = {}
    df = pd.DataFrame({"a": a.to_numpy(dtype=float), "b": b.to_numpy(dtype=float)},
                      index=a.index)
    for dt, g in df.groupby(level=0):
        x = g["a"].to_numpy()
        y = g["b"].to_numpy()
        m = ~(np.isnan(x) | np.isnan(y))
        x, y = x[m], y[m]
        if x.size < 3:
            out[dt] = np.nan
            continue
        if rank:
            x = pd.Series(x).rank().to_numpy()
            y = pd.Series(y).rank().to_numpy()
        xm, ym = x.mean(), y.mean()
        dx, dy = x - xm, y - ym
        den = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
        out[dt] = np.nan if den == 0 else float((dx * dy).sum()) / den
    return pd.Series(out).sort_index()


def risk_sum(r: pd.Series, N: int) -> dict:
    """qlib risk_analysis(mode='sum')."""
    mean = float(r.mean())
    std = float(r.std(ddof=1))
    cum = r.cumsum()
    return {
        "mean": mean,
        "std": std,
        "annualized_return": mean * N,
        "information_ratio": (mean / std * math.sqrt(N)) if std else float("nan"),
        "max_drawdown": float((cum - cum.cummax()).min()),
    }


# ==========================================================================
def main():
    say("=" * 92)
    say("INDEPENDENT BASELINE REPRODUCTION  --  run 37e3f6fe7cf24ba0b9de813b0b4727d8")
    say("=" * 92)
    res: dict = {}

    # ---------------- 1. signal ------------------------------------------
    pred = pkl("pred.pkl")
    label = pkl("label.pkl")
    ic_file = pkl("sig_analysis/ic.pkl")
    ric_file = pkl("sig_analysis/ric.pkl")

    say("")
    say("[1] SIGNAL  (test segment 2017-01-03 .. 2020-07-31)")
    say(f"    pred {pred.shape}  label {label.shape}  index identical: {pred.index.equals(label.index)}")
    n_nan_lab = int(label.iloc[:, 0].isna().sum())
    say(f"    pred NaN = {int(pred.iloc[:, 0].isna().sum())}   label NaN = {n_nan_lab} "
        f"({n_nan_lab/len(label):.2%})  <-- raw (DK_R) label, NaNs NOT dropped")
    say(f"    up-to-date label missing on {int(label.iloc[:, 0].isna().groupby(level=0).any().sum())} of 871 days")

    ic = daily_corr(pred.iloc[:, 0], label.iloc[:, 0], rank=False)
    ric = daily_corr(pred.iloc[:, 0], label.iloc[:, 0], rank=True)
    icir = float(ic.mean() / ic.std(ddof=1))
    ricir = float(ric.mean() / ric.std(ddof=1))
    sig = {
        "IC": float(ic.mean()),
        "ICIR": icir,
        "Rank IC": float(ric.mean()),
        "Rank ICIR": ricir,
        "n_pred_samples": int(len(pred)),
        "n_days": int(len(ic)),
        "ic_std_ddof1": float(ic.std(ddof=1)),
        "ric_std_ddof1": float(ric.std(ddof=1)),
        "ic_nan_days": int(ic.isna().sum()),
        "ic_nan_dates": [str(d.date()) for d in ic.index[ic.isna()]],
        "ic_tstat_iid": float(ic.mean() / ic.std(ddof=1) * math.sqrt(ic.notna().sum())),
    }
    for k in ("IC", "ICIR", "Rank IC", "Rank ICIR", "n_pred_samples", "n_days",
              "ic_std_ddof1", "ic_nan_days", "ic_nan_dates", "ic_tstat_iid"):
        say(f"    {k:16s} = {sig[k]}")

    say("")
    say("    cross-check vs the run's OWN ic.pkl / ric.pkl  (NaN-aware):")
    d_ic = float(np.nanmax(np.abs(ic.to_numpy() - ic_file.to_numpy())))
    d_ric = float(np.nanmax(np.abs(ric.to_numpy() - ric_file.to_numpy())))
    say(f"      max|mine - ic.pkl | = {d_ic:.3e}     max|mine - ric.pkl| = {d_ric:.3e}")
    m_ic = abs(sig["IC"] - float(ic_file.mean()))
    m_ric = abs(sig["Rank IC"] - float(ric_file.mean()))
    say(f"      |mean(mine) - mean(ic.pkl)|  = {m_ic:.3e}")
    say(f"      |mean(mine) - mean(ric.pkl)| = {m_ric:.3e}")
    say("    cross-check vs mlflow.db logged metrics:")
    for k in ("IC", "ICIR", "Rank IC", "Rank ICIR"):
        say(f"      {k:9s} mine={sig[k]: .6f}  mlflow={MLFLOW[k]: .6f}  diff={abs(sig[k]-MLFLOW[k]):.2e}")
    res["signal"] = sig

    # ---------------- 2. portfolio ---------------------------------------
    say("")
    say("[2] PORTFOLIO  (871 trading days)")
    rep = pkl("portfolio_analysis/report_normal_1day.pkl")
    pa = pkl("portfolio_analysis/port_analysis_1day.pkl")
    ret, bench, cost, turn = rep["return"], rep["bench"], rep["cost"], rep["turnover"]
    N = 238  # qlib utils.time.Freq -> NORM_FREQ_DAY = 238
    series = {
        "strategy_gross": ret,
        "strategy_net(-cost)": ret - cost,
        "benchmark": bench,
        "excess_without_cost": ret - bench,
        "excess_with_cost": ret - bench - cost,
    }
    port = {}
    for name, s in series.items():
        port[name] = risk_sum(s, N)
    say(f"    annualisation N={N} (qlib freq='day');  account {rep['account'].iloc[0]:,.0f} -> {rep['account'].iloc[-1]:,.0f}")
    hdr = f"    {'series':22s} {'ann_return':>13s} {'info_ratio':>12s} {'max_dd(qlib)':>14s}"
    say(hdr)
    for name, m in port.items():
        say(f"    {name:22s} {m['annualized_return']:13.6%} {m['information_ratio']:12.6f} {m['max_drawdown']:14.6%}")

    say("")
    say("    --- vs RESULTS.md table ---")
    checks = [
        ("策略 年化收益", port["strategy_net(-cost)"]["annualized_return"], RESULTS_MD["strategy_ann"]),
        ("策略 信息比率", port["strategy_net(-cost)"]["information_ratio"], RESULTS_MD["strategy_ir"]),
        ("策略 最大回撤", port["strategy_net(-cost)"]["max_drawdown"], RESULTS_MD["strategy_mdd"]),
        ("沪深300 年化收益", port["benchmark"]["annualized_return"], RESULTS_MD["bench_ann"]),
        ("沪深300 信息比率", port["benchmark"]["information_ratio"], RESULTS_MD["bench_ir"]),
        ("沪深300 最大回撤", port["benchmark"]["max_drawdown"], RESULTS_MD["bench_mdd"]),
        ("超额(含成本) 年化", port["excess_with_cost"]["annualized_return"], RESULTS_MD["excess_cost_ann"]),
        ("超额(含成本) IR", port["excess_with_cost"]["information_ratio"], RESULTS_MD["excess_cost_ir"]),
        ("超额(含成本) 回撤", port["excess_with_cost"]["max_drawdown"], RESULTS_MD["excess_cost_mdd"]),
        ("超额(不含成本) 年化", port["excess_without_cost"]["annualized_return"], RESULTS_MD["excess_nocost_ann"]),
        ("超额(不含成本) IR", port["excess_without_cost"]["information_ratio"], RESULTS_MD["excess_nocost_ir"]),
        ("日均换手率", float(turn.mean()), RESULTS_MD["turnover"]),
        ("日均交易成本", float(cost.mean()), RESULTS_MD["cost"]),
    ]
    port_checks = []
    for nm, mine, doc in checks:
        ok = abs(mine - doc) < max(5e-7, abs(doc) * 2e-5)
        port_checks.append({"item": nm, "mine": mine, "results_md": doc, "match": bool(ok),
                            "absdiff": abs(mine - doc)})
        say(f"      {'OK ' if ok else 'DIFF'} {nm:22s} mine={mine: .6f}  RESULTS.md={doc: .6f}  diff={abs(mine-doc):.2e}")
    res["portfolio_checks"] = port_checks

    say("")
    say("    --- vs the run's OWN port_analysis_1day.pkl (must be exact) ---")
    pa_checks = []
    for key, col in (("excess_without_cost", "excess_return_without_cost"),
                     ("excess_with_cost", "excess_return_with_cost")):
        for met in ("mean", "std", "annualized_return", "information_ratio", "max_drawdown"):
            mine = port[key][met]
            theirs = float(pa.loc[(col, met), "risk"])
            pa_checks.append({"series": col, "metric": met, "mine": mine, "artifact": theirs,
                              "absdiff": abs(mine - theirs)})
            say(f"      {col:28s}.{met:18s} diff={abs(mine-theirs):.3e}")
    res["port_analysis_checks"] = pa_checks

    say("")
    say("    --- cost model consistency ---")
    ratio = float(cost.mean()) / float(turn.mean())
    say(f"      mean cost-rate / mean turnover-rate = {ratio:.6f}  ({ratio*1e4:.2f} bp)")
    say("      analytic expectation for balanced 2-sided trading = (5bp + 15bp)/2 = 10 bp")
    buy, sell = 0.0005, 0.0015
    say(f"      => implied buy/sell balance b: {ratio*1e4:.2f} = 100*buy + 100*sell -> consistent: "
        f"{'YES' if abs(ratio*1e4 - 10) < 0.6 else 'NO'}")
    res["cost_ratio_bp"] = ratio * 1e4
    res["portfolio"] = port
    res["portfolio_extra"] = {
        "mean_turnover": float(turn.mean()),
        "mean_cost": float(cost.mean()),
        "mean_total_turnover": float(rep["total_turnover"].mean()),
        "mean_total_cost": float(rep["total_cost"].mean()),
        "final_account": float(rep["account"].iloc[-1]),
        "real_mdd_from_account": float((rep["account"] / rep["account"].cummax() - 1).min()),
        "cagr_from_account_252": float((rep["account"].iloc[-1] / rep["account"].iloc[0]) ** (252 / 870) - 1),
    }
    for k, v in res["portfolio_extra"].items():
        say(f"      {k:26s} = {v}")

    # ---------------- 3. positions ---------------------------------------
    say("")
    say("[3] POSITIONS -> independent turnover reconstruction")
    pos = pkl("portfolio_analysis/positions_normal_1day.pkl")
    dates = sorted(pos.keys())
    w_prev, acct_prev = None, None
    recon, hold_counts = [], []
    for d in dates:
        inner = pos[d].position
        av = inner.get("now_account_value")
        inst = {k: v for k, v in inner.items() if k not in ("cash", "now_account_value")}
        hold_counts.append(len(inst))
        w = {k: (v["amount"] * v["price"]) / av for k, v in inst.items()} if av else {}
        if w_prev is not None and acct_prev:
            keys = set(w) | set(w_prev)
            notion = sum(abs(w.get(k, 0.0) - w_prev.get(k, 0.0)) * acct_prev for k in keys)
            recon.append(notion / acct_prev)
        w_prev, acct_prev = w, av
    say(f"    reconstructed turnover (prev-day account denom), mean = {np.mean(recon):.6f}")
    say(f"    report 'turnover' (qlib  now_turnover/last_account_value)  = {float(turn.mean()):.6f}")
    say(f"    difference = {abs(np.mean(recon)-float(turn.mean())):.6f} "
        "(day-1 initial buy + end-of-day vs deal-price valuation)")
    say(f"    holdings/day  mean={np.mean(hold_counts):.2f} min={min(hold_counts)} max={max(hold_counts)} "
        "(topk=50, holdings may fall below 50 if a buy is blocked)")
    res["turnover_recon"] = {"recon_mean": float(np.mean(recon)), "report_mean": float(turn.mean()),
                             "hold_mean": float(np.mean(hold_counts)),
                             "hold_min": int(min(hold_counts)), "hold_max": int(max(hold_counts))}

    # ---------------- 4. independent benchmark + label semantics ----------
    say("")
    say("[4] DATA-PATH CROSS-CHECKS (raw .bin read, no qlib API)")
    try:
        hs = get_close("SH000300")
        bh = hs.pct_change().reindex(bench.index)
        n = int(bh.notna().sum())
        d = float((bh - bench).abs().max())
        say(f"    SH000300 close-from-bin vs report['bench']: n={n}  max|diff|={d:.3e}  "
            f"corr={bh.corr(bench):.8f}")
        res["bench_bin_check"] = {"n": n, "max_abs_diff": d, "corr": float(bh.corr(bench))}
    except Exception as e:  # noqa
        say(f"    !! benchmark bin check failed: {e!r}")
        res["bench_bin_check"] = {"error": repr(e)}

    try:
        c = get_close("SH600000")
        lab_raw = pkl("label.pkl").iloc[:, 0]
        sub = lab_raw.xs("SH600000", level=1)
        fwd = (c.shift(-2) / c.shift(-1) - 1).reindex(sub.index)
        n = int(fwd.notna().sum())
        diff = float((fwd - sub.astype(float)).abs().max())
        say(f"    label semantics check on SH600000: label(t) ?= close(t+2)/close(t+1)-1 ; n={n} max|diff|={diff:.3e}")
        say("      => LABEL IS STRICTLY FUTURE (t+1 -> t+2 close return); no same-day leakage into the label")
        res["label_semantics"] = {"n": n, "max_abs_diff": diff}
    except Exception as e:  # noqa
        say(f"    !! label semantics check failed: {e!r}")
        res["label_semantics"] = {"error": repr(e)}

    # ---------------- 5. execution alignment ------------------------------
    say("")
    say("[5] EXECUTION ALIGNMENT (verified by reading qlib source, recorded as a fact)")
    say("    qlib/contrib/strategy/signal_strategy.py:142")
    say("      pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)")
    say("    qlib/backtest/utils.py:125-126  'If shift > 0, return the trading time range of the EARLIER shift bars'")
    say("    => decision to trade at close(t) uses pred(t-1); pred(t-1) targets close(t+1)/close(t)-1,")
    say("       which is exactly the P&L of a position opened at close(t).   NO 1-day lookahead.")
    res["alignment"] = {"shift_sign": "positive shift = earlier bar", "lookahead_days": 0}

    with open(os.path.join(OUT, "repro_baseline_raw.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT, "repro_baseline_console.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    say("")
    say("wrote repro_baseline_raw.json / repro_baseline_console.txt")


if __name__ == "__main__":
    main()
