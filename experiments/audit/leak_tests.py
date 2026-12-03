"""
leak_tests.py -- adversarial audit toolkit for time-series alpha pipelines.

Design principle
----------------
Every detector is validated by TWO implementations of the same interface:
  * a CORRECT implementation  -> the detector must report GREEN
  * a deliberately BROKEN one -> the detector must report RED
A detector that cannot turn red on a known-broken implementation is worthless,
so `selftest` fails the whole run if any negative control slips through.

Detectors
---------
  D1 causality_probe        future-information / look-ahead in a signal builder
  D2 future_only_probe      label must be a strictly-FUTURE function of prices
                            (catches same-day labels and off-by-one shifts)
  D3 universe_pit_probe     universe must not change when future data is added
                            (catches survivorship / current-constituent backfill)
  D4 cost_model_probe       trading-cost model must reproduce zero-turnover,
                            analytic and min-cost cases
  D5 calendar_align_probe   feature/label panels must be index-identical with
                            labels strictly ahead of features
  D6 ic_horizon_scan        applied to real artefacts: IC vs horizon must peak
                            at h=0 and decay -- a shifted peak betrays leakage

Usage
-----
  python leak_tests.py              # selftest (negative controls) + baseline scan
  python leak_tests.py --selftest
  python leak_tests.py --baseline
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

WS = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化"
ART = os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts")
OUT = os.path.join(WS, r"experiments\audit")

GREEN = "GREEN"
RED = "RED"


# ==========================================================================
# D1  causality probe
# ==========================================================================
def causality_probe(build_signal, n_days=400, n_inst=40, cut=280, seed=7):
    """A signal builder must ignore data strictly after the bar being built.

    Returns (verdict, detail-dict).
      future_invariance : corrupting data AFTER `cut` must not change signal[:cut]
      past_sensitivity  : corrupting data BEFORE  `cut` must change signal[cut:]
    The second condition stops a degenerate builder (e.g. constant output)
    from trivially passing the first.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_days, n_inst)).cumsum(axis=0)

    # Corrupt EVERYTHING from `cut` onwards.  A signal at bar t may legitimately
    # use data up to and including bar t, so signals strictly before `cut` must
    # be untouched.  Corrupting from `cut+1` instead would miss a one-bar
    # look-ahead (signal[t] = data[t+1]) -- exactly the leak we must catch.
    future_corrupt = base.copy()
    future_corrupt[cut:] = rng.normal(size=(n_days - cut, n_inst)) * 5.0

    past_corrupt = base.copy()
    past_corrupt[:cut] = rng.normal(size=(cut, n_inst)) * 5.0

    a = np.asarray(build_signal(base), dtype=float)
    b = np.asarray(build_signal(future_corrupt), dtype=float)
    c = np.asarray(build_signal(past_corrupt), dtype=float)

    n = min(a.shape[0], cut)
    fa = np.isnan(a[:n])
    fb = np.isnan(b[:n])
    future_invariance = bool(np.array_equal(fa, fb) and np.allclose(a[:n][~fa], b[:n][~fb], atol=1e-10))

    m = ~(np.isnan(c[cut:]) | np.isnan(a[cut:]))
    if m.sum() == 0:
        past_sensitivity = False
    else:
        past_sensitivity = bool(not np.allclose(a[cut:][m], c[cut:][m], atol=1e-10))

    verdict = GREEN if (future_invariance and past_sensitivity) else RED
    return verdict, {"future_invariance": future_invariance, "past_sensitivity": past_sensitivity}


def _roll_ok(x, w=5):
    return pd.DataFrame(x).rolling(w).mean().to_numpy()


def _roll_centered_BAD(x, w=5):
    return pd.DataFrame(x).rolling(w, center=True).mean().to_numpy()


def _expanding_ok(x):
    return pd.DataFrame(x).expanding().mean().to_numpy()


def _global_zscore_BAD(x):
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def _shift_future_BAD(x):
    return np.roll(x, -1, axis=0)


# ==========================================================================
# D2  label must be strictly future
# ==========================================================================
def future_only_probe(build_label, n=300, cut=200, seed=11):
    """A label at bar t must be a function of prices strictly AFTER t.

    Construction: perturb prices[:cut] (additively -- ratio expressions cannot
    hide an additive shock).  A label that is genuinely forward-looking only
    reads prices[t+1], prices[t+2], ... so every label at t >= cut-1 is built
    from untouched prices and MUST be bit-identical.  Any label that reads
    prices[<= t] (same-day return, or a shifted/backward label) changes there.

      past_independence : label[cut-1:] unchanged  -> label does not look back
      future_sensitivity: some label DOES change when the future changes
                          -> guards against a constant/degenerate label
    """
    rng = np.random.default_rng(seed)
    px = (1 + rng.normal(0, 0.02, size=n)).cumprod()
    px2 = px.copy()
    px2[:cut] += 3.0            # perturb the past  (additive, ratio-proof)
    px3 = px.copy()
    px3[cut + 1:] += 3.0        # perturb the future

    y = np.asarray(build_label(px), dtype=float)
    y_past = np.asarray(build_label(px2), dtype=float)
    y_fut = np.asarray(build_label(px3), dtype=float)

    a, b = y[cut - 1:], y_past[cut - 1:]
    m = ~(np.isnan(a) | np.isnan(b))
    past_independence = bool(m.sum() > 0 and np.allclose(a[m], b[m], atol=1e-10))

    m2 = ~(np.isnan(y) | np.isnan(y_fut))
    future_sensitivity = bool(m2.sum() > 0 and not np.allclose(y[m2], y_fut[m2], atol=1e-10))

    verdict = GREEN if (past_independence and future_sensitivity) else RED
    return verdict, {"past_independence": past_independence,
                     "future_sensitivity": future_sensitivity,
                     "n_checked": int(m.sum())}


def _label_ok(px):                       # close(t+2)/close(t+1) - 1
    s = pd.Series(px)
    return (s.shift(-2) / s.shift(-1) - 1).to_numpy()


def _label_same_day_BAD(px):             # close(t+1)/close(t) - 1  -> uses today's close
    s = pd.Series(px)
    return (s.shift(-1) / s - 1).to_numpy()


def _label_shift1_BAD(px):               # close(t)/close(t-1) - 1  -> the PAST
    s = pd.Series(px)
    return (s / s.shift(1) - 1).to_numpy()


# ==========================================================================
# D3  universe point-in-time
# ==========================================================================
def universe_pit_probe(get_universe, instruments, probe_dates=None):
    """universe(t) computed from the FULL metadata must equal universe(t)
    computed from metadata truncated to what was knowable at t.

    instruments: list of dicts {"code":..,"start":..,"end":..}
    get_universe(rows, date) -> set of codes
    """
    if probe_dates is None:
        all_d = sorted({r["start"] for r in instruments} | {r["end"] for r in instruments})
        probe_dates = all_d[len(all_d) // 3: 2 * len(all_d) // 3][:25]

    bad = []
    for d in probe_dates:
        with_future = set(get_universe(instruments, d))
        # truncate: a row whose start is after d could not have been observed at d
        known = [r for r in instruments if r["start"] <= d]
        without_future = set(get_universe(known, d))
        if with_future != without_future:
            bad.append({"date": str(d), "leaked": sorted(with_future - without_future)[:5]})
    verdict = GREEN if not bad else RED
    return verdict, {"n_probe_dates": len(probe_dates), "violations": bad[:5],
                     "n_violations": len(bad)}


def _universe_pit_ok(rows, d):
    return {r["code"] for r in rows if r["start"] <= d <= r["end"]}


def _universe_survivorship_BAD(rows, d):
    return {r["code"] for r in rows}          # every code that ever existed


def _universe_current_only_BAD(rows, d):
    last = max(r["end"] for r in rows)
    return {r["code"] for r in rows if r["end"] == last}


# ==========================================================================
# D4  cost model
# ==========================================================================
def cost_model_probe(cost_fn, open_cost=0.0005, close_cost=0.0015, min_cost=5.0, tol=1e-9):
    """cost_fn(trades, account) -> total cost; trades = [(side, price, amount), ...]

    side: 'buy' | 'sell'; notional = price * amount.
    """
    cases = []

    # (a) zero turnover -> zero cost
    try:
        c = float(cost_fn([], 1e8))
        cases.append(("zero_turnover", c, 0.0, abs(c - 0.0) <= tol))
    except Exception as e:  # noqa
        cases.append(("zero_turnover", f"raised {e!r}", 0.0, False))

    # (b) analytic: buy 1e6 -> 500 ;  sell 1e6 -> 1500 ;  both -> 2000
    for name, trades, expect in (
        ("buy_1e6", [("buy", 10.0, 1e5)], 1e6 * open_cost),
        ("sell_1e6", [("sell", 10.0, 1e5)], 1e6 * close_cost),
        ("round_trip_1e6", [("buy", 10.0, 1e5), ("sell", 10.0, 1e5)], 1e6 * (open_cost + close_cost)),
    ):
        try:
            c = float(cost_fn(trades, 1e8))
            cases.append((name, c, expect, abs(c - expect) <= 1e-6))
        except Exception as e:  # noqa
            cases.append((name, f"raised {e!r}", expect, False))

    # (c) min_cost: buy 1000 -> 0.5 raw -> floor of 5 per order
    try:
        c = float(cost_fn([("buy", 10.0, 100.0)], 1e8))
        cases.append(("min_cost_floor", c, min_cost, abs(c - min_cost) <= 1e-6))
    except Exception as e:  # noqa
        cases.append(("min_cost_floor", f"raised {e!r}", min_cost, False))

    fails = [{"case": n, "got": g, "expected": e} for n, g, e, ok in cases if not ok]
    verdict = GREEN if not fails else RED
    return verdict, {"cases": [{"case": n, "got": g, "expected": e, "ok": ok} for n, g, e, ok in cases],
                     "failures": fails}


def _cost_ok(trades, account, open_cost=0.0005, close_cost=0.0015, min_cost=5.0):
    total = 0.0
    for side, price, amount in trades:
        notional = price * amount
        raw = notional * (open_cost if side == "buy" else close_cost)
        total += max(raw, min_cost)
    return total


def _cost_flat_5bp_BAD(trades, account):
    return sum(p * a * 0.0005 for _, p, a in trades)


def _cost_no_min_BAD(trades, account, open_cost=0.0005, close_cost=0.0015):
    return sum(p * a * (open_cost if s == "buy" else close_cost) for s, p, a in trades)


# ==========================================================================
# D5  calendar / index alignment of feature & label panels
# ==========================================================================
def calendar_align_probe(feat, lab, price_of, tol=1e-6):
    """feat/lab: DataFrames [date x instrument] (feature and label).
    price_of(instrument) -> pd.Series of close prices indexed by date.

    Checks:
      a) identical index (dates+order, columns)
      b) label[t] == close(t+2)/close(t+1)-1  (strictly ahead)
      c) feature[t] must NOT equal the same-day forward return (no off-by-one
         where feature and label describe the same bar)
    """
    problems = []
    if not feat.index.equals(lab.index):
        problems.append("index mismatch feat vs lab")
    if list(feat.columns) != list(lab.columns):
        problems.append("column mismatch feat vs lab")

    max_lab_err = 0.0
    max_feat_err = 0.0
    n = 0
    for c in feat.columns[:20]:
        px = price_of(c)
        fwd = (px.shift(-2) / px.shift(-1) - 1).reindex(lab.index)
        same = (px.shift(-1) / px - 1).reindex(lab.index)
        a = lab[c].to_numpy(dtype=float)
        b = fwd.to_numpy(dtype=float)
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum():
            max_lab_err = max(max_lab_err, float(np.abs(a[m] - b[m]).max()))
            n += int(m.sum())
        x = feat[c].to_numpy(dtype=float)
        y = same.to_numpy(dtype=float)
        m2 = ~(np.isnan(x) | np.isnan(y))
        if m2.sum() > 5:
            max_feat_err = max(max_feat_err, float(np.abs(x[m2] - y[m2]).max()))

    if n == 0:
        problems.append("no overlapping label observations to verify")
    elif max_lab_err > tol:
        problems.append(f"label is NOT close(t+2)/close(t+1)-1 : max err {max_lab_err:.3e}")
    if max_feat_err <= tol and max_feat_err != 0.0:
        problems.append("feature equals the same-day forward return (off-by-one)")
    elif max_feat_err == 0.0 and n > 0:
        problems.append("feature equals the same-day forward return (off-by-one)")

    verdict = GREEN if not problems else RED
    return verdict, {"max_label_err": max_lab_err, "max_feature_err": max_feat_err,
                     "n_checked": n, "problems": problems}


# ==========================================================================
# D6  IC horizon scan on real artefacts
# ==========================================================================
def ic_horizon_scan(pred_1d, label_1d, horizons=(-3, -2, -1, 0, 1, 2, 3)):
    """[SELFTESTED DETECTOR] 1-D series version.

    label_shift_h(t) = label(t + h).  A signal that truly predicts the declared
    label peaks at h = 0; a signal that peeks one bar ahead peaks at h = +1.
    (Applied to the real panel only as a *diagnostic* -- see calibrate section:
    genuine alpha decay also moves the peak, so the panel version is not gated.)
    """
    p = np.asarray(pred_1d, dtype=float)
    l = np.asarray(label_1d, dtype=float)
    out = {}
    for h in horizons:
        ls = np.roll(l, -h) if h else l.copy()
        if h > 0:
            ls[-h:] = np.nan
        elif h < 0:
            ls[:-h] = np.nan
        m = ~(np.isnan(p) | np.isnan(ls))
        out[h] = float(np.corrcoef(p[m], ls[m])[0, 1]) if m.sum() > 10 else float("nan")
    valid = {k: v for k, v in out.items() if not math.isnan(v)}
    peak = max(valid, key=valid.get)
    return (GREEN if peak == 0 else RED), {"ic_by_horizon": out, "peak_horizon": peak}


def _hl_good(seed=3):
    """pred(t) = label(t) + noise  -> peaks at h=0."""
    rng = np.random.default_rng(seed)
    lab = rng.normal(size=500)
    return lab + 0.7 * rng.normal(size=500), lab


def _hl_lookahead_BAD(seed=3):
    """pred(t) = label(t+1)  -> peeks one bar ahead, peaks at h=+1."""
    rng = np.random.default_rng(seed)
    lab = rng.normal(size=500)
    return np.roll(lab, -1) + 0.7 * rng.normal(size=500), lab


def _hl_stale_BAD(seed=3):
    """pred(t) = label(t-2)  -> signal is stale/misaligned, peaks at h=-2."""
    rng = np.random.default_rng(seed)
    lab = rng.normal(size=500)
    return np.roll(lab, 2) + 0.7 * rng.normal(size=500), lab


def panel_ic_by_horizon(pred, label, horizons=(-3, -2, -1, 0, 1, 2, 3)):
    """Diagnostic version for a [date x instrument] panel: mean daily IC of
    pred(t) against label(t+h)."""
    df = pd.DataFrame({"p": pred.to_numpy(dtype=float), "l": label.to_numpy(dtype=float)},
                      index=label.index)
    df["i"] = label.index.get_level_values(1)
    df["d"] = label.index.get_level_values(0)
    out = {}
    for h in horizons:
        tmp = df.sort_values(["i", "d"]).copy()
        tmp["l"] = tmp.groupby("i")["l"].shift(-h)        # shifted(t) = label(t+h)
        tmp = tmp.sort_index()
        vals = []
        for _, g in tmp.groupby(level=0):
            x = g["p"].to_numpy()
            y = g["l"].to_numpy(dtype=float)
            m = ~(np.isnan(x) | np.isnan(y))
            if m.sum() < 10:
                continue
            x, y = x[m], y[m]
            dx, dy = x - x.mean(), y - y.mean()
            den = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
            if den:
                vals.append(float((dx * dy).sum()) / den)
        out[h] = float(np.mean(vals)) if vals else float("nan")
    return out


# ==========================================================================
# D7  funding constraint (no implicit leverage)
# ==========================================================================
def funding_probe(run_day, tol=1e-6):
    """`run_day(cash0, sells, buys, block_sells) -> (cash1, spent)`.

    sells: [(price, amount)] -- orders that free cash
    buys : [(price, amount)] -- orders that consume cash
    block_sells: True means the sells are blocked at execution (limit-down,
                 suspension, capacity) and free NOTHING.

    Contract:
      never_negative  : cash1 >= -tol
      spend_bounded   : spent <= cash0 + (0 if block_sells else proceeds)
    Both are required.  `spend_bounded` is what catches an engine that clamps
    the cash at zero while still filling 3x more stock than it could afford --
    a cash-only check cannot see that.
    """
    scenarios = [
        ("idle", 1000.0, [], [], False),
        ("funded", 1000.0, [(10.0, 100.0)], [(10.0, 90.0)], False),
        ("blocked_overspend", 1000.0, [(10.0, 100.0)], [(10.0, 250.0)], True),
        ("blocked_ok", 1000.0, [(10.0, 100.0)], [(10.0, 50.0)], True),
    ]
    fails = []
    never_negative = spend_bounded = True
    for name, c0, sells, buys, blk in scenarios:
        try:
            out = run_day(c0, sells, buys, blk)
            c1, spent = float(out[0]), float(out[1])
        except Exception as e:  # noqa
            fails.append({"scenario": name, "error": repr(e)})
            never_negative = spend_bounded = False
            continue
        proceeds = 0.0 if blk else sum(p * a for p, a in sells)
        if c1 < -tol:
            never_negative = False
            fails.append({"scenario": name, "cash1": c1, "reason": "negative cash"})
        if spent > c0 + proceeds + tol:
            spend_bounded = False
            fails.append({"scenario": name, "spent": spent,
                          "budget": c0 + proceeds, "reason": "spent beyond budget"})
    verdict = GREEN if (never_negative and spend_bounded) else RED
    return verdict, {"never_negative": never_negative, "spend_bounded": spend_bounded,
                     "failures": fails}


def _funding_ok(cash0, sells, buys, block_sells):
    proceeds = 0.0 if block_sells else sum(p * a for p, a in sells)
    want = sum(p * a for p, a in buys)
    budget = cash0 + proceeds
    spent = want * min(1.0, budget / want) if want > 0 else 0.0
    return cash0 + proceeds - spent, spent


def _funding_leverage_BAD(cash0, sells, buys, block_sells):
    """Counts sell proceeds even when the sells are blocked -> real borrowing."""
    proceeds = sum(p * a for p, a in sells)
    want = sum(p * a for p, a in buys)
    return cash0 + proceeds - want, want


def _funding_clamped_BAD(cash0, sells, buys, block_sells):
    """Clamps cash at 0 but still fills the full order -> free stock."""
    proceeds = sum(p * a for p, a in sells)
    want = sum(p * a for p, a in buys)
    return max(0.0, cash0 + proceeds - want), want



# ==========================================================================
# runner
# ==========================================================================
def _fmt(v, d):
    return f"{v:8s} {json.dumps(d, ensure_ascii=False, default=str)[:150]}"


def selftest():
    print("=" * 100)
    print("SELFTEST: every detector must be GREEN on a correct impl and RED on a broken impl")
    print("=" * 100)
    rows = []
    ok_all = True

    # ---- D1
    for impl, name, expect in ((_roll_ok, "rolling(5) mean [correct]", GREEN),
                               (_expanding_ok, "expanding mean [correct]", GREEN),
                               (_roll_centered_BAD, "rolling(center=True) [leaky]", RED),
                               (_global_zscore_BAD, "global z-score [leaky]", RED),
                               (_shift_future_BAD, "np.roll(-1) [leaky]", RED)):
        v, d = causality_probe(impl)
        good = v == expect
        ok_all &= good
        rows.append(("D1 causality", name, expect, v, good, d))

    # ---- D2
    for impl, name, expect in ((_label_ok, "label = c(t+2)/c(t+1)-1 [correct]", GREEN),
                               (_label_same_day_BAD, "label = c(t+1)/c(t)-1 [same-day leak]", RED),
                               (_label_shift1_BAD, "label = c(t)/c(t-1)-1 [past label]", RED)):
        v, d = future_only_probe(impl)
        good = v == expect
        ok_all &= good
        rows.append(("D2 label-future", name, expect, v, good, d))

    # ---- D3
    insts = [{"code": f"S{i:03d}", "start": pd.Timestamp("2015-01-01") + pd.Timedelta(days=30 * (i % 20)),
              "end": pd.Timestamp("2020-01-01") + pd.Timedelta(days=30 * (i % 10))} for i in range(80)]
    probe_dates = [pd.Timestamp("2016-06-30"), pd.Timestamp("2017-12-31"), pd.Timestamp("2019-06-30")]
    for impl, name, expect in ((_universe_pit_ok, "PIT start<=d<=end [correct]", GREEN),
                               (_universe_survivorship_BAD, "all codes ever [survivorship]", RED),
                               (_universe_current_only_BAD, "current members only [backfill]", RED)):
        v, d = universe_pit_probe(impl, insts, probe_dates)
        good = v == expect
        ok_all &= good
        rows.append(("D3 universe-PIT", name, expect, v, good, d))

    # ---- D4
    for impl, name, expect in ((_cost_ok, "5bp/15bp + min_cost floor [correct]", GREEN),
                               (_cost_flat_5bp_BAD, "flat 5bp both sides [wrong]", RED),
                               (_cost_no_min_BAD, "no min_cost floor [wrong]", RED)):
        v, d = cost_model_probe(impl)
        good = v == expect
        ok_all &= good
        rows.append(("D4 cost-model", name, expect, v, good, d))

    # ---- D5
    rng = np.random.default_rng(5)
    dates = pd.date_range("2018-01-01", periods=120, freq="D")
    cols = ["A", "B", "C"]
    prices = {c: pd.Series((1 + rng.normal(0, 0.02, 120)).cumprod(), index=dates) for c in cols}
    lab = pd.DataFrame({c: (prices[c].shift(-2) / prices[c].shift(-1) - 1).to_numpy() for c in cols},
                       index=dates)
    feat_ok = pd.DataFrame({c: prices[c].pct_change().rolling(5).mean().to_numpy() for c in cols},
                           index=dates)
    feat_bad = pd.DataFrame({c: (prices[c].shift(-1) / prices[c] - 1).to_numpy() for c in cols},
                            index=dates)
    for f, name, expect in ((feat_ok, "features backward-looking, label ahead [correct]", GREEN),
                            (feat_bad, "feature == same-day forward return [off-by-one]", RED)):
        v, d = calendar_align_probe(f, lab, lambda c: prices[c])
        good = v == expect
        ok_all &= good
        rows.append(("D5 calendar", name, expect, v, good, d))

    # ---- D6
    for mk, name, expect in ((_hl_good, "pred = label(t)+noise [correct]", GREEN),
                             (_hl_lookahead_BAD, "pred = label(t+1) [look-ahead]", RED),
                             (_hl_stale_BAD, "pred = label(t-2) [stale/misaligned]", RED)):
        p, l = mk()
        v, d = ic_horizon_scan(p, l)
        good = v == expect
        ok_all &= good
        rows.append(("D6 ic-horizon", name, expect, v, good, d))

    # ---- D7
    for impl, name, expect in ((_funding_ok, "budget = cash + realised proceeds [correct]", GREEN),
                               (_funding_leverage_BAD, "spends phantom sell proceeds [leverage]", RED),
                               (_funding_clamped_BAD, "clamped at 0 but over-spends [leverage]", RED)):
        v, d = funding_probe(impl)
        good = v == expect
        ok_all &= good
        rows.append(("D7 funding", name, expect, v, good, d))

    print(f"\n{'detector':16s} {'implementation':46s} {'expect':6s} {'got':6s} {'ok':4s}")
    print("-" * 100)
    for det, name, exp, got, good, d in rows:
        print(f"{det:16s} {name:46s} {exp:6s} {got:6s} {'PASS' if good else 'FAIL'}")
        if not good:
            print(f"                 detail: {json.dumps(d, ensure_ascii=False, default=str)[:400]}")
    print("-" * 100)
    n_ctrl = sum(1 for r in rows if r[2] == RED)
    n_red = sum(1 for r in rows if r[2] == RED and r[3] == RED)
    n_green_ok = sum(1 for r in rows if r[2] == GREEN and r[3] == GREEN)
    n_green = sum(1 for r in rows if r[2] == GREEN)
    print(f"negative controls (broken impls) correctly reported RED : {n_red} / {n_ctrl}")
    print(f"positive controls (correct impls) correctly reported GREEN: {n_green_ok} / {n_green}")
    print(f"SELFTEST {'PASSED' if ok_all else 'FAILED'}")
    return ok_all, rows


def baseline_scan():
    print()
    print("=" * 100)
    print("APPLIED TO REAL BASELINE ARTEFACTS")
    print("=" * 100)
    pred = pickle.load(open(os.path.join(ART, "pred.pkl"), "rb"))
    label = pickle.load(open(os.path.join(ART, "label.pkl"), "rb"))

    print("\n[D5] index alignment of pred / label")
    print(f"     pred.index.equals(label.index) = {pred.index.equals(label.index)}")
    print(f"     names pred={pred.index.names} label={label.index.names}")
    print(f"     dates pred={pred.index.get_level_values(0).nunique()} "
          f"label={label.index.get_level_values(0).nunique()}")
    print(f"     index monotonic increasing (per instrument order preserved): "
          f"{label.index.get_level_values(0).is_monotonic_increasing}")

    print("\n[3] label semantics re-verified against raw .bin prices for 10 names")
    import struct

    def read_bin(p):
        raw = open(p, "rb").read()
        st = struct.unpack("<f", raw[:4])[0]
        return int(st), np.frombuffer(raw[4:], dtype="<f4").astype(float)

    cal = [x.strip() for x in open(os.path.join(WS, "data", "qlib", "cn_data", "calendars", "day.txt"))]
    labs = label.iloc[:, 0]
    worst = 0.0
    checked = 0
    for inst in sorted(set(labs.index.get_level_values(1)))[:10]:
        try:
            st, v = read_bin(os.path.join(WS, "data", "qlib", "cn_data", "features",
                                          inst.lower(), "close.day.bin"))
        except FileNotFoundError:
            continue
        px = pd.Series(v, index=pd.to_datetime(cal[st: st + len(v)]))
        fwd = (px.shift(-2) / px.shift(-1) - 1).reindex(labs.xs(inst, level=1).index)
        a = labs.xs(inst, level=1).to_numpy(dtype=float)
        b = fwd.to_numpy(dtype=float)
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum():
            worst = max(worst, float(np.abs(a[m] - b[m]).max()))
            checked += int(m.sum())
    print(f"     checked {checked} observations; max |label - (c(t+2)/c(t+1)-1)| = {worst:.3e}")

    print("\n[D6] IC horizon scan on the REAL panel (DIAGNOSTIC -- not gated)")
    print("     h = label(t+h); h>0 = further into the future than the declared label")
    print("     NOTE: genuine alpha decay moves this peak too, so a non-zero peak is")
    print("     NOT by itself evidence of leakage.  The decisive test is D1/RUN_CAUSALITY.")
    prof = panel_ic_by_horizon(pred.iloc[:, 0], label.iloc[:, 0])
    for h, ic in prof.items():
        tag = "  <-- declared training label" if h == 0 else (
            "  (realised BEFORE t -> look-ahead indicator)" if h < 0 else "  (further future)")
        print(f"     h={h:+d}  IC={ic: .6f}{tag}")

    dump = {"d6_panel_profile": prof}
    return dump


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    do_all = not (a.selftest or a.baseline)

    passed = True
    if do_all or a.selftest:
        passed, rows = selftest()
        with open(os.path.join(OUT, "leak_tests_selftest.json"), "w", encoding="utf-8") as f:
            json.dump([{"detector": r[0], "impl": r[1], "expected": r[2], "got": r[3],
                        "ok": r[4], "detail": r[5]} for r in rows], f, indent=2, ensure_ascii=False,
                      default=str)
    if do_all or a.baseline:
        dump = baseline_scan()
        with open(os.path.join(OUT, "leak_tests_baseline.json"), "w", encoding="utf-8") as f:
            json.dump(dump, f, indent=2, ensure_ascii=False, default=str)

    sys.exit(0 if passed else 1)
