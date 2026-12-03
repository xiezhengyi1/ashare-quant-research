"""Raw-price ledger verification of shortlisted sector ETF strategies."""

import json

import numpy as np
import pandas as pd

from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

from .backtest import BASE, CAPITAL, STRESS
from .extended_data import MASTER
from .goal_data import ROOT
from .goal_screen import candidates
from .multifactor import distributions, stats


# Dates are ex-dates, not record dates.
SPLIT_SOURCES = {
    ("515220.SH", "2024-04-12"): (2, "https://fundf10.eastmoney.com/fhsp_515220.html"),
    ("516160.SH", "2024-09-18"): (.3091, "https://fundf10.eastmoney.com/fhsp_516160.html"),
    ("515880.SH", "2026-02-03"): (3, "https://epaper.stcn.com/att/202601/28/ZQ28B002-SS_eBook.pdf"),
    ("516780.SH", "2026-05-25"): (2, "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-05-19/516780_20260519_2TOG.pdf"),
    ("512480.SH", "2026-07-03"): (2, "https://gubapost.eastmoney.com/news%2Csh512480%2C1737089669.html"),
    ("515880.SH", "2026-07-06"): (2, "https://gubapost.eastmoney.com/news%2Csh515880%2C1738013751.html"),
}


def market_data():
    old = pd.read_csv(MASTER, dtype={"date":str})
    old.date = pd.to_datetime(old.date, format="%Y%m%d")
    new = pd.read_csv(ROOT / "sector_daily.csv", parse_dates=["date"])
    new = new.loc[~new.adjusted].assign(volume=lambda x: x.lots*100)
    matrix = pd.concat([old, new], ignore_index=True).pivot(
        index="date", columns="code", values=["open", "close", "volume"])
    return tuple(matrix[field] for field in ("open", "close", "volume"))


def market_events():
    confirmed, pending = distributions()
    provider = json.loads((ROOT / "provider_events.json").read_text(encoding="utf-8"))
    new = [CashDistribution(**e) for record in provider for e in record["dividends"]]
    return confirmed + [pending] + new, pending


def signal_series(close, volume, events):
    mark = close.ffill()
    split = mark * 0 + 1
    dividend = mark * 0
    for (code, day), (ratio, _) in SPLIT_SOURCES.items():
        split.loc[day, code] = ratio
    for e in events:
        dividend.loc[e.ex_date, e.code] = e.per_share
    total = (((mark+dividend)*split / mark.shift()).fillna(1)).cumprod()
    return total, volume / split.cumprod()


def target_weights(scores, volume, dates, name, top, step, phase):
    dates_to_trade = dates[phase::step]
    ranked = scores[name].loc[dates_to_trade].where(volume.loc[dates_to_trade] > 0)
    picks = ranked.rank(axis=1, ascending=False, method="first").le(top)
    return (picks.astype(float) * (.98/top)).reindex(dates)


def audit(fitted, opens, close, events, splits, cost):
    funds = list(close.columns)
    holdings = pd.Series(0, index=funds)
    cash = CAPITAL
    rights = {}
    marks = close.ffill()
    result = {}
    orders = fitted["trades"]
    for stamp in close.index:
        day = stamp.strftime("%Y-%m-%d")
        cash += sum(rights[e] for e in events if e.payment_date == day)
        for split in splits:
            if split.effective_date == day:
                holdings[split.code] *= split.ratio
        for order in orders[orders.date == day].itertuples():
            assert order.price == opens.loc[stamp, order.code]
            assert order.shares % 100 == 0
            value = abs(order.shares)*order.price
            rate = cost.buy_cost if order.shares > 0 else cost.sell_cost
            fee = max(cost.min_cost, rate*value) + value*cost.slippage_bps/10000
            assert abs(order.fee-fee) < 1e-8
            holdings[order.code] += order.shares
            cash -= order.shares*order.price + fee
            assert holdings[order.code] >= 0 and cash >= -1e-8
        for event in events:
            if event.record_date == day:
                rights[event] = holdings[event.code] * event.per_share
        outstanding = sum(rights[e] for e in events if e.ex_date <= day < e.payment_date)
        value = float(holdings @ marks.loc[stamp])
        expected = fitted["daily"].loc[day]
        error = max(abs(cash-expected.cash), abs(outstanding-expected.receivable), abs(cash+outstanding+value-expected.nav))
        assert error < 1e-6 and holdings.equals(fitted["positions"].loc[stamp])
        result[day] = error
    return dict(days=len(result), orders=len(orders), maximum_balance_error=max(result.values()),
                cash_distributions=sum(rights.values()))


def main():
    opens, close, volume = market_data()
    events, pending = market_events()
    total, shares_volume = signal_series(close, volume, events)
    scores = candidates(total, shares_volume)
    dates = close.loc["2025":].index
    limits = close * 0 + .10
    limits[["159915.SZ", "588000.SH"]] = .20
    limits = limits.fillna(.10)
    splits = [FundSplit(code, day, ratio) for (code, day), (ratio, _) in SPLIT_SOURCES.items() if day >= "2025"]
    replay = pd.read_csv(ROOT/"adjusted_screen.csv")
    shortlist = replay.query("slippage_bps == 5").nlargest(10, "target_score")
    training = replay.query("slippage_bps == 5").nlargest(1, "year2025")
    shortlist = pd.concat([shortlist, training]).drop_duplicates(["score", "top", "step"])
    ranges = [(row.score, row.top, row.step) for row in shortlist.itertuples()]
    result, audit_rows = [], {}
    audited = {("risk_adj10", 1, 10, 0), ("pricevolume10_120", 1, 10, 4)}
    clean_events = [e for e in events if e != pending]
    clean_scores = candidates(*signal_series(close, volume, clean_events))
    for name, top, step in ranges:
        weights = target_weights(scores, volume, dates, name, top, step, 0)
        # Signals are constructed from causal returns and share counts only.
        older_scores = candidates(total.iloc[:-10], shares_volume.iloc[:-10])
        pd.testing.assert_frame_equal(weights.iloc[:-10],
                                      target_weights(older_scores, volume, dates[:-10], name, top, step, 0))
        for phase in range(step):
            if phase and name not in ("risk_adj10", "pricevolume10_120"):
                continue
            key = (name, top, step, phase)
            scenarios = [("base", BASE, 1), ("stress", STRESS, 1), ("late_open", BASE, 2)]
            if key in audited:
                scenarios.extend([("omit_pending", BASE, 1), ("stress_late_open", STRESS, 2)])
            for scenario, cost, lag in scenarios:
                inputs = clean_scores if scenario == "omit_pending" else scores
                payouts = clean_events if scenario == "omit_pending" else events
                targets = target_weights(inputs, volume, dates, name, top, step, phase)
                local = [e for e in payouts if dates[0] <= pd.Timestamp(e.record_date) <= dates[-1]]
                fitted = run_funds(opens.loc[dates], close.loc[dates], volume.loc[dates], targets,
                                   limits.loc[dates], local, FundConfig(cost, initial_cash=CAPITAL, lag=lag,
                                       max_weight=1., gross_limit=1., half_drawdown=2, exit_drawdown=2), splits)
                metrics = stats(fitted)
                daily, trades = fitted["daily"], fitted["trades"]
                assert (daily.cash >= 0).all() and (trades.shares % 100 == 0).all()
                assert abs(daily.cash.iloc[-1] - CAPITAL - trades.cash_change.sum() - daily.dividend_cash.sum()) < 1e-6
                year_end = daily.loc["2025-12-31", "nav"]
                year2026 = metrics["nav"]/year_end - 1
                before_last_rally = daily.loc["2026-11-26", "nav"]
                result.append(dict(score=name, top=top, step=step, phase=phase, scenario=scenario,
                                   year2025=year_end/CAPITAL-1, year2026=year2026,
                                   year2026_asof_nov26=before_last_rally/year_end-1, **metrics))
                if key in audited:
                    label = f"{name}_{step}d_phase{phase}"
                    audit_rows[f"{label}:{scenario}"] = audit(
                        fitted, opens.loc[dates], close.loc[dates], local, splits, cost)
                if key in audited and scenario == "base":
                    for field in ("daily", "trades", "positions"):
                        fitted[field].to_csv(ROOT/f"{label}_{field}.csv")
                    targets.to_csv(ROOT/f"{label}_targets.csv")
    table = pd.DataFrame(result)
    table.to_csv(ROOT/"raw_replay.csv", index=False)
    (ROOT/"ledger_audit.json").write_text(json.dumps(audit_rows, indent=2), encoding="utf-8")
    print(table.query("phase==0 and scenario=='base'").to_string(index=False))
    print("Actual threshold passes:", len(table.query("net_return>=1 and year2026>=.4 and scenario=='base'")))


if __name__ == "__main__":
    main()
