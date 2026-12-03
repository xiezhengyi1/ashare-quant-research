"""Pre-registered phase and friction scenarios on the provisional 09/29 input."""

import hashlib
import json

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel
from .run_legacy_share_holdout import ACTIONS, CANDIDATES, OUT, PREDICTIONS, PROVIDER, ROOT, sha
from .stock_book import StockConfig
from .strict_share_portfolio import run_share_portfolio


PREFIX = "holdout_2026-09-29_provisional_scenarios"
CASES = {"base": (5., .0005, 1), "higher_cost": (10., .001, 1), "delay_one_session": (5., .0005, 2)}


def main():
    predictions = pd.read_pickle(PREDICTIONS)
    first = predictions.index.get_level_values("datetime").min()
    last = predictions.index.get_level_values("datetime").max()
    assert (first, last) == (pd.Timestamp("2026-01-05"), pd.Timestamp("2026-09-29"))
    panel = Panel(PROVIDER)
    assert panel.calendar.max() == last
    codes = panel.codes("csi800_pit")
    scores = predictions
    assert set(predictions.index.get_level_values("instrument")).issubset(codes)
    frames = {name: panel.load(name, codes=codes, start="2023-01-03", end=last, use_cache=False)
              for name in ("open", "close", "volume", "factor", "amount")}
    membership = panel.instruments("csi800_pit").mask(frames["close"].index, codes)
    observed = frames["close"].gt(0) & frames["volume"].gt(0)
    eligible = observed & observed.cumsum().ge(120) & frames["amount"].rolling(20, min_periods=20).median().ge(50_000) & membership
    signal_rows = pd.Series(True, index=scores.index).unstack("instrument").reindex_like(eligible).fillna(False).astype(bool)
    assert not (signal_rows & ~eligible).any().any()
    factor = frames["factor"]
    opening = frames["open"].div(factor).round(2)
    closing = frames["close"].div(factor).round(2)
    volume = frames["volume"] * factor * 100.
    reference = frames["close"].where(frames["volume"].gt(0)).ffill().shift().div(factor).round(2)
    rate = pd.Series({code: .20 if code.startswith(("SH688", "SH689", "SZ30")) else .10 for code in codes})
    upper = np.floor(reference.mul(1 + rate) * 100 + .5 + 1e-10) / 100
    lower = np.floor(reference.mul(1 - rate) * 100 + .5 + 1e-10) / 100
    actions = pd.read_csv(ACTIONS)
    actions["code"] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
    actions["record_date"] = actions.EQUITY_RECORD_DATE.str[:10]
    actions["ex_date"] = actions.EX_DIVIDEND_DATE.str[:10]
    actions = actions.loc[actions.code.isin(codes) & actions.record_date.between(str(first.date()), str(last.date()))
                          & actions.ex_date.between(str(first.date()), str(last.date()))].copy()
    actions["cash_per_share"] = pd.to_numeric(actions.PRETAX_BONUS_RMB, errors="raise") / 10.
    summed = actions.groupby(["code", "record_date", "ex_date"], as_index=False).cash_per_share.sum()
    events = [CashDistribution(row.code, row.record_date, row.ex_date, "2099-12-31", row.cash_per_share)
              for row in summed.itertuples() if row.cash_per_share > 0]
    rows, all_daily, all_trades, all_held = [], [], [], []
    for phase in range(5):
        for case, (commission, slip, lag) in CASES.items():
            config = StockConfig(max_weight=.095, gross_limit=.95, commission=commission, slippage=slip, lag=lag)
            account = run_share_portfolio(scores, opening, closing, volume, factor, eligible, upper, lower,
                                          events, "momentum", "TEST", phase=phase, config=config)
            if phase == 0 and case == "base":
                old = pd.read_csv(OUT / "holdout_2026-09-29_provisional_trades.csv")
                pd.testing.assert_frame_equal(account["trades"], old, check_exact=False, rtol=1e-12, atol=1e-8)
                old_positions = pd.read_csv(OUT / "holdout_2026-09-29_provisional_positions.csv", parse_dates=["date"]).set_index("date")
                pd.testing.assert_frame_equal(account["positions"].loc[:, old_positions.columns], old_positions,
                                              check_freq=False, check_names=False)
                assert account["positions"].drop(columns=old_positions.columns).eq(0).all().all()
            positions, daily, trades = account["positions"], account["daily"].reset_index(), account["trades"].copy()
            held = actions.copy()
            held["record_shares"] = [int(positions.loc[pd.Timestamp(row.record_date), row.code]) for row in held.itertuples()]
            held = held.loc[held.record_shares > 0].copy()
            held["phase"], held["case"] = phase, case
            daily["phase"], daily["case"] = phase, case
            trades["phase"], trades["case"] = phase, case
            flags = account["unresolved_actions"]
            drift = (flags.factor_ratio - 1).abs()
            rows.append(dict(phase=phase, case=case, **account["metrics"], trades=len(trades),
                total_fee=float(trades.fee.sum()), held_action_rows=len(held),
                final_cash=float(account["daily"].cash.iloc[-1]), final_receivable=float(account["daily"].receivable.iloc[-1]),
                factor_flags_over_point_one_percent=int(drift.gt(.001).sum())))
            all_daily.append(daily)
            all_trades.append(trades)
            all_held.append(held)
        print(f"completed phase {phase}", flush=True)
    files = {"summary": pd.DataFrame(rows), "daily": pd.concat(all_daily),
             "trades": pd.concat(all_trades), "held_actions": pd.concat(all_held)}
    for label, table in files.items():
        table.to_csv(OUT / f"{PREFIX}_{label}.csv", index=False)
    manifest = dict(status="provisional; model frozen; incomplete ST limits and corporate actions", rows=len(rows),
        cases=CASES, phases=list(range(5)), phase0_base_matches_v1=True, full_pool_codes=len(codes),
        old_engine_sha256=sha(OUT / "strict_share_portfolio_v1.py"),
        engine_sha256=sha(OUT / "strict_share_portfolio.py"), script_sha256=sha(OUT / "run_legacy_share_scenarios.py"),
        predictions_sha256=sha(PREDICTIONS), actions_sha256=sha(ACTIONS),
        outputs={f"{PREFIX}_{label}.csv": sha(OUT / f"{PREFIX}_{label}.csv") for label in files})
    (OUT / f"{PREFIX}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
