"""Frozen 09/29 holdout simulation with explicitly provisional data coverage."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel
from .stock_book import StockConfig
from .strict_share_portfolio import run_share_portfolio


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
OUT = Path(__file__).resolve().parent
PROVIDER = WORKSPACE / "data/qlib/cn_data_v2"
PREDICTIONS = ROOT / "outputs/holdout_2026-09-29.pkl"
CANDIDATES = OUT / "signal_candidates_top12_to_2026-09-29.csv"
ACTIONS = ROOT / "data_audit/eastmoney_ex_dividends_20261130.csv"
PREFIX = "holdout_2026-09-29_provisional"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    predictions = pd.read_pickle(PREDICTIONS)
    first = predictions.index.get_level_values("datetime").min()
    last = predictions.index.get_level_values("datetime").max()
    assert first == pd.Timestamp("2026-01-05") and last == pd.Timestamp("2026-09-29")
    panel = Panel(PROVIDER)
    assert panel.calendar.max() == last
    codes = sorted(pd.read_csv(CANDIDATES).instrument.unique())
    scores = predictions.loc[predictions.index.get_level_values("instrument").isin(codes)]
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
    rate = pd.Series({code: .20 if code.startswith(("SH688", "SZ30")) else .10 for code in codes})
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
    result = run_share_portfolio(scores, opening, closing, volume, factor, eligible, upper, lower,
                                 events, "momentum", "TEST", phase=0,
                                 config=StockConfig(max_weight=.095, gross_limit=.95))
    positions = result["positions"]
    actions["record_shares"] = [int(positions.loc[pd.Timestamp(row.record_date), row.code]) for row in actions.itertuples()]
    held_actions = actions.loc[actions.record_shares > 0]
    result["daily"].to_csv(OUT / f"{PREFIX}_daily.csv")
    positions.to_csv(OUT / f"{PREFIX}_positions.csv", index_label="date")
    result["trades"].to_csv(OUT / f"{PREFIX}_trades.csv", index=False)
    result["unresolved_actions"].to_csv(OUT / f"{PREFIX}_unresolved_actions.csv", index=False)
    held_actions.to_csv(OUT / f"{PREFIX}_held_actions.csv", index=False)
    result["dividends"].to_csv(OUT / f"{PREFIX}_dividend_journal.csv", index=False)
    result["tax_journal"].to_csv(OUT / f"{PREFIX}_tax_journal.csv", index=False)
    outputs = [f"{PREFIX}_{name}.csv" for name in ("daily", "positions", "trades", "unresolved_actions", "held_actions", "dividend_journal", "tax_journal")]
    data_sha = hashlib.sha256()
    for code in codes:
        for field in ("open", "close", "volume", "factor", "amount"):
            path = PROVIDER / "features" / code.lower() / f"{field}.day.bin"
            data_sha.update(f"{code}/{field}:{sha(path)}\n".encode())
    summary = dict(status="provisional_simulation_not_complete_corporate_action_ledger", model="momentum", phase=0,
        first=str(first.date()), last=str(last.date()), signal_candidate_codes=len(codes),
        trade_count=len(result["trades"]), held_action_rows=len(held_actions),
        final_cash=float(result["daily"].cash.iloc[-1]), final_receivable=float(result["daily"].receivable.iloc[-1]),
        final_tax_liability=float(result["daily"].tax_liability.iloc[-1]), metrics=result["metrics"],
        limitations=["retrospectively reconstructed membership; actual announcement timing not verified",
                     "ST and special-day limits unavailable: fixed board limits inferred from adjusted prior close",
                     "opening fill is assumed if observed volume is positive and the proxy limit permits it",
                     "third-party cash dividends used; individual announcements not yet checked",
                     "unknown dividend payment dates deliberately deferred to 2099-12-31; receivables cannot fund buys",
                     "bonus, split, rights and merger shares are not modeled; held factor changes are logged"],
        inputs=dict(predictions=sha(PREDICTIONS), candidates=sha(CANDIDATES), action_source=sha(ACTIONS),
                    market_files_combined=data_sha.hexdigest(), calendar=sha(PROVIDER / "calendars/day.txt"),
                    membership=sha(PROVIDER / "instruments/csi800_pit.txt"), script=sha(Path(__file__)),
                    engine=sha(Path(__file__).with_name("strict_share_portfolio.py"))),
        outputs={name: sha(OUT / name) for name in outputs})
    (OUT / f"{PREFIX}_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
