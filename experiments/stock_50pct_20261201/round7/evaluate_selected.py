"""Reproduce the post-selection accounts for the locked ETF rule."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from . import select_ab
from .etfconfirm import runner
from .period_metrics import summarize
from ..round3.etf.audit_account import audit


HERE = Path(__file__).resolve().parent
OUT = HERE / "evaluation"


def check_inputs():
    lock = json.loads(select_ab.LOCK.read_bytes())
    assert (lock["selected"], lock["model"], lock["phase"]) == ("etfconfirm", "primary", 0)
    assert lock["hashes"] == select_ab.evidence()
    return lock


def account(inputs, name, start, end):
    data = runner.load(inputs)
    weights = runner.signals(data[-1])["primary"]
    result, ledger = runner.account(data, weights, (start, end), 0, 219)
    dates = pd.to_datetime(ledger["daily"].index)
    assert len(dates) == 219 and str(dates[0].date()) == start and str(dates[-1].date()) == end
    for field in ("daily", "positions", "trades", "dividends"):
        ledger[field].to_csv(OUT / f"{name}_{field}.csv", index=field in ("daily", "positions"))
    prices = pd.read_csv(inputs / "prices.csv", parse_dates=["date"], date_format="%Y%m%d")
    bars = prices.pivot(index="date", columns="code", values=["open", "close", "volume"])
    events = json.loads((inputs / "distributions.json").read_bytes())
    splits = json.loads((inputs / "splits.json").read_bytes())
    reconstructed = audit(OUT, name, bars, events, splits, dates[0], dates[-1])
    summary = summarize(OUT / f"{name}_daily.csv", OUT / f"{name}_trades.csv")
    for key in ("net_return", "max_drawdown", "trades", "total_fee"):
        assert abs(result[key] - summary[key]) < 1e-7 and abs(result[key] - reconstructed[key]) < 1e-7
    summary["source_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in sorted(inputs.glob("*")) if f.is_file()}
    summary["reconciliation"] = reconstructed
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(name, summary["terminal"], summary["net_return"], summary["max_drawdown"], summary["trades"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["training", "holdout"])
    stage = parser.parse_args().stage
    lock = check_inputs()
    OUT.mkdir(exist_ok=True)
    if stage == "training":
        runner.run(runner.TRAIN_INPUTS, {"C": runner.FOLDS["C"]}, runner.MODELS, range(5), OUT / "c.csv")
        account(runner.TRAIN_INPUTS, "training_219", "2025-01-02", "2025-11-27")
    else:
        assert (OUT / "training_219.json").is_file() and (OUT / "c.csv").is_file()
        account(runner.ROUND3 / "holdout/inputs", "test_2026", *lock["interval"])
