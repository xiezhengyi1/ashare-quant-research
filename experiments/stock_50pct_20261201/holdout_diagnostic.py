"""Apply the same approximate research ledger to the frozen model only."""
import argparse
import json
from pathlib import Path

import pandas as pd
from quantlab.core.io import Panel

from execution_audit.portfolio_train_diagnostic import CASES, pool_benchmark, run_single_fold, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", type=Path)
    parser.add_argument("end", type=pd.Timestamp)
    args = parser.parse_args()
    freeze = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    for name, fingerprint in freeze["files"].items():
        assert sha(ROOT / name) == fingerprint, name
    model = freeze["selected"]
    scores = pd.read_pickle(OUT / f"holdout_{args.end.date()}.pkl")
    panel = Panel(args.provider)
    codes = panel.codes("csi800_pit")
    series = {field:panel.load(field, codes=codes, start="2025-01-02", end=args.end, use_cache=False)
              for field in ("open","close","volume","amount")}
    close = series["close"]
    open_px = series["open"].where(series["volume"].gt(0))
    valid = close.gt(0) & series["volume"].gt(0)
    eligible = (valid & valid.cumsum().ge(120) & series["amount"].rolling(20).median().ge(50_000)
                & panel.instruments("csi800_pit").mask(close.index, codes))
    dates = close.loc["2026-01-01":args.end].index
    assert scores.index.get_level_values("datetime").unique().equals(dates)
    dest = OUT / f"diagnostic_through_{args.end.date()}"
    dest.mkdir(exist_ok=True)
    trials = []
    for phase in range(5):
        for case in CASES:
            row, daily, trades = run_single_fold(scores, open_px, close, series["volume"], eligible,
                                                model, "TEST", phase, case)
            trials.append(row)
            if phase == 0 and case == "base":
                pd.DataFrame(daily).to_csv(dest / "daily.csv",index=False)
                pd.DataFrame(trades).to_csv(dest / "trades.csv",index=False)
    runs = pd.DataFrame(trials)
    runs["pool_benchmark_return"] = pool_benchmark(close.where(series["volume"].gt(0)).loc[dates],
                                                   eligible.loc[dates])
    runs.to_csv(dest / "runs.csv", index=False)
    print(runs.query("phase == 0").to_string(index=False))


if __name__ == "__main__":
    main()
