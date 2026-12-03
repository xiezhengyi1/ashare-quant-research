"""Rank the 180 pre-2026 accounts and seal the chosen replay and its inputs."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = HERE.parent
ETF_SOURCE = ROOT / "experiments/ifind_etf_200k_20261130"
SUMMARY = {b: HERE / b / "books/summary.csv" for b in ("breadth", "fundamental")}
SUMMARY["etf"] = HERE / "etf/summary.csv"
LOCK = HERE / "freeze.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rank():
    frames = []
    for branch, file in SUMMARY.items():
        frame = pd.read_csv(file).assign(branch=branch)
        models = frame.model.unique()
        assert len(models) == 4 and len(frame) == 60
        assert set(zip(frame.model, frame.fold, frame.phase)) == set(product(models, "ABC", range(5)))
        assert frame[["net_return", "max_drawdown"]].notna().all().all()
        frames.append(frame)
    halves = pd.concat(frames).groupby(["branch", "model", "fold"])[["net_return", "max_drawdown"]].median()
    returns = halves.net_return.unstack()
    table = returns.assign(worst=returns.min(axis=1), median=returns.median(axis=1),
                           median_drawdown=halves.max_drawdown.unstack().median(axis=1))
    return table.reset_index().sort_values(["worst", "median", "median_drawdown", "model"],
                                           ascending=[False, False, False, True])


def inputs():
    files = [Path(__file__).resolve(), HERE / "GOAL.md", HERE / "stock_eval.py", *SUMMARY.values()]
    for branch in SUMMARY:
        files.append(HERE / branch / "design.md")
    for branch in ("breadth", "fundamental"):
        for name in ("score.py", "train_scores.pkl", "exposure.csv"):
            files.append(HERE / branch / name)
    files.extend((HERE / "etf/training_inputs").glob("*"))
    files.extend([HERE / "etf/replay.py", HERE / "etf/supplemental_distributions.json",
                  ETF_SOURCE / "extended_daily.csv",
                  ROOT / "experiments/multiasset_etf_20261010/verified_distributions_all.json"])
    for name in ("train_new_splits.json", "validation_new_splits.json"):
        files.append(ETF_SOURCE / "stability_v2_60pct/broad_rotation_v7" / name)
    for name in ("book.py", "share_book.py", "data/dividends_2024_2025.csv"):
        files.append(STUDY / "round2" / name)
    for name in ("stock_book.py", "strict_share_portfolio.py"):
        files.append(STUDY / "execution_audit" / name)
    for name in ("config.py", "core/fund_backtest.py", "core/fund_dividends.py", "core/backtest_actions.py",
                 "core/stock_dividend_tax.py", "core/io.py"):
        files.append(ROOT / "quantlab" / name)
    files.extend([STUDY / "data_audit/train_manifest.json", HERE / "training_ranking.csv"])
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        frozen = json.loads(LOCK.read_text(encoding="utf-8"))
        assert inputs() == frozen["sha256"]
        print("Verified", frozen["selected"], len(frozen["sha256"]), "SHA-256 digests")
    else:
        assert not sys.argv[1:] and not LOCK.exists()
        table = rank()
        table.to_csv(HERE / "training_ranking.csv", index=False)
        winner = table.iloc[0]
        frozen = {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "branch": winner.branch, "selected": winner.model, "phase": 0,
                  "validation_dates": ["2026-01-05", "2026-11-30"],
                  "selection": "Maximize worst half-year median of five phase net returns; then median return, median signed drawdown, ascending model ID.",
                  "training_accounts": 180, "worst_half_median": winner.worst, "sha256": inputs()}
        with LOCK.open("x", encoding="utf-8") as out:
            json.dump(frozen, out, indent=2)
        print(winner.to_string())
