"""Freeze the training winner, then allow only that candidate to score the holdout."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from . import signals

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
LOCK = OUT / "freeze.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(books):
    table = pd.read_csv(books / "summary.csv")
    assert set(table.fold)=={"A","B","C"} and set(table.model)==set(signals.NAMES)
    assert len(table)==60 and not table.duplicated(["model","fold","phase"]).any()
    folds = table.groupby(["model","fold"])[["net_return","max_drawdown"]].median()
    ranks = folds.groupby("model").agg(worst=("net_return","min"),median=("net_return","median"),
                                        drawdown=("max_drawdown","median")).reset_index()
    ranks = ranks.sort_values(["worst","median","drawdown","model"],ascending=[False,False,False,True])
    files = [HERE / n for n in ["PROTOCOL.md","signals.py","book.py","share_book.py","lock_run.py",
                                "data/dividends_2024_2025.csv","outputs/oof.pkl","outputs/fit.json"]]
    files += [books / "summary.csv",HERE.parent / "data_audit/train_manifest.json",
              HERE.parent / "data_audit/dolt_test_manifest.json",HERE.parent / "execution_audit/stock_book.py",
              HERE.parent / "execution_audit/strict_share_portfolio.py"]
    for n in ("stock_dividend_tax.py","backtest_actions.py","fund_dividends.py","io.py"):
        files.append(HERE.parents[2] / "quantlab/core" / n)
    root = HERE.parents[2]
    lock = dict(selected=ranks.iloc[0].model, registered_utc=datetime.now(timezone.utc).isoformat(),
                ranking=ranks.to_dict(orient="records"),train_end="2025-12-31",test_end="2026-11-30",
                files={str(p.relative_to(root).as_posix()):sha(p) for p in files})
    with LOCK.open("x",encoding="utf-8") as stream:
        json.dump(lock,stream,indent=2)
    print(ranks.to_string(index=False))


def test_scores():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    for name,expected in lock["files"].items():
        assert sha(HERE.parents[2] / name)==expected, name
    provider = HERE.parent / "data_audit/test_csi800_2025_20261130_dolt"
    signals.score(provider,lock["selected"],"2026-01-01","2026-11-30",OUT / "test_scores.pkl")
    print("Scored frozen candidate",lock["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("freeze").add_argument("training_books",type=Path)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command=="freeze":
        freeze(args.training_books.resolve())
    else:
        test_scores()
