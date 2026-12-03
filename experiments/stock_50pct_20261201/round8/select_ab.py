"""Register the single validation candidate from the two training half-years."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..round7 import select_ab as prior


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def records():
    ranking = []
    files = [Path(__file__), HERE / "PROTOCOL.md", Path(prior.__file__)]
    for branch in ("down", "sector", "volume"):
        path = HERE / branch
        stats = prior.rank(path)
        stats["branch"] = branch
        ranking.append(stats)
        files.extend([path / "ab.csv", path / "design.md", *sorted(path.glob("*.py"))])
    ranking.sort(key=lambda r: (-r["worst"], -r["paired_median"], r["branch"]))
    refs = ["round4/etf/replay.py","round7/overnight/replay.py","round2/book.py","round2/share_book.py",
            "round2/data/dividends_2024_2025.csv","data_audit/train_manifest.json"]
    files.extend(HERE.parent / f for f in refs)
    files.extend(ROOT / f for f in ["quantlab/core/fund_backtest.py","quantlab/core/backtest_actions.py",
                                   "quantlab/core/io.py","quantlab/core/fund_dividends.py"])
    files.extend([HERE.parent / "round4/etf/universe.csv",
                  ROOT / "experiments/ifind_etf_200k_20261130/stability_broad_data.py",
                  ROOT / "experiments/ifind_etf_200k_20261130/stability_v2_60pct/broad_rotation_v7/train_bars.csv",
                  HERE.parent / "execution_audit/stock_book.py",
                  HERE.parent / "execution_audit/strict_share_portfolio.py",
                  ROOT / "quantlab/core/stock_dividend_tax.py"])
    return dict(selected=ranking[0]["branch"], model="primary", phase=0, ranking=ranking,
                fingerprints={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=["freeze","verify"])
    operation=parser.parse_args().operation
    path=HERE/"selection.json"
    info=records()
    if operation=="freeze":
        with path.open("x",encoding="utf-8") as f:
            json.dump(dict(registered_utc=datetime.now(timezone.utc).isoformat(),**info),f,indent=2)
    lock=json.loads(path.read_bytes())
    assert all(lock[k]==v for k,v in info.items())
    print(lock["registered_utc"],lock["selected"],[(r["branch"],r["worst"]) for r in lock["ranking"]])
