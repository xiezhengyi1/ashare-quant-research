"""Select one rule from the registered cash accounts before the next period."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
BRANCHES = ("divchange", "etfconfirm", "overnight")
LOCK = HERE / "selection.json"


def rank(branch):
    with (HERE / branch / "ab.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    panel = {(r["model"], r["fold"], int(r["phase"])): r for r in rows}
    assert len(rows) == 20 and set(panel) == set(product(("primary", "control"), "AB", range(5)))
    stats = {"branch": branch}
    differences = []
    for fold in "AB":
        for model in ("primary", "control"):
            group = [panel[(model, fold, phase)] for phase in range(5)]
            stats[f"{fold}_{model}"] = median(float(r["net_return"]) for r in group)
            stats[f"{fold}_{model}_drawdown"] = median(float(r["max_drawdown"]) for r in group)
        deltas = [float(panel["primary", fold, phase]["net_return"])
                  - float(panel["control", fold, phase]["net_return"]) for phase in range(5)]
        differences.extend(deltas)
    stats["worst"] = min(stats["A_primary"], stats["B_primary"])
    stats["paired_median"] = median(differences)
    return stats


def evidence():
    paths = [Path(__file__), HERE / "PROTOCOL.md"]
    for branch in BRANCHES:
        paths.extend((HERE / branch / "design.md", HERE / branch / "ab.csv"))
        paths.extend(sorted((HERE / branch).glob("*.py")))
    paths.extend((STUDY / name for name in (
        "round2/book.py", "round2/share_book.py", "round2/data/dividends_2024_2025.csv",
        "round3/etf/replay.py", "round3/fundamental/score.py", "round3/stock_eval.py",
        "data_audit/train_manifest.json",
        "execution_audit/stock_book.py", "execution_audit/strict_share_portfolio.py")))
    paths.extend(sorted((STUDY / "round3/etf/training_inputs").glob("*")))
    paths.extend(ROOT / "quantlab/core" / name for name in (
        "fund_backtest.py", "fund_dividends.py", "stock_dividend_tax.py", "backtest_actions.py", "io.py"))
    paths.append(ROOT / "quantlab/config.py")
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def provider_hash():
    provider = STUDY / "data_audit/train_csi800_2023_2025"
    digest = hashlib.sha256()
    for path in sorted(p for p in provider.rglob("*") if p.is_file()):
        digest.update(path.relative_to(provider).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "verify"])
    action = parser.parse_args().action
    table = sorted(map(rank, BRANCHES), key=lambda r: (-r["worst"], -r["paired_median"], r["branch"]))
    record = dict(selected=table[0]["branch"], model="primary", phase=0, ranking=table,
                  initial_cash=200000, interval=["2026-01-05", "2026-11-30"], hashes=evidence(),
                  stock_training_provider_sha256=provider_hash())
    if action == "freeze":
        with LOCK.open("x", encoding="utf-8") as out:
            json.dump(dict(registered_utc=datetime.now(timezone.utc).isoformat(), **record),
                      out, ensure_ascii=False, indent=2)
    saved = json.loads(LOCK.read_text(encoding="utf-8"))
    assert all(saved[k] == v for k, v in record.items())
    print(json.dumps(dict(registered_utc=saved["registered_utc"], selected=record["selected"], ranking=table)))


if __name__ == "__main__":
    main()
