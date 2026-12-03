"""Create or verify the research rules fixed before the first forward open."""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORD = HERE / "registration.json"
CST = timezone(timedelta(hours=8))
FIRST_OPEN = datetime(2026, 12, 2, 9, 30, tzinfo=CST)
TERMS = {"signal_anchor": "2026-12-01", "earliest_execution": FIRST_OPEN.isoformat(),
         "future_trading_sessions": 219, "project_period": ["2026-01-05", "2026-11-30"],
         "phase": 0, "primary": "peer_diffusion", "control": "own_reversal",
         "starting_cash_each": 200_000, "target_primary_nav": 300_000}


def references():
    paths = [HERE / "PROTOCOL.md", HERE.parent / "round4/diffusion/design.md",
             HERE.parent / "round4/diffusion/replay.py", HERE.parent / "round4/ab_selection.json",
             HERE.parent / "round2/book.py", HERE.parent / "round2/share_book.py",
             HERE.parent / "execution_audit/stock_book.py", HERE.parent / "execution_audit/strict_share_portfolio.py",
             ROOT / "quantlab/core/backtest_actions.py", ROOT / "quantlab/core/fund_dividends.py",
             ROOT / "quantlab/core/stock_dividend_tax.py"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def check():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    registered = datetime.fromisoformat(record["registered_at"])
    assert datetime(2026, 12, 1, 15, tzinfo=CST) <= registered < FIRST_OPEN
    assert all(record[key] == value for key, value in TERMS.items())
    assert record["rule_sha256"] == references()
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["create", "verify"])
    if parser.parse_args().action == "create":
        now = datetime.now(CST)
        assert now < FIRST_OPEN
        record = {"registered_at": now.isoformat(), **TERMS, "rule_sha256": references()}
        with RECORD.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
    result = check()
    print(result["registered_at"], result["primary"], "vs", result["control"])
