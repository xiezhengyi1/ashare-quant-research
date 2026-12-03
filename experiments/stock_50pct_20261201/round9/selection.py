"""Freeze the two paired training comparisons before inspecting 2026."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..round7.select_ab import rank


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCK = HERE / "selection.json"


def compare():
    candidates = []
    for name in ("disclose", "media"):
        row = rank(HERE / name)
        row["branch"] = name
        candidates.append(row)
    return sorted(candidates, key=lambda r: (-r["worst"], -r["paired_median"], r["branch"]))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(inputs):
    ranked = compare()
    files = [HERE / "PROTOCOL.md", Path(__file__), *inputs]
    for name in ("media", "disclose", "news"):
        files.extend(sorted((HERE / name).glob("*.py")))
    for name in ("media", "disclose"):
        files.extend([HERE / name / "ab.csv", HERE / name / "design.md"])
    for name in ("round7/select_ab.py", "round3/etf/replay.py", "round2/share_book.py",
                 "round2/book.py", "execution_audit/stock_book.py", "data_audit/train_manifest.json"):
        files.append(HERE.parent / name)
    hashes = {p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in files}
    with LOCK.open("x", encoding="utf-8") as out:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), selected=ranked[0]["branch"],
                       ranking=ranked, phase=0, start="2026-01-05", end="2026-11-30",
                       initial_cash=200000, hashes=hashes), out, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "verify"])
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        seal(args.inputs)
    saved = json.loads(LOCK.read_bytes())
    assert saved["ranking"] == compare()
    assert all(sha(ROOT / k) == v for k, v in saved["hashes"].items())
    print(saved["utc"], saved["selected"], [(r["branch"], r["worst"]) for r in saved["ranking"]])
