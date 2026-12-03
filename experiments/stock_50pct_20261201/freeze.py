"""Lock the winner selected by the prespecified training-window portfolio comparison."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
AUDIT = ROOT / "execution_audit"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with (AUDIT / "training_model_ranking.csv").open(encoding="utf-8") as stream:
        ranking = list(csv.DictReader(stream))
    manifest = json.loads((AUDIT / "training_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["outputs"].items():
        assert sha(AUDIT / name) == expected
    assert manifest["oof_sha256"] == sha(OUT / "oof.pkl")
    assert manifest["provider_manifest_sha256"] == sha(ROOT / "data_audit/train_manifest.json")
    names = ["PROTOCOL.md","train.py","score_holdout.py","holdout_diagnostic.py","freeze.py",
             "outputs/lgb.txt","outputs/ridge.npz","outputs/fit.json","outputs/fold_ic.csv",
             "execution_audit/training_model_ranking.csv","execution_audit/training_manifest.json",
             "execution_audit/portfolio_train_diagnostic.py","execution_audit/stock_book.py",
             "../../quantlab/core/io.py","../../quantlab/core/backtest_actions.py",
             "../../quantlab/core/fund_dividends.py","../../quantlab/core/stock_dividend_tax.py",
             "data_audit/train_manifest.json","data_audit/train_field_provenance.csv"]
    lock = dict(utc=datetime.now(timezone.utc).isoformat(), selected=ranking[0]["model"],
                training_ranking=ranking, cutoff="2025-12-31", primary_phase=0,
                assessment_end="2026-11-30", files={name:sha(ROOT / name) for name in names})
    with (OUT / "freeze.json").open("x",encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2)
    print("Frozen candidate:",lock["selected"])


if __name__ == "__main__":
    main()
