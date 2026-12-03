"""Check both frozen ETF accounts against their independent cash and share ledgers."""
import json
from pathlib import Path

import pandas as pd

from ..round3.etf.audit_account import audit
from ..round7.period_metrics import summarize


HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "round3/etf/holdout/inputs"
OUT = HERE / "evaluation"


def main():
    lock = json.loads((HERE / "selection.json").read_bytes())
    assert lock["selected"] == "media"
    prices = pd.read_csv(INPUTS / "prices.csv", parse_dates=["date"], date_format="%Y%m%d")
    bars = prices.pivot(index="date", columns="code", values=["open", "close", "volume"])
    dist = json.loads((INPUTS / "distributions.json").read_bytes())
    splits = json.loads((INPUTS / "splits.json").read_bytes())
    summaries = {}
    for model in ("primary", "control"):
        name = f"test_TEST_{model}_0"
        direct = summarize(OUT / f"{name}_daily.csv", OUT / f"{name}_trades.csv")
        independent = audit(OUT, name, bars, dist, splits, pd.Timestamp(lock["start"]), pd.Timestamp(lock["end"]))
        for key in ("net_return", "max_drawdown", "trades", "total_fee"):
            assert abs(direct[key] - independent[key]) < 1e-7
        summaries[model] = direct
    coverage = pd.read_csv(OUT / "test_news_coverage.csv")
    actionable = coverage.loc[coverage.has_next_open_in_window]
    summaries["signals"] = {"all_scheduled": len(coverage), "actionable": len(actionable),
                            "target_changed": int(actionable.changed_equity_target.sum()),
                            "states": actionable.state.value_counts().to_dict()}
    summaries["paired_net_return_difference"] = summaries["primary"]["net_return"] - summaries["control"]["net_return"]
    (OUT / "audit.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
