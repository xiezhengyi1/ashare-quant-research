"""Reconcile the selected stock account using the locked training data only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..round2.verify_account import verify
from ..round3.stock_eval import TRAIN, STUDY
from quantlab.core.io import Panel


HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    selected = json.loads((HERE / "ab_selection.json").read_text(encoding="utf-8"))["selected"]
    directory = HERE / "diffusion/books" / selected
    actions = pd.read_csv(STUDY / "round2/data/dividends_2024_2025.csv")
    extra = pd.DataFrame([
        ["603056.SH", "2025-06-10 00:00:00", "2025-06-11 00:00:00", 1.44],
        ["000538.SZ", "2025-09-23 00:00:00", "2025-09-24 00:00:00", 10.19]],
        columns=["SECUCODE", "EQUITY_RECORD_DATE", "EX_DIVIDEND_DATE", "PRETAX_BONUS_RMB"])
    with TemporaryDirectory() as work:
        combined = Path(work) / "events.csv"
        pd.concat([actions, extra], ignore_index=True).to_csv(combined, index=False)
        result = verify(directory, TRAIN, combined)
    assert max(result["max_abs_errors_cny"].values()) < 1e-5
    trades = pd.read_csv(directory / "main_trades.csv", parse_dates=["date"])
    codes = sorted(set(trades.code))
    panel = Panel(TRAIN)
    fields = panel.load_many(["open", "volume", "factor"], codes=codes, end="2025-12-31")
    prices = fields["open"].astype(float).div(fields["factor"]).round(2)
    for row in trades.itertuples(index=False):
        np.testing.assert_allclose(row.price, prices.at[row.date, row.code], atol=1e-9)
        assert fields["volume"].at[row.date, row.code] > 0
    result["open_price_crosscheck"] = {"source": "same clipped provider; raw open derived independently",
                                       "trades_matched": len(trades)}
    (HERE / "ledger_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
