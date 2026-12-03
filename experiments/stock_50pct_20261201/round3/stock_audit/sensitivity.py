from pathlib import Path

import pandas as pd

from experiments.stock_50pct_20261201.round2.book import prepare, read_events, run
from quantlab.core.fund_dividends import CashDistribution

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
STUDY = ROUND.parent
MODEL = "market_residual_reversal"
breadth = ROUND / "breadth"
predictions = pd.read_pickle(breadth / "train_scores.pkl")[[MODEL, "fold"]]
exposure = pd.read_csv(breadth / "exposure.csv", parse_dates=["date"])
flags = exposure.loc[exposure.model.eq(MODEL)].set_index("date").exposure
market, benchmark = prepare(STUDY / "data_audit/train_csi800_2023_2025", "2025-12-31")
market["eligible"] = market["eligible"].mul(flags.reindex(market["eligible"].index, fill_value=0).astype(bool), axis=0)
events, shares = read_events(STUDY / "round2/data/dividends_2024_2025.csv", market["eligible"].columns)
supplements = [
    CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
    CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
]
assert not {(event.code, event.ex_date) for event in supplements} & {(event.code, event.ex_date) for event in events}
after = run(predictions, MODEL, market, events + supplements, shares, benchmark, ["A", "B", "C"], HERE / "supplemented")
before = pd.read_csv(breadth / "books" / MODEL / "summary.csv")
joined = before[["fold", "phase", "net_return"]].merge(
    after[["fold", "phase", "net_return"]], on=["fold", "phase"], validate="one_to_one", suffixes=("_before", "_after")
)
joined["delta"] = joined.net_return_after - joined.net_return_before
joined.to_csv(HERE / "phase_deltas.csv", index=False)
medians = joined.groupby("fold")[["net_return_before", "net_return_after"]].median()
medians.to_csv(HERE / "fold_medians.csv")
print(joined.to_string(index=False), medians.to_string(), medians.min().to_dict(), sep="\n")
