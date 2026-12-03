"""Measure first-fold fund signal availability without constructing return labels."""

import json

import numpy as np
import pandas as pd

from .pm_first_fold_event_coverage_v39 import OUT
from .pm_earnings_panel_readiness_v38 import OUT as PANEL, weights
from .stability import FOLDS, digest
from .stability_new_listings_v12 import OUT as TRAIN


DIRECTION = {"up": 1, "down": -1, "flat": 0, "unseen": 0}


def main():
    event_path = OUT / "first_fold_event_readiness.csv"
    event_proof = OUT / "first_fold_event_readiness.json"
    sources = json.loads(event_proof.read_text(encoding="utf-8"))
    assert digest(event_path) == sources["events_sha256"]
    events = pd.read_csv(event_path, dtype={"code": str})
    events["delta"] = events.direction.map(DIRECTION) - events.prior_direction.map(DIRECTION)
    with_event = dict(tuple(events.groupby("signal_date")))
    empty = events.iloc[:0]
    peer_path = OUT / "fixed_peers" / "peer_ranking.csv"
    peer_proof = OUT / "fixed_peers" / "manifest.json"
    assert digest(peer_path) == json.loads(peer_proof.read_text(encoding="utf-8"))["outputs"][peer_path.name]
    peer_table = pd.read_csv(peer_path)
    peers = peer_table.loc[peer_table.qualifies_for_benchmark].groupby("target").peer.apply(list).to_dict()
    query_path = PANEL / "query_weight_coverage.csv"
    query = pd.read_csv(query_path).set_index(["fund", "signal_date"])
    bar_path = TRAIN / "train_bars.csv"
    start, last = FOLDS["2024H2"]
    bars = pd.read_csv(bar_path, header=[0, 1], index_col=0, parse_dates=True).loc[start:last, "open"]
    dates = bars.index.strftime("%Y-%m-%d")
    rows = []
    for fund, book in weights().groupby("fund"):
        ledgers = {when: frame.set_index("security_code").weight for when, frame in book.groupby("first_signal")}
        for index, day in enumerate(dates):
            current = ledgers[max(when for when in ledgers if when <= day)]
            disclosed = with_event.get(day, empty)
            held = disclosed.loc[disclosed.code.isin(current.index)].copy()
            coverage = float(query.loc[(fund, day), "query_weight_fraction"])
            unknown = bool(held.delta.isna().any() or coverage < .90)
            value = np.nan if unknown else float(np.dot(held.code.map(current), held.delta))
            label_window = index+6 < len(dates)
            benchmark = peers.get(fund, [])
            quotes_ready = (label_window and len(benchmark) == 5 and
                            bool(bars.iloc[[index+1,index+6]][[fund,*benchmark]].gt(0).all().all()))
            bucket = ("unknown" if unknown else "positive" if value > 1e-12 else
                      "negative" if value < -1e-12 else "observed_zero" if len(held) else "no_event")
            rows.append(dict(fund=fund, signal_date=day, score=value, bucket=bucket,
                             disclosed_company_periods=len(held), holdings_query_fraction=coverage,
                             fold_label_window=label_window, fixed_peer_quotes_available=quotes_ready))
    daily = pd.DataFrame(rows)
    daily["usable"] = daily.bucket.ne("unknown") & daily.fixed_peer_quotes_available
    daily["nonzero"] = daily.bucket.isin(["positive", "negative"])
    daily["usable_nonzero"] = daily.usable & daily.nonzero
    outputs = [OUT/name for name in ("first_fold_daily_availability.csv", "first_fold_sample_counts.csv")]
    daily.to_csv(outputs[0], index=False)
    summary = daily.groupby("fund").agg(days=("signal_date", "size"), unknown_days=("bucket", lambda x: x.eq("unknown").sum()),
                                        with_peers=("fixed_peer_quotes_available", "sum"), usable_days=("usable", "sum"),
                                        nonzero_days=("nonzero", "sum"), usable_nonzero_days=("usable_nonzero", "sum"))
    counts = daily.groupby(["fund", "bucket"]).size().unstack(fill_value=0)
    summary = summary.join(counts[["positive", "negative", "observed_zero", "no_event"]])
    summary["passes_20_nonzero_days"] = summary.usable_nonzero_days.ge(20)
    summary.to_csv(outputs[1])
    report = dict(
        records=len(daily), days_with_eligible_quotes=int(daily.fixed_peer_quotes_available.sum()),
        unavailable_signals=int(daily.bucket.eq("unknown").sum()), usable_records=int(daily.usable.sum()),
        usable_nonzero=int(daily.usable_nonzero.sum()),
        usable_bucket_sizes={name:int(count) for name, count in daily.loc[daily.usable, "bucket"].value_counts().items()},
        required_nonzero_days_per_etf=20, etfs_passing_nonzero_days=int(summary.passes_20_nonzero_days.sum()),
        inputs={path.name:digest(path) for path in (event_path,event_proof,peer_path,peer_proof,query_path,bar_path)},
        outputs={path.name:digest(path) for path in outputs},
    )
    (OUT/"first_fold_daily_availability.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
