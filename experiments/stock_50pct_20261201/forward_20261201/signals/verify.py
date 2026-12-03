"""Compare two as-of historical cuts to the original, frozen replay function."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from ...round4.diffusion import replay
from . import build as builder
from .build import HERE, TEST, digest, fingerprint, history, inputs, month_graph, ranked, score_day


def verify(day, scratch):
    market, _ = replay.prepare(TEST, day)
    fields = history(TEST, day)
    assert fields["close"].index[-1] == day
    eligible, residual, shock = inputs(fields)
    pd.testing.assert_frame_equal(market["eligible"], eligible)
    graph, window, codes, qualified, links = month_graph(eligible, residual, day)
    month_start = graph.month_start.iloc[0]
    with patch.multiple(replay, TRAIN=TEST, END=str(day.date()),
                        FOLDS={"A": (str(month_start.date()), str(day.date()))}, HERE=scratch):
        original, original_eligible = replay.scores(market)
    actual = score_day(shock, day, codes, qualified, links)
    expected = original.loc[[day], replay.MODELS]
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    pd.testing.assert_index_equal(actual.index.get_level_values("instrument"),
                                  eligible.columns[original_eligible.loc[day]].rename("instrument"))
    reference_graph = pd.read_csv(scratch / "peer_graph.csv", parse_dates=["month_start", "graph_as_of"],
                                  float_precision="round_trip")
    pd.testing.assert_frame_equal(graph, reference_graph, check_exact=True)
    return {"date": str(day.date()), "history_panel_sha256": fingerprint(fields),
            "month_first_session": str(month_start.date()), "graph_as_of": str(window[-1].date()),
            "graph_window": [str(window[0].date()), str(window[-1].date())],
            "graph_sessions": len(window), "graph_edges": len(graph),
            "paired_score_rows": len(actual), "match": "exact"}


def verify_daily_ingest(scratch):
    day, prior = pd.Timestamp("2026-11-30"), pd.Timestamp("2026-11-27")
    fields = history(TEST, day)
    snapshot = {name: frame.loc[day] for name, frame in fields.items()}
    members = snapshot["member"].index[snapshot["member"]]
    bars = pd.DataFrame(snapshot).loc[members]
    bars["adjusted_close"] = bars["close"]
    bars["volume_shares"] = bars.volume.astype(float) * bars.factor.astype(float) * 100
    bars["amount_cny"] = bars.amount.astype(float) * 1000
    active = bars.close.gt(0) & bars.volume.gt(0)
    bars["status"] = active.map({True: "traded", False: "suspended"})
    bars["date"], bars["source"] = day, "historical verification fixture"
    bars.index.name = "code"
    manifest_path, bars_path, members_path = builder.evidence_files(scratch, day)
    bars.to_csv(bars_path)
    pd.DataFrame({"code": [*members, "SZ999999"], "date": day}).to_csv(members_path, index=False)
    manifest = {"date": str(day.date()), "previous_session": str(prior.date()),
                "market_bar_rows": len(bars), "csi800_members": len(members) + 1,
                "bars_sha256": digest(bars_path), "membership_sha256": digest(members_path),
                "coverage": {"market_complete": False, "csi800_complete": True},
                "verified_listing_dates": {"SZ999999": {"date": str(day.date()),
                                                       "source": "synthetic listing fixture"}}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with patch.multiple(builder, CUTOFF=prior, FIRST=day):
        output = scratch / "output"
        status = builder.build(day, scratch, output)
    assert status["status"] == "ready" and status["verified_under_120_sessions"] == ["SZ999999"]
    eligible, residual, shock = inputs(fields)
    _, _, codes, qualified, links = month_graph(eligible, residual, day)
    expected = ranked(score_day(shock, day, codes, qualified, links), day)
    actual = pd.read_csv(output / "rankings.csv", parse_dates=["signal_date"], float_precision="round_trip")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    return {"date": str(day.date()), "previous_session": str(prior.date()),
            "checks": ["member_only_bars", "verified_listing_under_120", "exact_rankings"],
            "ranking_rows": len(actual), "match": "exact"}


def main():
    with TemporaryDirectory(dir=HERE) as temporary:
        scratch = Path(temporary)
        checks = [verify(pd.Timestamp(day), scratch) for day in ("2026-11-30", "2026-10-08")]
        daily_ingest = verify_daily_ingest(scratch)
    record = {"frozen_replay_sha256": digest(Path(replay.__file__)),
              "signal_builder_sha256": digest(HERE / "build.py"), "checks": checks,
              "daily_ingest": daily_ingest}
    payload = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    (HERE / "historical_verification.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
