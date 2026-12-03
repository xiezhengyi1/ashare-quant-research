"""Check scoring coverage and calendar-ready events before calculating returns."""

import json
from pathlib import Path

import pandas as pd

from .pm_earnings_panel_readiness_v38 import contemporaneous, weights
from .stability import FOLDS, digest
from .stability_new_listings_v12 import inputs


BASE = Path(__file__).resolve().parent / "stability_v2_60pct"
OUT = BASE / "official_source_adjudication_v39"
SCORING = BASE / "official_scored_v39"
AUDIT = BASE / "official_audit_v39"
PERIOD_END = {"Q1": "03-31", "H1": "06-30", "Q3": "09-30", "FY": "12-31"}
KNOWN = {"up", "down", "flat"}


def main():
    parser = SCORING / "official_direction.csv"
    parser_manifest = SCORING / "summary.json"
    signed = json.loads(parser_manifest.read_text(encoding="utf-8"))
    assert digest(parser) == signed["outputs"][parser.name]
    audit = AUDIT / "parser_comparison.json"
    checked = json.loads(audit.read_text(encoding="utf-8"))
    assert checked["inputs"][parser.name] == digest(parser)
    timings = AUDIT / "timing_check.json"
    assert json.loads(timings.read_text(encoding="utf-8"))["t_plus_6_inside_earliest_fold"] == 204

    columns = ["code", "publication_date", "signal_date", "period_end", "announcement_id", "direction", "source"]
    records = pd.read_csv(parser, dtype=str, keep_default_na=False)
    records["period_end"] = records.report_period.map(
        lambda value: f"{value[:4]}-{PERIOD_END[value[4:]]}" if value else ""
    )
    records["source"] = "standard_catalogue"
    documents = records.loc[records.unknown_reason.ne("third_party_subject"), columns]
    current = records.loc[records.unknown_reason.ne("third_party_subject") &
                          records.event_role.ne("superseded_same_day"), columns]

    supplement = OUT / "review.csv"
    additions = pd.read_csv(supplement, dtype=str, keep_default_na=False)
    additions = additions.loc[additions.assessment.ne("out_of_scope")].copy()
    bars, _, _ = inputs("train")
    days = bars.index
    additions["signal_date"] = days[days.searchsorted(pd.to_datetime(additions.publication_date), side="right")].strftime("%Y-%m-%d")
    additions["source"] = "original_source_disagreement"
    first, end = FOLDS["2024H2"]
    inside = additions.signal_date.between(first, end)
    documents = pd.concat([documents, additions.loc[inside, columns]])
    official = pd.concat([current, additions[columns]]).sort_values(["signal_date", "publication_date", "announcement_id"])
    assert official.announcement_id.is_unique and documents.announcement_id.is_unique

    states = {}
    entries = []
    _, holdings = contemporaneous(weights(), bars, {})
    period_confirmed = official.loc[official.period_end.ne("")]
    for key, group in period_confirmed.groupby(["signal_date", "code", "period_end"], sort=False):
        signal, code, period = key
        latest = group.publication_date.max()
        decisions = group.loc[group.publication_date.eq(latest), "direction"].unique()
        label = decisions[0] if len(decisions) == 1 else "unknown"
        previous = states.get((code, period), "unseen")
        states[(code, period)] = label
        if not first <= signal <= end:
            continue
        exposures = holdings[signal][code]
        entries.append(dict(signal_date=signal, publication_date=latest, code=code,
                            period_end=period, source_ids="|".join(group.announcement_id), direction=label,
                            prior_direction=previous, incremental=label in KNOWN and previous != "unknown" and
                            label != previous and (label != "flat" or previous in {"up", "down"}),
                            peer_ready=any(quoted and peers >= 5 for _, quoted, peers in exposures)))
    table = pd.DataFrame(entries)
    qualified = table.loc[table.incremental & table.peer_ready]
    output = OUT / "first_fold_event_readiness.csv"
    table.to_csv(output, index=False)
    effective = official.loc[official.signal_date.between(first, end)]
    report = dict(confirmed_scope_documents=len(documents),
                  raw_document_scores=int(documents.direction.isin(KNOWN).sum()),
                  documents_after_supersession=len(effective), effective_document_scores=int(effective.direction.isin(KNOWN).sum()),
                  effective_score_fraction=float(effective.direction.isin(KNOWN).mean()),
                  eligible_incremental_events=int(table.incremental.sum()), peer_ready_events=len(qualified),
                  peer_ready_company_periods=len(qualified.drop_duplicates(["code", "period_end"])),
                  peer_ready_publication_days=qualified.publication_date.nunique(),
                  peer_ready_signal_days=qualified.signal_date.nunique(),
                  inputs={p.name: digest(p) for p in (parser, parser_manifest, audit, timings, supplement, Path(__file__))},
                  events_sha256=digest(output))
    (OUT / "first_fold_event_readiness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
