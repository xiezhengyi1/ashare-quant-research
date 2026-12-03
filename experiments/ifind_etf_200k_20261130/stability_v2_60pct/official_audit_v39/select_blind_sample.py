"""Freeze an outcome-blind sample of the earliest-fold official notices."""

import hashlib
import json
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent/"earnings_panel_v38/earliest_fold_official_documents.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = pd.read_csv(SOURCE, dtype=str)
    assert len(rows) == 204 and rows.announcement_id.is_unique
    assert set(rows.kind) == {"forecast", "flash"}
    rows["draw_key"] = rows.announcement_id.map(lambda x: hashlib.sha256(("v39-blind:"+x).encode()).hexdigest())
    ordered = rows.sort_values(["draw_key", "announcement_id"], kind="stable")
    primary = set(ordered.loc[ordered.kind.eq("flash"), "announcement_id"].head(8))
    primary |= set(ordered.loc[ordered.kind.eq("forecast"), "announcement_id"].head(12))
    correction = set(rows.loc[rows.title.str.contains("更正|修正|修订"), "announcement_id"])
    subject = set(rows.loc[rows.code.eq("600030"), "announcement_id"])
    original = {"1220927394"}
    assert original.issubset(set(rows.announcement_id))
    sample = rows.loc[rows.announcement_id.isin(primary | correction | subject | original)].copy()
    sample["reason"] = sample.announcement_id.map(lambda x: "+".join(
        name for name, group in (("primary", primary), ("correction", correction), ("600030", subject),
                                  ("correction_original", original)) if x in group))
    sample = sample.sort_values(["kind", "draw_key", "announcement_id"], kind="stable")
    target = OUT/"blind_sample.csv"
    sample.to_csv(target, index=False)
    result = dict(population=204, primary_flash=8, primary_forecast=12,
                  correction_documents=len(correction), code_600030_documents=len(subject),
                  correction_original_documents=len(original),
                  final_documents=len(sample), by_kind=sample.kind.value_counts().to_dict(),
                  source_sha256=sha(SOURCE), sample_sha256=sha(target), selector_sha256=sha(Path(__file__)),
                  method="ascending SHA256('v39-blind:' + announcement_id); add all correction titles, code 600030 and paired original 1220927394")
    (OUT/"blind_sample_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(sample[["code", "publication_date", "announcement_id", "kind", "reason"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
