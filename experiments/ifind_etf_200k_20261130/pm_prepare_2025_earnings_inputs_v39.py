"""Prepare the archived standard-title scope for a parser coverage diagnostic."""

import json

import pandas as pd

from .pm_collect_2025_official_v39 import OUT
from .stability import digest


def main():
    documents = OUT / "official_documents"
    candidates = OUT / "held_candidate_documents.csv"
    proof_path = documents / "archive_manifest.json"
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    table = documents / "archive_results.csv"
    adjudicated = OUT / "catalogue_only_originals" / "review.csv"
    assert digest(candidates) == proof["catalogue_sha256"]
    assert digest(table) == proof["archive_results_sha256"]
    types = {"announcement_id": str, "code": str}
    source = pd.read_csv(candidates, dtype=types)
    archives = pd.read_csv(table, dtype=types)
    reviews = pd.read_csv(adjudicated, dtype=types)
    outside = set(reviews.loc[reviews.assessment.str.startswith("ineligible_"), "announcement_id"])
    assert outside.issubset(set(source.announcement_id))
    space = source.merge(archives[["announcement_id", "state", "pdf_sha256", "text_sha256"]],
                         on="announcement_id", validate="one_to_one", how="left")
    assert len(space) == len(archives) == proof["candidates"]
    assert space.state.notna().all()
    index = space.loc[~space.announcement_id.isin(outside)]
    assert index.state.eq("text_saved").all()
    assert all(digest(documents/f"{row.announcement_id}.pdf") == row.pdf_sha256 and
               digest(documents/f"{row.announcement_id}.txt") == row.text_sha256 for row in index.itertuples())
    output = OUT / "machine_inputs.csv"
    index[source.columns].to_csv(output, index=False)
    report = dict(archived=len(space), excluded_proven_ineligible=len(outside), parser_input=len(index),
                  inputs={path.name:digest(path) for path in (candidates, proof_path, table, adjudicated)},
                  machine_inputs_sha256=digest(output))
    (OUT / "machine_inputs.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
