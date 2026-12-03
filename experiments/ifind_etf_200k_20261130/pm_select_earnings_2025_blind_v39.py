"""Freeze a deterministic official-source sample before reviewing parser labels."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from .pm_collect_2025_official_v39 import OUT as CATALOGUE
from .stability import FOLDS, digest


OUT = CATALOGUE / "blind_review"
COUNTS = {"forecast": 12, "flash": 8}
EDGE_CASES = {"1223391637", "1222662474", "1222970619"}


def main():
    source = CATALOGUE / "machine_inputs.csv"
    archive = CATALOGUE / "official_documents" / "archive_results.csv"
    verification = json.loads((CATALOGUE / "machine_inputs.json").read_text(encoding="utf-8"))
    assert digest(source) == verification["machine_inputs_sha256"]
    assert digest(archive) == verification["inputs"][archive.name]
    flow = pd.read_csv(source, dtype=str)
    files = pd.read_csv(archive, dtype=str)
    flow = flow.merge(files[["announcement_id", "pdf_sha256", "text_sha256"]], on="announcement_id",
                      how="left", validate="one_to_one")
    assert flow[["pdf_sha256", "text_sha256"]].notna().all().all()
    flow["rank_hash"] = flow.announcement_id.map(lambda value: hashlib.sha256(f"v39-2025-blind:{value}".encode()).hexdigest())
    samples, counts = [], {}
    for fold in ("2025H1", "2025H2"):
        first, last = FOLDS[fold]
        eligible = flow.loc[flow.signal_date.between(first, last)]
        for kind, size in COUNTS.items():
            selected = eligible.loc[eligible.kind.eq(kind)].sort_values(["rank_hash", "announcement_id"]).head(size)
            assert len(selected) == size
            samples.append(selected.assign(fold=fold, selection="deterministic"))
            counts[f"{fold} {kind}"] = len(selected)
    core = pd.concat(samples)
    edge = flow.loc[flow.announcement_id.isin(EDGE_CASES) & ~flow.announcement_id.isin(core.announcement_id)]
    combined = pd.concat([core, edge.assign(fold="2025H1", selection="subject_or_revision")], ignore_index=True)
    assert combined.announcement_id.is_unique and EDGE_CASES.issubset(set(combined.announcement_id))
    OUT.mkdir(exist_ok=True)
    output = OUT / "blind_sample.csv"
    combined.to_csv(output, index=False)
    proof = dict(randomized_counts=counts, explicit_cases=sorted(EDGE_CASES), documents=len(combined),
                 inputs={path.name: digest(path) for path in (source, archive, Path(__file__))},
                 sample_sha256=digest(output), outcomes_loaded=False)
    (OUT / "manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    main()
