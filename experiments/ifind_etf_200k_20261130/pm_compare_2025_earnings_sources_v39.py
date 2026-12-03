"""Find in-scope 2025 source disagreements using keys rather than returns."""

import json

import pandas as pd

from .pm_collect_2025_official_v39 import OUT
from .pm_collect_earliest_official_v38 import OUT as EARLY
from .pm_earnings_panel_readiness_v38 import OUT as PANEL, contemporaneous, weights
from .stability import FOLDS, digest
from .stability_new_listings_v12 import inputs


def main():
    standard_path = OUT / "held_candidate_documents.csv"
    older_path = EARLY / "held_universe_metadata.csv"
    provider_path = PANEL / "held_provider_candidates.csv"
    keys = ["code", "publication_date", "kind"]
    official = pd.read_csv(standard_path, dtype={"code": str})
    older = pd.read_csv(older_path)
    older = older.loc[older.signal_date.between("2025-01-01", "2025-12-31") &
                      older.kind.isin(["forecast", "flash"]) & ~older.review_title].copy()
    older["code"] = older.code.str[2:]
    bars, _, _ = inputs("train")
    _, held = contemporaneous(weights(), bars, {})
    older = older.loc[[row.code in held[row.signal_date] for row in older.itertuples()]]
    official = pd.concat([older[keys + ["signal_date"]], official[keys + ["signal_date"]]])
    vendor = pd.read_csv(provider_path, dtype={"code": str})
    vendor["kind"] = vendor.kind.replace({"express": "flash"})
    tables, counts = [], []
    for fold in ("2025H1", "2025H2"):
        start, last = FOLDS[fold]
        first = official.loc[official.signal_date.between(start, last), keys]
        second = vendor.loc[vendor.signal_date.between(start, last), keys]
        compared = first.drop_duplicates().merge(second.drop_duplicates(), how="outer", on=keys,
                                                  validate="one_to_one", indicator="source_presence")
        compared["fold"] = fold
        tables.append(compared)
        result = dict(fold=fold, official_documents=len(first), vendor_rows=len(second))
        result.update({name: int(count) for name, count in compared.source_presence.value_counts().items()})
        counts.append(result)
    output = OUT / "source_comparison.csv"
    pd.concat(tables).sort_values(["fold", *keys]).to_csv(output, index=False)
    manifest = dict(folds=counts, carry_in_standard_documents=len(older),
                    inputs={path.name: digest(path) for path in (standard_path, older_path, provider_path)},
                    comparison_sha256=digest(output))
    (OUT / "source_comparison.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(counts).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
