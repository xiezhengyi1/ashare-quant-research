"""Compare dated metadata keys within the first fold, without scoring returns."""

import json
from pathlib import Path

import pandas as pd

from .pm_collect_earliest_official_v38 import OUT as CATALOGUE
from .pm_earnings_panel_readiness_v38 import OUT, contemporaneous, weights
from .stability import FOLDS, digest
from .stability_new_listings_v12 import inputs


def main():
    root = Path(__file__).resolve().parents[2]
    official = CATALOGUE/"held_universe_metadata.csv"
    provider = OUT/"held_provider_candidates.csv"
    archive = pd.read_csv(official)
    start, end = FOLDS["2024H2"]
    archive = archive.loc[archive.signal_date.between(start,end) & archive.kind.isin(["forecast","flash"])
                          & ~archive.review_title].copy()
    archive["code"] = archive.code.str[2:]
    bars, _, _ = inputs("train")
    _, memberships = contemporaneous(weights(), bars, {})
    a = archive.loc[[row.code in memberships[row.signal_date] for row in archive.itertuples()]]
    b = pd.read_csv(provider,dtype={"code":str})
    b = b.loc[b.signal_date.between(start,end)].copy()
    b["kind"] = b.kind.replace({"express":"flash"})
    keys = ["code", "publication_date", "kind"]
    join = a[keys].drop_duplicates().merge(b[keys].drop_duplicates(),on=keys,how="outer",
                                          validate="one_to_one",indicator="source_presence")
    table = OUT/"earliest_fold_source_comparison.csv"
    join.sort_values(keys).to_csv(table,index=False)
    documents = OUT/"earliest_fold_official_documents.csv"
    a.sort_values(["publication_date", "code", "announcement_id"]).to_csv(documents,index=False)
    counts = join.source_presence.value_counts()
    results = dict(fold="2024H2", matched=int(counts["both"]), catalogue_only=int(counts["left_only"]),
                   provider_only=int(counts["right_only"]), catalogue_documents=len(a), provider_rows=len(b),
                   scope="Current ETF holdings by already disclosed publication date; matching by stock, publication date, type only.",
                   sources={p.relative_to(root).as_posix():digest(p) for p in (
                       official,provider,CATALOGUE/"manifest.json",OUT/"readiness_manifest.json",Path(__file__).resolve())},
                   table_sha256=digest(table), document_list_sha256=digest(documents))
    (OUT/"earliest_fold_source_comparison.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print({k:v for k,v in results.items() if k not in ("sources","table_sha256","document_list_sha256")},flush=True)


if __name__ == "__main__":
    main()
