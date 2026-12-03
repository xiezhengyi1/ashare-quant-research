"""Compare announcement keys only where both training sources were queried."""

import json
from pathlib import Path

import pandas as pd

from .stability import TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE


OUT = ARCHIVE.parent/"holdings_earnings_scope_v37"
COMMON_START = "2024-07-12"


def main():
    base = ARCHIVE.parent
    root = Path(__file__).resolve().parents[2]
    official_file = base/"earnings_events_v37/announcement_metadata.csv"
    sample_file = base/"earnings_events_v37/fixed_universe.csv"
    provider_file = base/"earnings_normalized_v37/provider_events_train.json"
    metadata = pd.read_csv(official_file)
    known = pd.read_csv(sample_file).dropna(subset=["org_id"])
    sample = set(known.code)
    provider = pd.DataFrame(json.loads(provider_file.read_text(encoding="utf-8")))
    provider["code"] = provider.code.str.upper().str.replace(".", "", regex=False)
    provider["kind"] = provider.kind.replace({"express":"flash"})
    assert metadata.disclosure_date.between(COMMON_START, TRAIN_END).all()
    assert set(metadata.code).issubset(sample)
    provider = provider.loc[provider.code.isin(sample) & provider.publication_date.between(COMMON_START, TRAIN_END)]

    keys = ["code", "disclosure_date", "kind"]
    a = metadata[keys].drop_duplicates()
    b = provider.rename(columns={"publication_date":"disclosure_date"})[keys].drop_duplicates()
    joined = a.merge(b, on=keys, how="outer", indicator="source_match", validate="one_to_one")
    joined = joined.sort_values(keys)
    table = OUT/"announcement_key_comparison.csv"
    joined.to_csv(table, index=False)
    counts = joined.source_match.value_counts()
    manifest = dict(publication_window=[COMMON_START, TRAIN_END], shared_query_universe=len(sample),
                    official_keys=len(a), normalized_provider_keys=len(b), matched=int(counts["both"]),
                    official_only=int(counts["left_only"]), provider_only=int(counts["right_only"]),
                    scope="Exact duplicate-free stock and publication date match within the same forecast/flash category.",
                    inputs={p.relative_to(root).as_posix():digest(p) for p in
                            (official_file, sample_file, provider_file, Path(__file__).resolve())},
                    output_sha256=digest(table))
    (OUT/"announcement_key_comparison.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({k:v for k,v in manifest.items() if k not in ("inputs", "output_sha256")})


if __name__ == "__main__":
    main()
