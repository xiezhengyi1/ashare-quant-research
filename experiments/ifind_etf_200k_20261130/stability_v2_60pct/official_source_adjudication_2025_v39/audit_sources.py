"""Verify saved queries, dated issuer identity, and all original-document hashes."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.ifind_etf_200k_20261130.pm_collect_earnings_v37 import day_of


OUT = Path(__file__).resolve().parent
CATALOGUE = OUT.parent/"official_catalogue_2025_v39"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = pd.read_csv(CATALOGUE/"source_comparison.csv", dtype=str)
    expected = original.loc[original.source_presence.eq("right_only")].sort_values(
        ["publication_date", "code", "kind"], kind="stable").reset_index(drop=True)
    fixed = pd.read_csv(OUT/"fixed_differences.csv", dtype=str)
    pd.testing.assert_frame_equal(fixed, expected)
    assert len(fixed) == 37
    queries = json.loads((OUT/"query_all.json").read_text(encoding="utf-8"))
    assert len(queries) == 35 and all(x["query_status"] == "complete" for x in queries)
    pairs = set(fixed[["publication_date", "code"]].itertuples(index=False, name=None))
    assert pairs == {(q["publication_date"], q["code"]) for q in queries}
    orgs = {x["code"]: x["org_id"] for x in json.loads((OUT/"org_resolution.json").read_text(encoding="utf-8"))}
    page_hashes = {}
    for q in queries:
        notices = []
        for n in range(1, q["pages"]+1):
            path = OUT/"query_pages"/f'{q["code"]}_{q["publication_date"]}_{n:03d}.json'
            saved = json.loads(path.read_text(encoding="utf-8"))
            request, response = saved["request"], saved["response"]
            assert request["stock"] == f'{q["code"]},{orgs[q["code"]]}'
            assert request["seDate"] == f'{q["publication_date"]}~{q["publication_date"]}'
            for item in response["announcements"] or []:
                assert item["secCode"] == q["code"] and day_of(item) == q["publication_date"]
                notices.append(item["announcementId"])
            page_hashes[path.name] = sha(path)
        assert len(notices) == q["announcements"] and notices == q["announcement_ids"]
    manifest = json.loads((OUT/"all37_manifest.json").read_text(encoding="utf-8"))
    assert sha(OUT/"all37_adjudication.csv") == manifest["output_sha256"]
    rows = pd.read_csv(OUT/"all37_adjudication.csv", dtype=str)
    assert len(rows) == len(fixed) == 37
    assert set(rows[["code", "publication_date", "vendor_kind"]].itertuples(index=False, name=None)) == \
           set(fixed[["code", "publication_date", "kind"]].itertuples(index=False, name=None))
    documents = {}
    for row in rows.itertuples():
        ids, urls, hashes = row.pdf_ids.split(";"), row.official_urls.split(";"), row.pdf_sha256.split(";")
        assert len(ids) == len(urls) == len(hashes)
        for ident, url, expected_hash in zip(ids, urls, hashes):
            assert f"/{row.publication_date}/" in url and ident in url
            path = OUT/"official_documents"/f"{ident}.pdf"
            assert sha(path) == expected_hash
            documents[ident] = expected_hash
    result = dict(differences=37, company_days=len(queries), complete_company_days=len(queries),
                  companies=len(orgs), raw_query_pages=len(page_hashes),
                  categories=rows.category.value_counts().to_dict(),
                  adjudicated_pdf_count=len(documents), pdf_hashes=documents, query_page_hashes=page_hashes,
                  source_comparison_sha256=sha(CATALOGUE/"source_comparison.csv"),
                  fixed_differences_sha256=sha(OUT/"fixed_differences.csv"),
                  adjudication_sha256=sha(OUT/"all37_adjudication.csv"),
                  note="Categories describe source content; parent does not imply independently usable direction or formal flash type.")
    (OUT/"source_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("pdf_hashes", "query_page_hashes")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
