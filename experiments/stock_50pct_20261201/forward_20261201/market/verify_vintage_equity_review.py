"""Compare current and first sealed source inputs across the entire CSI 800."""
import csv
import hashlib
import json

from collect_20261201 import DAY, HERE
from recover_first_vintage import BARS_SHA, MANIFEST_SHA


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["code"]: row for row in csv.DictReader(handle)}


def main():
    vintage = HERE / "vintages" / BARS_SHA
    bars = f"bars_{DAY}.csv"
    manifest = f"manifest_{DAY}.json"
    membership = f"membership_{DAY}.csv"
    assert sha(vintage / bars) == BARS_SHA
    assert sha(vintage / manifest) == MANIFEST_SHA
    assert sha(vintage / membership) == sha(HERE / membership)
    sealed = json.loads((vintage / manifest).read_bytes())
    assert all(sha(HERE / file) == expected_hash for file, expected_hash in sealed["source_sha256"].items())
    members = rows(HERE / membership)
    first, revised = rows(vintage / bars), rows(HERE / bars)
    scope = {}
    for code in members:
        changes = [field for field in first[code] if first[code][field] != revised[code][field]]
        if changes:
            scope[code] = changes
    assert all(fields == ["source"] for fields in scope.values())
    receipt = {
        "date": DAY,
        "first_bars_sha256": BARS_SHA,
        "first_manifest_sha256": MANIFEST_SHA,
        "revised_bars_sha256": sha(HERE / bars),
        "revised_manifest_sha256": sha(HERE / manifest),
        "unchanged_membership_sha256": sha(HERE / membership),
        "members_compared": len(members),
        "member_rows_with_identical_fields_including_source": len(members) - len(scope),
        "member_rows_with_source_provenance_only_changed": scope,
        "removed_rows": sorted(first.keys() - revised.keys()),
        "changed_nonmember_status": {code: revised[code]["status"] for code in revised.keys() - members.keys()
                                     if first[code]["status"] != revised[code]["status"]},
    }
    evidence = HERE / f"vintage_comparison_{DAY}.json"
    evidence.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(evidence)
    print(sha(evidence))


if __name__ == "__main__":
    main()
