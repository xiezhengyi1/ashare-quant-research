"""Reproduce the first signal against archived and standardized market evidence."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..account import ledger
from ..signals import build

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DAY = str(build.FIRST.date())
FILES = {
    "manifest_sha256": f"manifest_{DAY}.json",
    "bars_sha256": f"bars_{DAY}.csv",
    "membership_sha256": f"membership_{DAY}.csv",
}


def reproduce(source, output, expected):
    status = build.build(build.FIRST, source, output)
    assert status["status"] == "ready"
    for name, data in expected.items():
        assert (output / name).read_bytes() == data, name
    return status


def check(final_market, original_market):
    signal = ROOT / "signals" / DAY
    live = ROOT / "account/live"
    intent_path = live / "intents" / f"{DAY}.json"
    intent = ledger.read(intent_path)
    assert intent["signal_date"] == DAY and intent["signal_index"] == 0 and intent["rotate"]
    assert intent["genesis_sha256"] == build.digest(live / "genesis.json")
    assert intent["signal_builder_sha256"] == build.digest(Path(build.__file__))
    table, eligible = ledger.parse_signals(intent["signals"], DAY)
    assert intent["eligible_count"] == len(eligible) and intent["ranking_rows"] == len(table)
    sealed = {name: ledger.thaw(artifact) for name, artifact in intent["signals"].items()}
    for name, data in sealed.items():
        assert (signal / name).read_bytes() == data, name
    status = json.loads(sealed["status.json"])
    published = {name: (signal / name).read_bytes() for name in status["outputs"]}
    for name, data in published.items():
        assert ledger.digest(data) == status["outputs"][name], name
    original_hashes = status["forward_sources"][DAY]
    archived = {}
    recovered = {}

    with TemporaryDirectory(dir=HERE) as temporary:
        scratch = Path(temporary)
        final_source = scratch / "standardized_market"
        orig_source = scratch / "sealed_market"
        final_source.mkdir()
        orig_source.mkdir()
        for key, name in FILES.items():
            standardized = (final_market / name).read_bytes()
            archived[f"standardized_market/{name}"] = standardized
            (final_source / name).write_bytes(standardized)
            candidates = [final_market / name]
            if original_market:
                candidates.insert(0, original_market / name)
            copies = [path.read_bytes() for path in candidates if path.is_file()]
            match = next((data for data in copies if ledger.digest(data) == original_hashes[key]), None)
            recovered[name] = match is not None
            if match is not None:
                archived[f"sealed_market/{name}"] = match
                (orig_source / name).write_bytes(match)
        final_status = reproduce(final_source, scratch / "out-standardized", published)
        sealed_metadata = {key: value for key, value in status.items() if key != "forward_sources"}
        final_metadata = {key: value for key, value in final_status.items() if key != "forward_sources"}
        assert sealed_metadata == final_metadata
        if all(recovered.values()):
            reproduce(orig_source, scratch / "out-sealed", published | {"status.json": sealed["status.json"]})
        archived["standardized_status.json"] = (scratch / "out-standardized/status.json").read_bytes()

    rows = {name: sum(1 for _ in csv.DictReader(StringIO(data.decode())))
            for name, data in published.items()}
    archived["sealed_status.json"] = sealed["status.json"]
    receipt = {
        "signal_date": DAY,
        "sealed_intent": {"sha256": build.digest(intent_path), "sealed_at": intent["sealed_at"],
                          "execute": intent["execute"], "genesis_sha256": intent["genesis_sha256"]},
        "sealed_provenance": original_hashes,
        "standardized_provenance": final_status["forward_sources"][DAY],
        "sealed_source_archived": recovered,
        "sealed_source_replay": "byte_identical" if all(recovered.values()) else "source_bytes_missing",
        "standardized_signal_replay": "ranking_eligibility_candidates_and_graph_byte_identical",
        "sealed_intent_and_published_signals": "bundled_status_ranking_and_eligibility_byte_identical",
        "status_difference": "forward_sources only" if status != final_status else "none",
        "signal_output_rows": rows,
        "signal_output_sha256": status["outputs"],
        "historical_panel_sha256": status["history_panel_sha256"],
        "signal_builder_sha256": status["signal_builder_sha256"],
        "archived_sha256": {name: ledger.digest(data) for name, data in archived.items()},
    }
    return receipt, archived


def archive(receipt, payload):
    path = HERE / "archive" / receipt["standardized_provenance"]["manifest_sha256"][:16]
    payload["receipt.json"] = ledger.encoded(receipt)
    if path.exists():
        for name, data in payload.items():
            assert (path / name).read_bytes() == data, name
        return path

    path.mkdir(parents=True, exist_ok=False)
    for name, data in payload.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-dir", type=Path, default=ROOT / "market")
    parser.add_argument("--sealed-market-dir", type=Path)
    args = parser.parse_args()
    receipt, files = check(args.market_dir, args.sealed_market_dir)
    print(archive(receipt, files) / "receipt.json")


if __name__ == "__main__":
    main()
