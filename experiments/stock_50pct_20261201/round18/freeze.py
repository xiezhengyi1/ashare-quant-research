"""Bind the expanded universe to the already-trained, unchanged strategy."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old = BASE / "round17/train/lock.json"
    engine = BASE / "round17/engine.py"
    fit = json.loads(old.read_bytes())
    design = json.loads((HERE / "design.json").read_bytes())
    assert fit["selected"] == design["primary"]
    assert [fit["fit_year"], fit["gate_year"]] == design["fit"]
    assert digest(engine) == fit["sha256"]["round17/engine.py"]
    files = [old, engine, HERE / "design.json", HERE / "PROTOCOL.md", HERE / "replay.py"]
    lock = {p.relative_to(BASE).as_posix(): digest(p) for p in files}
    with (HERE / "rule_lock.json").open("x", encoding="utf-8") as output:
        json.dump(lock, output, indent=2)


if __name__ == "__main__":
    main()
