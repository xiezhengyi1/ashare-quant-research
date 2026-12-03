"""Archive U.S. closing index levels in separate training and validation partitions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .stability import TRAIN_END, VALIDATION
from .stability_v2_data import ROOT


OUT = ROOT / "overseas_close_v19"
SERIES = {"SP500": "SPX.GI", "NASDAQ100": "NDX.GI", "NASDAQSOX": "SOX.GI", "VIXCLS": "VIX.GI"}
GRAPH = "https://fred.stlouisfed.org/graph/fredgraph.csv"
TRAIN_SPAN = ("2024-01-01", TRAIN_END)


def checked_csv(content, name, span):
    raw = pd.read_csv(BytesIO(content), parse_dates=["observation_date"], index_col="observation_date")
    assert list(raw) == [name] and raw.index.is_unique and raw.index.is_monotonic_increasing
    assert raw.index.to_series().between(*span).all()
    values = raw[name].dropna()
    assert values.gt(0).all() and len(values) > 200
    return values


def fetch(name, span, folder):
    entry = folder / f"{name}.csv"
    if entry.exists():
        return checked_csv(entry.read_bytes(), name, span)
    query = urlencode({"id": name, "cosd": span[0], "coed": span[1]})
    with urlopen(f"{GRAPH}?{query}", timeout=30) as response:
        content = response.read()
    parsed = checked_csv(content, name, span)
    entry.write_bytes(content)
    return parsed


def reconcile(panel):
    answer = json.loads((OUT / "training_ifind_close_probe.json").read_text(encoding="utf-8"))["data"]["answer"]
    external = {code: name for name, code in SERIES.items()}
    rows = []
    for line in answer.splitlines():
        code, _, day, level = line.strip("|").split("|")
        if code in external:
            stamp = pd.to_datetime(day, format="%Y%m%d")
            fred = panel.at[stamp, external[code]]
            rows.append(dict(date=stamp, code=code, ifind_close=float(level), fred_close=fred,
                             difference=fred-float(level)))
    checks = pd.DataFrame(rows)
    assert len(checks) == 12 and not checks.duplicated(["date", "code"]).any()
    assert checks.difference.abs().le(.005).all()
    checks.to_csv(OUT / "training_close_reconciliation.csv", index=False)


def collect(stage):
    if stage == "validation":
        from .stability_overseas_v19 import read_lock
        read_lock()
    span = TRAIN_SPAN if stage == "train" else VALIDATION
    folder = OUT / f"raw_{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(fetch, name, span, folder) for name in SERIES]
    tables = pd.concat([f.result() for f in results], axis=1, sort=True)
    equity_prices = tables[["SP500", "NASDAQ100", "NASDAQSOX"]]
    linked = equity_prices.dropna()
    assert equity_prices.notna().any(axis=1).sum() - len(linked) <= 3
    common = tables.dropna()
    assert len(linked) - len(common) <= 3
    tables.loc[~tables.index.isin(common.index)].to_csv(OUT / f"{stage}_unmatched_index_sessions.csv")
    if stage == "train":
        reconcile(common)
    common.to_csv(OUT / f"{stage}_external_close.csv")
    print(f"{stage}: {len(common)} common U.S. sessions, {common.index[0].date()} to {common.index[-1].date()}")


def load(stage):
    span = TRAIN_SPAN if stage == "train" else VALIDATION
    frame = pd.read_csv(OUT / f"{stage}_external_close.csv",
                        parse_dates=["observation_date"], index_col="observation_date")
    assert list(frame) == list(SERIES) and frame.index.is_monotonic_increasing and frame.index.is_unique
    assert frame.index.to_series().between(*span).all() and np.isfinite(frame.to_numpy()).all()
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validation"))
    collect(parser.parse_args().stage)
