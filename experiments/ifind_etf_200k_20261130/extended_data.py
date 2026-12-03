"""Extend the ETF pool with archived Tencent history and iFinD recent bars."""

import json
from datetime import date

import pandas as pd

from .collect import OUT, fetch, parse


OLD = OUT.parent / "multiasset_etf_20261010"
START = date(2026, 10, 1)
END = date(2026, 11, 30)
GROUPS = {
    "510300.SH": "domestic equity", "510500.SH": "domestic equity",
    "159915.SZ": "domestic equity", "588000.SH": "domestic equity",
    "513100.SH": "US equity", "513500.SH": "US equity",
    "513030.SH": "European equity", "513080.SH": "European equity",
    "513520.SH": "Japanese equity", "513120.SH": "HK biotech",
    "518880.SH": "gold", "511010.SH": "Chinese government bonds",
}
MASTER = OUT / "extended_daily.csv"
HALTS = {("20250123", "513030.SH"), ("20250123", "513080.SH")}


def main():
    base = pd.read_csv(OUT / "ifind_daily.csv", dtype={"date": str})
    base["source"] = "iFinD"
    frames = [base]
    for code in sorted(GROUPS.keys() - set(base.code)):
        fetch(code, START, END)
        path = OUT / "raw" / f"{code}_{START}_{END}.json"
        recent = pd.DataFrame(parse(json.loads(path.read_text(encoding="utf-8")), code, START, END))
        ticker, exchange = code.split(".")
        old = pd.read_csv(OLD / f"tencent_{exchange}{ticker}_raw.csv")
        old.date = old.date.str.replace("-", "", regex=False)
        old["code"] = code
        old["volume"] = old.pop("volume_lots") * 100
        overlap = old.merge(recent, on="date", suffixes=("_old", "_new"))
        assert len(overlap) >= 2
        for field in ("open", "close"):
            assert overlap[f"{field}_old"].equals(overlap[f"{field}_new"]), (code, field, overlap)
        assert (overlap.volume_new.div(overlap.volume_old).sub(1).abs() < .001).all()
        old["source"] = "Tencent archive"
        recent["source"] = "iFinD"
        frames.extend([old.loc[old.date < recent.date.min(), list(base.columns)], recent])
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "code"])
    expected = pd.MultiIndex.from_product([base.date.unique(), GROUPS])
    observed = pd.MultiIndex.from_frame(panel[["date", "code"]])
    assert set(expected.difference(observed)) == HALTS and observed.difference(expected).empty
    assert observed.is_unique
    panel.to_csv(MASTER, index=False)
    print(f"{len(GROUPS)} ETFs, {panel.date.nunique()} sessions, {len(panel)} bars")


if __name__ == "__main__":
    main()
