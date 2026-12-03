"""Purged walk-forward cross-validation.

For every test year Y:
    test   = [Y-01-01, Y-12-31]
    valid  = the ``valid_years`` before test_start
    train  = expanding from ``train_start`` (or a rolling window) up to valid_start

Purging: a label observed at *t* consumes prices up to ``t + delay + horizon``
(:func:`quantlab.alpha.labels.label_consumption_days`).  Every boundary is
therefore pulled back by ``purge_days`` trading days so no training/validation
label can peek into the following segment.  Early stopping uses the *validation*
segment only -- never the test segment.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class Fold:
    name: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str

    def as_dict(self) -> dict:
        return asdict(self)

    def mask(self, dates: pd.DatetimeIndex, which: str) -> np.ndarray:
        a, b = self.__getattribute__(f"{which}_start"), self.__getattribute__(f"{which}_end")
        return np.asarray((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)))


def make_folds(
    calendar: pd.DatetimeIndex,
    first_test_year: int,
    last_test_year: int,
    train_start: str = "2008-01-01",
    valid_years: float = 1.0,
    purge_days: int = 2,
    scheme: str = "expanding",
    rolling_years: float | None = None,
) -> list[Fold]:
    cal = pd.DatetimeIndex(calendar)
    folds: list[Fold] = []
    for year in range(int(first_test_year), int(last_test_year) + 1):
        test_start_ts = pd.Timestamp(f"{year}-01-01")
        test_end_ts = pd.Timestamp(f"{year}-12-31")
        if test_start_ts > cal[-1] or test_end_ts < cal[0]:
            continue
        test_start_ts = max(test_start_ts, cal[0])
        test_end_ts = min(test_end_ts, cal[-1])

        pos_test0 = int(cal.searchsorted(test_start_ts))
        valid_end_pos = pos_test0 - purge_days - 1
        valid_start_ts = test_start_ts - pd.DateOffset(days=int(round(365.25 * valid_years)))
        valid_start_pos = int(cal.searchsorted(valid_start_ts))
        if valid_start_pos < 0:
            valid_start_pos = 0
        train_end_pos = valid_start_pos - purge_days - 1

        if scheme == "expanding":
            train_start_pos = int(cal.searchsorted(pd.Timestamp(train_start)))
        elif scheme == "rolling":
            if rolling_years is None:
                raise ValueError("rolling scheme requires rolling_years")
            ts = cal[train_end_pos] - pd.DateOffset(days=int(round(365.25 * rolling_years)))
            train_start_pos = max(int(cal.searchsorted(ts)), int(cal.searchsorted(pd.Timestamp(train_start))))
        else:
            raise ValueError(f"unknown scheme {scheme!r}")

        if valid_end_pos < 0 or train_end_pos < 0 or train_end_pos < train_start_pos:
            continue
        folds.append(
            Fold(
                name=f"test{year}",
                train_start=str(cal[train_start_pos].date()),
                train_end=str(cal[train_end_pos].date()),
                valid_start=str(cal[valid_start_pos].date()),
                valid_end=str(cal[valid_end_pos].date()),
                test_start=str(cal[pos_test0].date()),
                test_end=str(cal[min(int(cal.searchsorted(test_end_ts, side="right")) - 1, len(cal) - 1)].date()),
            )
        )
    if not folds:
        raise RuntimeError("no folds generated -- check date ranges")
    return folds


def fold_diagnostics(folds: list[Fold]) -> pd.DataFrame:
    rows = []
    for f in folds:
        rows.append(
            {
                "fold": f.name,
                "train": f"{f.train_start}..{f.train_end}",
                "valid": f"{f.valid_start}..{f.valid_end}",
                "test": f"{f.test_start}..{f.test_end}",
            }
        )
    return pd.DataFrame(rows)


def assert_no_overlap(folds: list[Fold]) -> None:
    """Fail loudly if any segment ordering is broken (defence-in-depth)."""
    for f in folds:
        assert f.train_end < f.valid_start, f"{f.name}: train/valid overlap"
        assert f.valid_end < f.test_start, f"{f.name}: valid/test overlap"
