"""Purged, embargoed walk-forward cross-validation.

Why this module exists
----------------------
A naive ``train / valid / test`` split leaks information in two ways:

1. **Label overlap.**  A sample at date ``t`` with a ``h``-day forward label is
   not known until ``t + h``.  If training ends at ``T`` and validation starts at
   ``T + 1``, the last ``h`` training labels were produced by returns that occur
   inside the validation window.
2. **Serial correlation.**  Features are rolling windows, so samples adjacent in
   time carry overlapping information even without label overlap.

Both are handled here by a **purge** (``label_horizon``) plus an **embargo**
(``embargo_days``) gap on every boundary.  Nothing in this project may build a
train/test split by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """One walk-forward split expressed as *positions* into the calendar."""

    index: int
    train: slice
    valid: slice
    test: slice
    mode: str
    purge: int

    def describe(self, calendar: pd.DatetimeIndex) -> str:
        def rng(s: slice) -> str:
            if s.stop - s.start <= 0:
                return "empty"
            return f"{calendar[s.start].date()}..{calendar[s.stop - 1].date()}"

        return (
            f"fold {self.index} [{self.mode}] purge={self.purge}d "
            f"train={rng(self.train)} valid={rng(self.valid)} test={rng(self.test)}"
        )

    def train_dates(self, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return calendar[self.train]

    def valid_dates(self, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return calendar[self.valid]

    def test_dates(self, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return calendar[self.test]


def _pos(calendar: pd.DatetimeIndex, ts) -> int:
    return int(calendar.searchsorted(pd.Timestamp(ts), side="left"))


def make_folds(
    calendar: pd.DatetimeIndex,
    *,
    test_start,
    test_end,
    train_span: int = 1500,
    valid_span: int = 250,
    test_span: int = 250,
    step: Optional[int] = None,
    embargo_days: int = 5,
    label_horizon: int = 1,
    mode: str = "expanding",
    min_train: int = 500,
) -> List[Fold]:
    """Build purged, embargoed walk-forward folds.

    Parameters
    ----------
    calendar : DatetimeIndex
        Full trading calendar (sorted, unique).
    test_start, test_end : date-like
        The out-of-sample span to be covered by consecutive test windows.
    train_span : int
        Number of trading days in the training window (``rolling`` mode only;
        ignored when ``mode='expanding'``).
    valid_span, test_span : int
        Length in trading days of each validation / test window.
    step : int, optional
        Advance between consecutive folds.  Defaults to ``test_span`` (no
        overlap between test windows).
    embargo_days : int
        Extra gap, in trading days, inserted on each boundary.
    label_horizon : int
        Forward horizon of the label, in trading days.  Purged at boundaries.
    mode : {"expanding", "rolling"}
    min_train : int
        Skip folds whose training window is shorter than this.

    Notes
    -----
    The purge applied at a boundary is ``label_horizon + embargo_days``, so the
    *effective* gap is never smaller than the label horizon.  Test windows tile
    the requested span; the final partial window is dropped unless it is at
    least half of ``test_span``.
    """
    if mode not in ("expanding", "rolling"):
        raise ValueError(f"unknown mode: {mode}")
    if step is None:
        step = test_span

    n = len(calendar)
    purge = int(label_horizon) + int(embargo_days)
    t0 = _pos(calendar, test_start)
    t1 = _pos(calendar, test_end)
    if t1 <= t0:
        t1 = min(n, t0 + test_span)

    folds: List[Fold] = []
    idx = 0
    cur = t0
    while cur < t1:
        te = min(cur + test_span, t1)
        if te - cur < max(1, test_span // 2) and folds:
            break

        valid_end = cur - purge                  # exclusive
        valid_start = valid_end - valid_span
        train_end = valid_start - purge          # exclusive
        if mode == "expanding":
            train_start = 0
        else:
            train_start = train_end - train_span

        if train_end - train_start < min_train or valid_end - valid_start < 10:
            cur += step
            continue

        folds.append(
            Fold(
                index=idx,
                train=slice(max(0, train_start), max(0, train_end)),
                valid=slice(max(0, valid_start), max(0, valid_end)),
                test=slice(cur, te),
                mode=mode,
                purge=purge,
            )
        )
        idx += 1
        cur += step

    return folds


def assert_no_leakage(fold: Fold, label_horizon: int, embargo_days: int) -> None:
    """Raise if a fold can leak: used by the unit tests and by the auditor."""
    need = label_horizon + embargo_days
    gap_tv = fold.valid.start - fold.train.stop
    gap_vt = fold.test.start - fold.valid.stop
    assert gap_tv >= need, f"train/valid gap {gap_tv} < required {need}"
    assert gap_vt >= need, f"valid/test gap {gap_vt} < required {need}"
    assert fold.train.stop > fold.train.start, "empty train window"
    assert fold.valid.stop > fold.valid.start, "empty valid window"
    assert fold.test.stop > fold.test.start, "empty test window"
    assert fold.train.stop <= fold.valid.start <= fold.test.start, "fold order violated"


def label_end_position(positions: Sequence[int], horizon: int, n: int) -> np.ndarray:
    """Last calendar position touched by each sample's forward label."""
    return np.minimum(np.asarray(positions, dtype=np.int64) + int(horizon), n - 1)


def date_slice_positions(calendar: pd.DatetimeIndex, s: slice) -> np.ndarray:
    return np.arange(s.start, s.stop, dtype=np.int64)
