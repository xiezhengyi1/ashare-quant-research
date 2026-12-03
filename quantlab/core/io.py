"""Fast, dependency-light reader for the Qlib binary data format.

Why not use ``qlib.data.D``?
    ``D.features`` goes through Qlib's expression engine, which is correct but
    roughly two orders of magnitude slower for whole-panel loads.  The frozen
    core needs to load 5000 instruments x 25 years x ~8 fields many times, so we
    read the ``.bin`` files directly.

Binary format (confirmed from ``qlib/data/storage/file_storage.py``)
--------------------------------------------------------------------
Each ``<field>.<freq>.bin`` is::

    [ float32 start_index ][ float32 value_0 ][ float32 value_1 ] ...

where ``value_k`` belongs to global calendar index ``start_index + k``.  Hence
``len(array) - 1`` values, and ``array[1:]`` aligns with
``calendar[start_index:]``.  Missing observations are ``NaN`` -- which is
semantically meaningful: Qlib treats ``NaN`` ``$close`` as *suspended*.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

SENTINEL_DTYPE = "<f4"


def _read_bin(path: Path) -> Tuple[int, np.ndarray]:
    """Return ``(start_index, values)`` for one ``.bin`` file."""
    arr = np.fromfile(path, dtype=SENTINEL_DTYPE)
    if arr.size == 0:
        return 0, np.empty(0, dtype=np.float32)
    start = int(arr[0])
    return start, arr[1:]


@dataclass
class InstrumentSegments:
    """Instrument file contents: code -> list of (start_ts, end_ts) segments."""

    segments: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]]

    def codes(self) -> List[str]:
        return sorted(self.segments)

    def mask(self, calendar: pd.DatetimeIndex, codes: Sequence[str]) -> pd.DataFrame:
        """Boolean (date x code) membership mask, inclusive of both endpoints."""
        m = np.zeros((len(calendar), len(codes)), dtype=bool)
        pos = {c: i for i, c in enumerate(codes)}
        for code, segs in self.segments.items():
            j = pos.get(code)
            if j is None:
                continue
            for s, e in segs:
                lo = calendar.searchsorted(s, side="left")
                hi = calendar.searchsorted(e, side="right")
                if hi > lo:
                    m[lo:hi, j] = True
        return pd.DataFrame(m, index=calendar, columns=list(codes))


class Panel:
    """Lazy, thread-safe panel accessor over a Qlib provider directory."""

    def __init__(
        self,
        provider_uri: str | Path,
        freq: str = "day",
        max_workers: int = 16,
        volume_scale: float | None = None,
    ):
        self.root = Path(provider_uri)
        if not self.root.exists():
            raise FileNotFoundError(f"provider_uri does not exist: {self.root}")
        self.freq = freq
        self.max_workers = max_workers
        self._lock = threading.Lock()
        self._volume_scale = volume_scale
        self._volume_scale_cache: float | None = None

        cal_path = self.root / "calendars" / f"{freq}.txt"
        if not cal_path.exists():
            raise FileNotFoundError(f"missing calendar: {cal_path}")
        with open(cal_path, "r", encoding="utf-8") as fh:
            cal = [ln.strip() for ln in fh if ln.strip()]
        self._calendar = pd.DatetimeIndex(pd.to_datetime(cal))
        self._pos = {ts: i for i, ts in enumerate(self._calendar)}

        self._inst_cache: Dict[str, InstrumentSegments] = {}
        self._codes_cache: Dict[str, List[str]] = {}
        self._mem: Dict[Tuple[str, str], pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # calendar / instruments
    # ------------------------------------------------------------------
    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self._calendar

    def instruments(self, market: str = "all") -> InstrumentSegments:
        if market in self._inst_cache:
            return self._inst_cache[market]
        if market == "stocks":
            # Pseudo-market: every tradable A-share and nothing else.  The shipped
            # dataset mixes six index series into ``all.txt``; their ``factor`` is
            # a meaningless constant and their price is an index level, so a single
            # stray index can dominate any cross-sectional ranking.  Prefer this
            # over ``all`` for anything that ranks, neutralises or weights.
            base = self.instruments("all")
            from ..config import is_stock_code

            segs = {c: v for c, v in base.segments.items() if is_stock_code(c)}
            out = InstrumentSegments(segs)
            with self._lock:
                self._inst_cache[market] = out
            return out
        path = self.root / "instruments" / f"{market}.txt"
        if not path.exists():
            raise FileNotFoundError(f"missing instruments file: {path}")
        segs: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
        with open(path, "r", encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.strip().split("\t")
                if len(parts) < 3:
                    continue
                code, s, e = parts[0], pd.Timestamp(parts[1]), pd.Timestamp(parts[2])
                segs.setdefault(code, []).append((s, e))
        for k in segs:
            segs[k].sort()
        out = InstrumentSegments(segs)
        with self._lock:
            self._inst_cache[market] = out
        return out

    def codes(self, market: str = "all") -> List[str]:
        if market not in self._codes_cache:
            self._codes_cache[market] = self.instruments(market).codes()
        return self._codes_cache[market]

    def directory_of(self, code: str) -> Path:
        return self.root / "features" / code.lower()

    # ------------------------------------------------------------------
    # field loading
    # ------------------------------------------------------------------
    def _load_one(self, code: str, field: str) -> Tuple[int, np.ndarray]:
        path = self.directory_of(code) / f"{field.lower()}.{self.freq}.bin"
        if not path.exists():
            return -1, np.empty(0, dtype=np.float32)
        return _read_bin(path)

    def load(
        self,
        field: str,
        market: str = "all",
        codes: Sequence[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        *,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Return a (date x code) float32 frame of one field.

        Rows outside the requested window are dropped; absent observations
        stay ``NaN`` (never forward-filled -- see module docstring).
        """
        cache_key = (field, market, str(start), str(end), None if codes is None else len(codes))
        if use_cache and codes is None and cache_key in self._mem:
            return self._mem[cache_key]

        if codes is None:
            codes = self.codes(market)
        codes = list(codes)

        lo, hi = 0, len(self._calendar)
        if start is not None:
            lo = self._calendar.searchsorted(pd.Timestamp(start), side="left")
        if end is not None:
            hi = self._calendar.searchsorted(pd.Timestamp(end), side="right")
        n_rows = max(0, hi - lo)
        idx = self._calendar[lo:hi]

        out = np.full((n_rows, len(codes)), np.nan, dtype=np.float32)

        def work(jc: Tuple[int, str]) -> Tuple[int, int, np.ndarray]:
            j, c = jc
            s_idx, vals = self._load_one(c, field)
            return j, s_idx, vals

        jobs = list(enumerate(codes))
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for j, s_idx, vals in ex.map(work, jobs):
                if vals.size == 0 or s_idx < 0:
                    continue
                a_lo = max(lo, s_idx)
                a_hi = min(hi, s_idx + vals.size)
                if a_hi <= a_lo:
                    continue
                out[a_lo - lo : a_hi - lo, j] = vals[a_lo - s_idx : a_hi - s_idx]

        df = pd.DataFrame(out, index=idx, columns=codes)
        if use_cache and codes_is_all(codes, self.codes(market)):
            with self._lock:
                self._mem[cache_key] = df
        return df

    def load_many(
        self,
        fields: Iterable[str],
        market: str = "all",
        codes: Sequence[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        *,
        use_cache: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        return {
            f: self.load(f, market, codes, start, end, use_cache=use_cache) for f in fields
        }

    # ------------------------------------------------------------------
    # convenience
    # ------------------------------------------------------------------
    def raw_price(self, field: str = "close", **kw) -> pd.DataFrame:
        """Real (unadjusted) price: ``adj / factor``."""
        adj = self.load(field, **kw)
        fac = self.load("factor", market=kw.get("market", "all"), codes=list(adj.columns),
                        start=kw.get("start"), end=kw.get("end"))
        fac = fac.reindex_like(adj)
        with np.errstate(divide="ignore", invalid="ignore"):
            return adj / fac

    def amount(self, market: str = "all", codes=None, start=None, end=None) -> pd.DataFrame:
        """Real CNY turnover.

        Two different unit conventions exist across the dumps we use, so this is
        *not* simply ``close * volume``:

        * ``cn_data`` (legacy Qlib sample): ``volume`` is shares/factor, so
          ``close_adj * volume`` is already real turnover.
        * ``cn_data_v2`` (investment_data): ``volume`` is in **手 (lots of 100)**,
          i.e. ``volume = real_shares / (100 * factor)``, so
          ``close_adj * volume * 100`` is real turnover.

        Verified numerically on 2024-06-03: SH600000 ``close*volume*100`` =
        4.99e8 CNY against the dataset's own ``amount`` field (4.96e8) — 0.6%
        apart, the difference being VWAP vs close.  Getting this wrong by 100x
        makes the backtest's capacity cap bind 100x too early.
        """
        close = self.load("close", market, codes, start, end)
        vol = self.load("volume", market, codes, start, end)
        return close * vol * self.volume_scale()

    def volume_scale(self) -> float:
        """Multiplier ``k`` with ``close_adj * volume * k == real CNY turnover``.

        Auto-detected from the ``amount`` field when present (``amount`` is in
        thousands of CNY), otherwise defaults to 1.0.  Pass ``volume_scale`` to
        the constructor to override.
        """
        if self._volume_scale is not None:
            return float(self._volume_scale)
        if self._volume_scale_cache is not None:
            return self._volume_scale_cache
        k = 1.0
        try:
            codes = self.codes("all")[:32]
            start = self._calendar[max(0, len(self._calendar) - 400)]
            cl = self.load("close", codes=codes, start=start, use_cache=False)
            vo = self.load("volume", codes=codes, start=start, use_cache=False)
            try:
                am = self.load("amount", codes=codes, start=start, use_cache=False)
            except FileNotFoundError:
                am = None
            if am is not None:
                num = (am * 1000.0).to_numpy(dtype=np.float64)
                den = (cl * vo).to_numpy(dtype=np.float64)
                ok = np.isfinite(num) & np.isfinite(den) & (den > 0) & (num > 0)
                if ok.sum() >= 20:
                    ratios = num[ok] / den[ok]
                    med = float(np.median(ratios))
                    if med > 0:
                        k = float(10.0 ** np.round(np.log10(med)))
                        if not (1.0 <= k <= 10000.0):
                            k = 1.0
        except Exception:  # never let detection break data loading
            k = 1.0
        self._volume_scale_cache = k
        return k

    def available(self, market: str = "all") -> pd.DataFrame:
        """Boolean frame: the instrument has data on that date (not suspended)."""
        close = self.load("close", market=market)
        return close.notna()


def codes_is_all(codes: Sequence[str], all_codes: Sequence[str]) -> bool:
    return len(codes) == len(all_codes)


def read_qlib_bin_frame(provider_uri: str | Path, code: str, field: str, freq: str = "day"):
    """Single-instrument series with a proper DatetimeIndex (debug helper)."""
    root = Path(provider_uri)
    with open(root / "calendars" / f"{freq}.txt", "r", encoding="utf-8") as fh:
        cal = pd.DatetimeIndex(pd.to_datetime([ln.strip() for ln in fh if ln.strip()]))
    s_idx, vals = _read_bin(root / "features" / code.lower() / f"{field.lower()}.{freq}.bin")
    return pd.Series(vals, index=cal[s_idx : s_idx + vals.size], name=field)
