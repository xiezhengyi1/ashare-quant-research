"""Data access + on-disk panel cache for alpha-lab.

All panels are ``pd.DataFrame`` with a ``(datetime, instrument)`` MultiIndex and
``float32`` values.  Everything here is point-in-time: a row at date *t* only ever
contains information available at the close of *t*.

Cache files live under ``experiments/alpha_lab/_cache/`` (inside alpha-lab's write
scope) and are keyed by (provider_uri, market, field-set, start, end).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import expy

RAW_FIELDS = ["$open", "$high", "$low", "$close", "$volume", "$vwap"]
RAW_NAMES = ["open", "high", "low", "close", "volume", "vwap"]

# qlib's cn_data sample carries no ``factor.day.bin`` -> prices are already
# adjusted, so multi-day close ratios are corporate-action clean.
HAS_FACTOR_PROBE = "factor"


# --------------------------------------------------------------------------- #
# calendar / universe
# --------------------------------------------------------------------------- #
def get_calendar(provider_uri: str | os.PathLike, start=None, end=None) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(pd.read_csv(Path(provider_uri) / "calendars" / "day.txt", header=None)[0])
    cal = pd.DatetimeIndex(pd.to_datetime(cal)).sort_values()
    if start is not None:
        cal = cal[cal >= pd.Timestamp(start)]
    if end is not None:
        cal = cal[cal <= pd.Timestamp(end)]
    return cal


def read_instrument_file(provider_uri: str | os.PathLike, market: str) -> pd.DataFrame:
    p = Path(provider_uri) / "instruments" / f"{market}.txt"
    df = pd.read_csv(p, sep="\t", header=None, names=["instrument", "start", "end"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


def membership_mask(
    provider_uri: str | os.PathLike,
    market: str,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Boolean date x instrument matrix: True where the stock is a member."""
    df = read_instrument_file(provider_uri, market)
    insts = sorted(df["instrument"].unique())
    mask = pd.DataFrame(False, index=calendar, columns=insts)
    for inst, s, e in df[["instrument", "start", "end"]].itertuples(index=False):
        lo = calendar.searchsorted(max(s, calendar[0]), side="left")
        hi = calendar.searchsorted(min(e, calendar[-1]), side="right")
        if hi > lo:
            mask.iloc[lo:hi, mask.columns.get_loc(inst)] = True
    return mask


def universe_instruments(
    provider_uri: str | os.PathLike,
    market: str,
    start=None,
    end=None,
) -> list[str]:
    df = read_instrument_file(provider_uri, market)
    if start is not None:
        df = df[df["end"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["start"] <= pd.Timestamp(end)]
    return sorted(df["instrument"].unique())


# --------------------------------------------------------------------------- #
# generic cache helpers
# --------------------------------------------------------------------------- #
def _hash_key(*parts) -> str:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]
    return h


def _cache_path(name: str) -> Path:
    expy.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return expy.CACHE_DIR / f"{name}.parquet"


def _read_cached(name: str, max_age_days: float | None = None) -> pd.DataFrame | None:
    p = _cache_path(name)
    if not p.exists():
        return None
    if max_age_days is not None:
        age = (pd.Timestamp.now() - pd.Timestamp(p.stat().st_mtime, unit="s")).total_seconds() / 86400
        if age > max_age_days:
            return None
    try:
        return pd.read_parquet(p)
    except Exception:
        return None


def _write_cached(name: str, df: pd.DataFrame) -> None:
    p = _cache_path(name)
    tmp = p.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    os.replace(tmp, p)


# --------------------------------------------------------------------------- #
# raw OHLCV panel
# --------------------------------------------------------------------------- #
def load_raw(
    provider_uri: str | os.PathLike,
    instruments: list[str],
    start: str,
    end: str,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Raw OHLCV panel: MultiIndex (datetime, instrument), columns open/high/low/close/volume/vwap."""
    uri = str(Path(provider_uri))
    name = "raw__" + _hash_key(uri, len(instruments), start, end, _hash_key(*instruments[:50]))
    if use_cache:
        c = _read_cached(name)
        if c is not None:
            return c
    expy.init_qlib(uri)
    from qlib.data import D

    df = D.features(instruments, RAW_FIELDS, start_time=start, end_time=end, freq="day")
    if df is None or df.empty:
        raise RuntimeError(f"no raw data for {uri} {start}..{end}")
    df.columns = RAW_NAMES
    df = df.astype("float32")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if use_cache:
        try:
            _write_cached(name, df)
        except Exception as exc:  # cache is best-effort
            print(f"[qdata] WARN could not write raw cache: {exc}")
    return df


# --------------------------------------------------------------------------- #
# Alpha158 / Alpha360 feature panels (qlib's own definitions -- no reimplementation)
# --------------------------------------------------------------------------- #
def feature_config(feature_set_or_spec: str | dict, overrides: dict | None = None):
    """Return (expressions, names) for a named preset or an explicit spec dict."""
    from . import featuresets

    spec = (
        featuresets.resolve_spec(feature_set_or_spec, overrides)
        if isinstance(feature_set_or_spec, str)
        else dict(feature_set_or_spec)
    )
    fields, names = featuresets.build_feature_config(spec)
    return fields, names


def load_features(
    provider_uri: str | os.PathLike,
    feature_set_or_spec: str | dict,
    market: str,
    start: str,
    end: str,
    overrides: dict | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Raw (un-normalised) feature panel for a feature-set preset or spec dict."""
    uri = str(Path(provider_uri))
    fields, names = feature_config(feature_set_or_spec, overrides)
    label = feature_set_or_spec if isinstance(feature_set_or_spec, str) else json.dumps(feature_set_or_spec, sort_keys=True)
    insts = universe_instruments(uri, market, start, end)
    name = "feat__" + _hash_key(uri, market, start, end, len(insts), label, len(fields))
    if use_cache:
        c = _read_cached(name)
        if c is not None and list(c.columns) == names:
            return c
    expy.init_qlib(uri)
    from qlib.data import D

    df = D.features(insts, fields, start_time=start, end_time=end, freq="day")
    if df is None or df.empty:
        raise RuntimeError(f"no features for {uri} {label} {start}..{end}")
    df.columns = names
    df = df.astype("float32")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if use_cache:
        try:
            _write_cached(name, df)
        except Exception as exc:
            print(f"[qdata] WARN could not write feature cache: {exc}")
    return df


# --------------------------------------------------------------------------- #
# benchmark
# --------------------------------------------------------------------------- #
def load_benchmark(
    provider_uri: str | os.PathLike,
    benchmark: str,
    start: str,
    end: str,
    use_cache: bool = True,
) -> pd.Series:
    """Benchmark index close series (name='close')."""
    uri = str(Path(provider_uri))
    name = "bench__" + _hash_key(uri, benchmark, start, end)
    if use_cache:
        c = _read_cached(name)
        if c is not None:
            return c["close"]
    expy.init_qlib(uri)
    from qlib.data import D

    df = D.features([benchmark], ["$close"], start_time=start, end_time=end, freq="day")
    if df is None or df.empty:
        raise RuntimeError(f"no benchmark data for {benchmark}")
    df.columns = ["close"]
    df.index = df.index.droplevel("instrument")
    if use_cache:
        try:
            _write_cached(name, df)
        except Exception:
            pass
    return df["close"]
