"""Feature-set definitions.

Everything is built from qlib's own ``Alpha158DL`` / ``Alpha360DL`` expression
generators so the *baseline* feature set is bit-identical to the frozen baseline.
Layered, switchable knobs:

``base``        : ``alpha158`` | ``alpha360``
``vwap_sub``    : substitute ``$vwap`` everywhere (the shipped cn_data sample has
                  **no** ``vwap.day.bin`` -> ``$vwap`` is 100% NaN, so 31 of the
                  158 baseline features are dead columns).  Options:
                  ``hlc3`` -> ``($high+$low+$close)/3``, ``ohlc4`` -> 4-price mean.
``drop_dead``   : drop expressions that still reference ``$vwap`` (no-op unless
                  ``vwap_sub`` is None).
``extra``       : named extra blocks appended after the base set.

Extra blocks (all computable from OHLCV only; ``$amount`` is 100% NaN in this
dataset so turnover is proxied by ``$volume * $close``):

``liquidity``   : turnover level/trend + Amihud-style illiquidity
``range``       : high-low range statistics
``longmom``     : 120/250-day momentum & distance to 52-week high (Alpha158 stops at 60d)
"""

from __future__ import annotations

from qlib.contrib.data.loader import Alpha158DL, Alpha360DL

VWAP_SUBSTITUTIONS = {
    "hlc3": "($high+$low+$close)/3",
    "ohlc4": "($open+$high+$low+$close)/4",
    "hl2": "($high+$low)/2",
}

EXTRA_BLOCKS: dict[str, tuple[list[str], list[str]]] = {
    "liquidity": (
        [
            "Log($volume*$close+1)",
            "Log($volume*$close+1)/Mean(Log($volume*$close+1), 20) - 1",
            "Log($volume*$close+1)/Mean(Log($volume*$close+1), 60) - 1",
            "Std(Log($volume*$close+1), 20)",
            "Mean(Abs($close/Ref($close,1)-1)/($volume*$close+1e-12), 20)*1e8",
            "Mean($volume, 5)/(Mean($volume, 20)+1e-12) - 1",
        ],
        ["LIQ_LOGAMT", "LIQ_TREND20", "LIQ_TREND60", "LIQ_STD20", "LIQ_AMIHUD20", "LIQ_VOLRATIO"],
    ),
    "range": (
        [
            "Mean(($high-$low)/$close, 20)",
            "Mean(($high-$low)/$close, 60)",
            "Std(($high-$low)/$close, 20)",
            "Mean(($high-$low)/$close, 5)/(Mean(($high-$low)/$close, 60)+1e-12)",
        ],
        ["RANGE_MA20", "RANGE_MA60", "RANGE_STD20", "RANGE_RATIO"],
    ),
    "longmom": (
        [
            "Ref($close, 120)/$close - 1",
            "Ref($close, 250)/$close - 1",
            "Max($high, 250)/$close - 1",
            "Min($low, 250)/$close - 1",
            "Std($close, 120)/$close",
        ],
        ["MOM120", "MOM250", "HIGH250", "LOW250", "STD120"],
    ),
}


def _base_config(base: str):
    if base == "alpha158":
        return Alpha158DL.get_feature_config()
    if base == "alpha360":
        return Alpha360DL.get_feature_config()
    raise ValueError(f"unknown base feature set {base!r}")


def build_feature_config(spec: dict) -> tuple[list[str], list[str]]:
    """Return (expressions, names) for a feature-set spec dict."""
    base = spec.get("base", "alpha158")
    fields, names = _base_config(base)
    fields, names = list(fields), list(names)

    vwap_sub = spec.get("vwap_sub")
    if vwap_sub:
        if vwap_sub not in VWAP_SUBSTITUTIONS:
            raise ValueError(f"unknown vwap_sub {vwap_sub!r}; known={sorted(VWAP_SUBSTITUTIONS)}")
        repl = VWAP_SUBSTITUTIONS[vwap_sub]
        fields = [f.replace("$vwap", repl) for f in fields]
        for nm in names:
            if "$vwap" in nm:
                raise ValueError("unexpected $vwap in names")
    elif spec.get("drop_dead", False):
        keep = [i for i, f in enumerate(fields) if "$vwap" not in f]
        fields = [fields[i] for i in keep]
        names = [names[i] for i in keep]

    for blk in spec.get("extra", []) or []:
        if blk not in EXTRA_BLOCKS:
            raise ValueError(f"unknown extra block {blk!r}; known={sorted(EXTRA_BLOCKS)}")
        bf, bn = EXTRA_BLOCKS[blk]
        fields += list(bf)
        names += list(bn)

    if len(set(names)) != len(names):
        dup = [n for n in names if names.count(n) > 1]
        raise ValueError(f"duplicate feature names: {sorted(set(dup))}")
    return fields, names


def resolve_spec(feature_set: str, overrides: dict | None = None) -> dict:
    """Named presets used by the experiment configs."""
    presets = {
        # frozen baseline: qlib's stock Alpha158, incl. the 31 dead $vwap columns
        "alpha158": {"base": "alpha158"},
        "alpha158_dropdead": {"base": "alpha158", "drop_dead": True},
        "alpha158_hlc3": {"base": "alpha158", "vwap_sub": "hlc3"},
        "alpha158_ohlc4": {"base": "alpha158", "vwap_sub": "ohlc4"},
        "alpha158_hlc3_extra": {"base": "alpha158", "vwap_sub": "hlc3", "extra": ["liquidity", "range", "longmom"]},
        "alpha158_hlc3_liq": {"base": "alpha158", "vwap_sub": "hlc3", "extra": ["liquidity"]},
        "alpha360": {"base": "alpha360"},
    }
    if feature_set not in presets:
        raise KeyError(f"unknown feature_set {feature_set!r}; known={sorted(presets)}")
    spec = dict(presets[feature_set])
    if overrides:
        spec.update(overrides)
    return spec
