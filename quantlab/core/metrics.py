"""Performance and *significance* metrics.

The distinguishing feature of this module is that it does not stop at reporting
a Sharpe ratio.  With a few hundred configuration attempts, the best in-sample
Sharpe is a biased estimate of the true one, so we also compute:

* **Newey-West** adjusted t-statistics (autocorrelated daily returns violate the
  i.i.d. assumption behind the plain t-test);
* the **Probabilistic Sharpe Ratio** (Bailey & Lopez de Prado) -- the chance the
  true Sharpe exceeds a benchmark given skew/kurtosis and sample length;
* the **Deflated Sharpe Ratio**, which additionally penalises the number of
  independent trials actually run;
* **stationary bootstrap** confidence intervals (Politis & Romano) which preserve
  serial dependence instead of reshuffling i.i.d.

References
----------
Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio.
Politis, D. N., & Romano, J. P. (1994). The Stationary Bootstrap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


# --------------------------------------------------------------------------
# basic series statistics
# --------------------------------------------------------------------------

def to_returns(nav: pd.Series) -> pd.Series:
    return nav.pct_change().dropna()


def periods_per_year(index: pd.Index) -> float:
    """Infer the annualisation factor from a DatetimeIndex.

    Uses the **elapsed calendar span**, not the median gap between consecutive
    observations.  The median gap is 1 day for business-daily data (Mon-Thu),
    which would return 365.25 and inflate every annualised figure by ~50% --
    a mistake that turned a 22% annualised return into 35% during development.

    ``len(index) - 1`` intervals are assumed (one return per interval).
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return 243.0
    span_days = (index[-1] - index[0]).days
    if span_days <= 0:
        gaps = np.diff(index.values).astype("timedelta64[s]").astype(float)
        med = float(np.median(gaps))
        if med <= 0:
            return 243.0
        return 365.25 * 24 * 3600 / med
    years = span_days / 365.25
    return float((len(index) - 1) / years)


def ann_return(returns: pd.Series, ppy: float) -> float:
    r = returns.dropna()
    if len(r) == 0:
        return 0.0
    total = float(np.prod(1.0 + r.to_numpy()))
    if total <= 0:
        return -1.0
    return total ** (ppy / len(r)) - 1.0


def ann_vol(returns: pd.Series, ppy: float) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(ppy))


def sharpe(returns: pd.Series, ppy: float, rf: float = 0.0) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    excess = r - rf / ppy
    sd = float(excess.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(ppy))


def max_drawdown(nav: pd.Series) -> float:
    n = nav.dropna()
    if len(n) == 0:
        return 0.0
    peak = n.cummax()
    dd = n / peak - 1.0
    return float(dd.min())


def drawdown_series(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1.0


def calmar(returns: pd.Series, nav: pd.Series, ppy: float) -> float:
    mdd = abs(max_drawdown(nav))
    if mdd == 0:
        return 0.0
    return ann_return(returns, ppy) / mdd


def downside_deviation(returns: pd.Series, ppy: float, mar: float = 0.0) -> float:
    r = returns.dropna() - mar / ppy
    neg = r[r < 0]
    if len(neg) == 0:
        return 0.0
    return float(np.sqrt((neg**2).mean()) * np.sqrt(ppy))


def sortino(returns: pd.Series, ppy: float, mar: float = 0.0) -> float:
    dd = downside_deviation(returns, ppy, mar)
    if dd == 0:
        return 0.0
    return float((returns.dropna().mean() - mar / ppy) * ppy / dd)


# --------------------------------------------------------------------------
# signal quality
# --------------------------------------------------------------------------

def cross_sectional_ic(
    pred: pd.DataFrame,
    label: pd.DataFrame,
    *,
    method: str = "pearson",
    min_names: int = 10,
) -> pd.Series:
    """Per-date cross-sectional correlation between prediction and label."""
    p, l = pred.align(label, join="inner")
    mask = p.notna() & l.notna()

    def one(i: int) -> float:
        m = mask.iloc[i].to_numpy()
        if m.sum() < min_names:
            return np.nan
        a = p.iloc[i].to_numpy()[m]
        b = l.iloc[i].to_numpy()[m]
        if np.std(a) == 0 or np.std(b) == 0:
            return np.nan
        if method == "spearman":
            return float(stats.spearmanr(a, b).statistic)
        return float(np.corrcoef(a, b)[0, 1])

    vals = [one(i) for i in range(len(p))]
    return pd.Series(vals, index=p.index, name=f"ic_{method}")


def newey_west_tstat(x: Sequence[float] | pd.Series, lags: Optional[int] = None) -> float:
    """t-statistic of the mean with Newey-West HAC standard errors."""
    a = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(a)
    if n < 3:
        return 0.0
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    mu = a.mean()
    d = a - mu
    gamma0 = float(d @ d) / n
    s = gamma0
    for L in range(1, lags + 1):
        w = 1.0 - L / (lags + 1.0)
        g = float(d[L:] @ d[:-L]) / n
        s += 2.0 * w * g
    if s <= 0:
        return 0.0
    se = np.sqrt(s / n)
    return float(mu / se) if se > 0 else 0.0


def ic_summary(ic: pd.Series, ppy: Optional[float] = None) -> Dict[str, float]:
    a = ic.dropna()
    n = len(a)
    if n == 0:
        return dict(ic=0.0, ic_std=0.0, icir=0.0, ic_t_nw=0.0, ic_positive_rate=0.0, ic_n=0)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    icir = mean / sd if sd > 0 else 0.0
    return dict(
        ic=mean,
        ic_std=sd,
        icir=icir,
        ic_ann=icir * np.sqrt(ppy) if ppy else np.nan,
        ic_t_nw=newey_west_tstat(a),
        ic_positive_rate=float((a > 0).mean()),
        ic_n=n,
    )


# --------------------------------------------------------------------------
# Sharpe significance
# --------------------------------------------------------------------------

def _sr_moments(returns: pd.Series) -> tuple[float, float, float, int]:
    r = np.asarray(returns.dropna(), dtype=float)
    n = len(r)
    if n < 4:
        return 0.0, 0.0, 3.0, n
    sd = r.std(ddof=1)
    if sd == 0:
        return 0.0, 0.0, 3.0, n
    sr = r.mean() / sd                      # non-annualised, per-period
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))
    return sr, skew, kurt, n


def probabilistic_sharpe_ratio(
    returns: pd.Series, benchmark_sr: float = 0.0, ppy: float = 243.0
) -> float:
    """P(true SR > benchmark_sr) accounting for skew, kurtosis and length.

    ``benchmark_sr`` is expressed **annualised**; internally de-annualised.
    """
    sr, skew, kurt, n = _sr_moments(returns)
    if n < 4 or sr == 0.0:
        return float("nan")
    denom = 1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr**2
    if denom <= 0:
        return float("nan")
    z = (sr - benchmark_sr / np.sqrt(ppy)) * np.sqrt(n - 1) / np.sqrt(denom)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """E[max of ``n_trials`` i.i.d. Sharpe estimates] under the null (per-period)."""
    if n_trials <= 1:
        return 0.0
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(sr_std * ((1.0 - EULER_MASCHERONI) * a + EULER_MASCHERONI * b))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    *,
    sr_std_trials: Optional[float] = None,
    ppy: float = 243.0,
) -> Dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Parameters
    ----------
    returns : daily strategy returns
    n_trials : number of (effectively independent) configurations tried before
        selecting this one.  Understating this is the single easiest way to
        fool yourself, so it is a required argument.
    sr_std_trials : standard deviation of the *per-period* Sharpe ratios across
        trials.  If omitted, the null variance of the Sharpe estimator
        ``sqrt((1 + 0.5*sr^2)/T)`` is used, which is the common conservative
        fallback.

    Returns
    -------
    dict with ``sr`` (annualised), ``sr0`` (annualised benchmark), ``dsr``,
    ``psr_vs_zero`` and the inputs used.
    """
    sr, skew, kurt, n = _sr_moments(returns)
    if n < 4:
        return dict(sr=np.nan, sr_annual=np.nan, sr0_annual=np.nan, dsr=np.nan, n=n)

    if sr_std_trials is None:
        sr_std_trials = float(np.sqrt((1.0 + 0.5 * sr**2) / n))

    sr0 = expected_max_sharpe(int(n_trials), float(sr_std_trials))
    denom = 1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr**2
    if denom <= 0:
        dsr = float("nan")
    else:
        z = (sr - sr0) * np.sqrt(n - 1) / np.sqrt(denom)
        dsr = float(stats.norm.cdf(z))

    psr0 = probabilistic_sharpe_ratio(returns, 0.0, ppy)
    return dict(
        sr=sr,
        sr_annual=sr * np.sqrt(ppy),
        sr0_per_period=sr0,
        sr0_annual=sr0 * np.sqrt(ppy),
        sr_std_trials=float(sr_std_trials),
        dsr=dsr,
        psr_vs_zero=psr0,
        skew=skew,
        kurtosis=kurt,
        n=n,
        n_trials=int(n_trials),
    )


# --------------------------------------------------------------------------
# stationary bootstrap
# --------------------------------------------------------------------------

def stationary_bootstrap_indices(n: int, rng: np.random.Generator, mean_block: float = 20.0) -> np.ndarray:
    """Politis-Romano stationary bootstrap index sequence."""
    p = 1.0 / max(2.0, mean_block)
    out = np.empty(n, dtype=np.int64)
    i = int(rng.integers(0, n))
    for k in range(n):
        out[k] = i
        if rng.random() < p:
            i = int(rng.integers(0, n))
        else:
            i = (i + 1) % n
    return out


def stationary_bootstrap_ci(
    returns: pd.Series,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_boot: int = 10000,
    mean_block: float = 20.0,
    alpha: float = 0.05,
    seed: int = 20260930,
) -> Dict[str, float]:
    """Bootstrap CI for an arbitrary statistic of a return series."""
    r = np.asarray(returns.dropna(), dtype=float)
    n = len(r)
    if n < 30:
        return dict(stat=np.nan, lo=np.nan, hi=np.nan, n_boot=0)
    rng = np.random.default_rng(seed)
    stats_out = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, rng, mean_block)
        stats_out[b] = stat_fn(r[idx])
    return dict(
        stat=float(stat_fn(r)),
        lo=float(np.quantile(stats_out, alpha / 2)),
        hi=float(np.quantile(stats_out, 1 - alpha / 2)),
        mean=float(stats_out.mean()),
        n_boot=int(n_boot),
    )


# --------------------------------------------------------------------------
# aggregate reporting
# --------------------------------------------------------------------------

@dataclass
class PerformanceReport:
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    win_rate: float
    n_days: int
    total_return: float
    avg_daily_turnover: float
    total_cost_ratio: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def performance_report(
    returns: pd.Series,
    nav: pd.Series,
    *,
    turnover: Optional[pd.Series] = None,
    cost: Optional[pd.Series] = None,
    rf: float = 0.0,
) -> PerformanceReport:
    r = returns.dropna()
    ppy = periods_per_year(r.index)
    total_cost = float(cost.sum()) if cost is not None and len(cost) else 0.0
    return PerformanceReport(
        ann_return=ann_return(r, ppy),
        ann_vol=ann_vol(r, ppy),
        sharpe=sharpe(r, ppy, rf),
        sortino=sortino(r, ppy, rf),
        max_drawdown=max_drawdown(nav),
        calmar=calmar(r, nav, ppy),
        win_rate=float((r > 0).mean()) if len(r) else 0.0,
        n_days=len(r),
        total_return=float(nav.iloc[-1] / nav.iloc[0] - 1.0) if len(nav) > 1 else 0.0,
        avg_daily_turnover=float(turnover.mean()) if turnover is not None and len(turnover) else 0.0,
        total_cost_ratio=total_cost,
    )


def excess_statistics(
    strategy_returns: pd.Series, benchmark_returns: pd.Series, rf: float = 0.0
) -> Dict[str, float]:
    """Active-return statistics.  Inputs are aligned on their common index."""
    s, b = strategy_returns.align(benchmark_returns, join="inner")
    active = (s - b).dropna()
    if len(active) < 2:
        return dict(excess_ann_return=np.nan, tracking_error=np.nan, information_ratio=np.nan)
    ppy = periods_per_year(active.index)
    te = float(active.std(ddof=1) * np.sqrt(ppy))
    return dict(
        excess_ann_return=ann_return(active, ppy),
        excess_ann_return_arith=float(active.mean() * ppy),
        tracking_error=te,
        information_ratio=float(active.mean() * ppy / te) if te > 0 else np.nan,
        excess_t_nw=newey_west_tstat(active),
        beta=float(np.cov(s.dropna(), b.dropna())[0, 1] / np.var(b.dropna(), ddof=1))
        if len(b.dropna()) > 2 and np.var(b.dropna(), ddof=1) > 0
        else np.nan,
    )


def yearly_breakdown(
    strategy_returns: pd.Series, benchmark_returns: Optional[pd.Series] = None
) -> pd.DataFrame:
    s = strategy_returns.dropna()
    rows = []
    for year, grp in s.groupby(s.index.year):
        ppy = periods_per_year(grp.index)
        row = {
            "year": int(year),
            "days": len(grp),
            "return": ann_return(grp, ppy),
            "vol": ann_vol(grp, ppy),
            "sharpe": sharpe(grp, ppy),
            "max_dd": max_drawdown((1 + grp).cumprod()),
        }
        if benchmark_returns is not None:
            bg = benchmark_returns.reindex(grp.index).dropna()
            if len(bg):
                row["benchmark_return"] = ann_return(bg, ppy)
                row["excess_return"] = row["return"] - row["benchmark_return"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("year") if rows else pd.DataFrame()
