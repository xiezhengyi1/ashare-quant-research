"""Signal + portfolio metrics, including Deflated Sharpe Ratio.

IC conventions follow qlib's ``SigAnaRecord`` so numbers are directly comparable
with the frozen baseline (ICIR = mean(daily IC)/std(daily IC), NOT annualised).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------- #
# signal metrics
# --------------------------------------------------------------------------- #
def daily_ic(pred: pd.Series, label: pd.Series, method: str = "pearson", min_n: int = 5) -> pd.Series:
    df = pd.concat([pred.rename("p"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype="float64")
    g = df.groupby(level=0, sort=True)
    if method == "spearman":
        out = g.apply(lambda x: x["p"].corr(x["y"], method="spearman") if len(x) >= min_n else np.nan)
    else:
        out = g.apply(lambda x: x["p"].corr(x["y"]) if len(x) >= min_n else np.nan)
    out.index.name = "datetime"
    return out.dropna()


def signal_metrics(pred: pd.Series, label: pd.Series) -> dict:
    ic = daily_ic(pred, label, "pearson")
    ric = daily_ic(pred, label, "spearman")
    out = {
        "ic": float(ic.mean()) if len(ic) else float("nan"),
        "ic_std": float(ic.std()) if len(ic) else float("nan"),
        "icir": float(ic.mean() / ic.std()) if len(ic) > 1 and ic.std() > 0 else float("nan"),
        "rank_ic": float(ric.mean()) if len(ric) else float("nan"),
        "rank_ic_std": float(ric.std()) if len(ric) else float("nan"),
        "rank_icir": float(ric.mean() / ric.std()) if len(ric) > 1 and ric.std() > 0 else float("nan"),
        "ic_days": int(len(ic)),
        "n_samples": int(pd.concat([pred, label], axis=1).dropna().shape[0]),
        "ic_positive_ratio": float((ic > 0).mean()) if len(ic) else float("nan"),
    }
    out["icir_annual"] = out["icir"] * math.sqrt(252) if np.isfinite(out["icir"]) else float("nan")
    out["rank_icir_annual"] = out["rank_icir"] * math.sqrt(252) if np.isfinite(out["rank_icir"]) else float("nan")
    # t-stat of the mean IC (Newey-West free, consistent with ICIR definition)
    if len(ic) > 1 and ic.std() > 0:
        out["ic_tstat"] = float(ic.mean() / (ic.std() / math.sqrt(len(ic))))
    else:
        out["ic_tstat"] = float("nan")
    return out


# --------------------------------------------------------------------------- #
# portfolio metrics from a qlib backtest report
# --------------------------------------------------------------------------- #
def portfolio_metrics_from_report(report: pd.DataFrame) -> dict:
    """Metrics derived from the qlib ``report_normal_1day`` frame.

    Mirrors ``qlib.workflow.record_temp.PortAnaRecord``:
      * strategy numbers come from risk_analysis(report['return'])
      * benchmark numbers from risk_analysis(report['bench'])
      * with-cost excess from risk_analysis(return - bench - cost)
      * without-cost excess from risk_analysis(return - bench)
    """
    from qlib.contrib.evaluate import risk_analysis

    ret = report["return"]
    bench = report["bench"]
    cost = report["cost"]
    strat = risk_analysis(ret, freq="day")
    bmk = risk_analysis(bench, freq="day")
    ex_c = risk_analysis(ret - bench - cost, freq="day")
    ex_nc = risk_analysis(ret - bench, freq="day")

    def pick(df, key):
        try:
            return float(df.loc[key].iloc[0])
        except Exception:
            return float("nan")

    out = {
        "ann_return_with_cost": pick(strat, "annualized_return"),
        "ir_with_cost": pick(strat, "information_ratio"),
        "max_drawdown_with_cost": pick(strat, "max_drawdown"),
        "bench_ann_return": pick(bmk, "annualized_return"),
        "bench_ir": pick(bmk, "information_ratio"),
        "bench_max_drawdown": pick(bmk, "max_drawdown"),
        "excess_ann_return_with_cost": pick(ex_c, "annualized_return"),
        "excess_ir_with_cost": pick(ex_c, "information_ratio"),
        "excess_max_drawdown_with_cost": pick(ex_c, "max_drawdown"),
        "excess_ann_return_without_cost": pick(ex_nc, "annualized_return"),
        "excess_ir_without_cost": pick(ex_nc, "information_ratio"),
        "daily_turnover": float(report["turnover"].mean()),
        "daily_cost": float(report["cost"].mean()),
        "ann_cost_drag": float(report["cost"].mean() * 252),
        "n_days": int(len(report)),
        "total_return": float((1.0 + ret).prod() - 1.0),
    }
    # extra: full-sample annualised vol / sharpe of the strategy
    if ret.std() > 0:
        out["strat_sharpe"] = float(ret.mean() / ret.std() * math.sqrt(252))
        out["strat_ann_vol"] = float(ret.std() * math.sqrt(252))
    return out


# --------------------------------------------------------------------------- #
# multiple-testing correction
# --------------------------------------------------------------------------- #
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    # Acklam's rational approximation, plenty accurate for p in (1e-12, 1-1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """PSR: probability that the true (per-period) Sharpe exceeds ``sr_benchmark``."""
    r = pd.Series(returns).dropna()
    t = len(r)
    if t < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g3 = float(((r - r.mean()) ** 3).mean() / r.std(ddof=1) ** 3)
    g4 = float(((r - r.mean()) ** 4).mean() / r.std(ddof=1) ** 4)
    denom = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2))
    z = (sr - sr_benchmark) * math.sqrt(t - 1) / denom
    return _norm_cdf(z)


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    sr_variance: float | None = None,
    sr_list: list[float] | None = None,
) -> dict:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    ``returns`` must be the per-period (daily) return series whose Sharpe we are
    testing -- here the *excess* strategy return.  ``sr_variance`` is the variance
    of the (per-period) Sharpe ratios across all trials; if ``sr_list`` is given
    it is computed from it.  ``n_trials`` is the number of configurations tried.
    """
    r = pd.Series(returns).dropna()
    t = len(r)
    res = {"n_trials": int(n_trials), "n_obs": int(t)}
    if t < 5 or r.std(ddof=1) == 0:
        res.update({"sr_hat": float("nan"), "dsr": float("nan"), "sr0": float("nan"), "psr_vs_0": float("nan")})
        return res
    sr = float(r.mean() / r.std(ddof=1))
    res["sr_hat"] = sr
    res["sr_hat_annual"] = sr * math.sqrt(252)

    if sr_list:
        srs = np.asarray([s for s in sr_list if np.isfinite(s)], dtype=float)
        sr_variance = float(srs.var(ddof=1)) if srs.size > 1 else 0.0
    if sr_variance is None:
        sr_variance = 0.0
    res["sr_variance_across_trials"] = float(sr_variance)

    n = max(int(n_trials), 2)
    if sr_variance > 0:
        sr0 = math.sqrt(sr_variance) * (
            (1 - EULER_GAMMA) * _norm_ppf(1 - 1.0 / n) + EULER_GAMMA * _norm_ppf(1 - 1.0 / (n * math.e))
        )
    else:
        sr0 = 0.0
    res["sr0"] = float(sr0)

    g3 = float(((r - r.mean()) ** 3).mean() / r.std(ddof=1) ** 3)
    g4 = float(((r - r.mean()) ** 4).mean() / r.std(ddof=1) ** 4)
    denom = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2))
    z = (sr - sr0) * math.sqrt(t - 1) / denom
    res["dsr"] = _norm_cdf(z)
    res["skew"] = g3
    res["kurtosis"] = g4
    res["psr_vs_0"] = probabilistic_sharpe_ratio(r, 0.0)
    res["psr_vs_sr0"] = res["dsr"]
    return res


def excess_return_series(report: pd.DataFrame) -> pd.Series:
    return report["return"] - report["bench"] - report["cost"]
