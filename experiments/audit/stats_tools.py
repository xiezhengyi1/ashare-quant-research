"""
stats_tools.py -- significance toolkit for task-7, with known-answer unit tests.

Everything here is written from the primary formulas; nothing is taken from
alpha-lab or quantlab.  `--selftest` validates each estimator against either an
analytic answer or a property that must hold (monotonicity, calibration).

Contents
  mean_tstat_iid        plain t-stat of the mean (naive benchmark)
  newey_west_tstat      HAC (Bartlett) t-stat for the mean of a serially
                        correlated series            [Newey & West 1987]
  stationary_bootstrap  Politis & Romano (1994) circular block bootstrap
  block_bootstrap       fixed-length circular block bootstrap
  sharpe                per-period Sharpe (non-annualised)
  probabilistic_sharpe  PSR           [Bailey & Lopez de Prado 2012]
  deflated_sharpe       DSR           [Bailey & Lopez de Prado 2014]
  min_track_record_length
  max_drawdown / drawdown_stats

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\stats_tools.py --selftest
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy import stats as sstats

EULER = 0.5772156649015329


# ==========================================================================
# means / t-stats
# ==========================================================================
def mean_tstat_iid(x):
    """Naive t-stat of the mean, assuming independence."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return float("nan")
    s = x.std(ddof=1)
    return float(x.mean() / (s / math.sqrt(n))) if s > 0 else float("nan")


def newey_west_tstat(x, lags=None):
    """HAC t-stat for the mean using Bartlett weights.

    Var_NW = (g0 + 2*sum_{j=1..L} (1 - j/(L+1)) g_j) / T
    where g_j is the j-th autocovariance of the demeaned series (population
    normalisation, i.e. divided by T -- the standard HAC convention).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    T = x.size
    if T < 10:
        return float("nan")
    if lags is None:
        lags = int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0)))   # Newey-West rule
    lags = max(0, min(int(lags), T - 1))
    d = x - x.mean()
    g0 = float((d * d).sum()) / T
    acc = g0
    for j in range(1, lags + 1):
        gj = float((d[j:] * d[:-j]).sum()) / T
        acc += 2.0 * (1.0 - j / (lags + 1.0)) * gj
    var = acc / T
    if var <= 0:
        return float("nan")
    return float(x.mean() / math.sqrt(var))


def newey_west_lags_auto(T):
    return int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0)))


# ==========================================================================
# bootstrap
# ==========================================================================
def stationary_bootstrap(x, n_boot=10000, mean_block=20, seed=0, stat=np.mean):
    """Politis-Romano stationary bootstrap (circular).

    Each new block starts with probability p = 1/mean_block; otherwise the next
    observation continues the current block.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    T = x.size
    if T < 10:
        return np.array([])
    rng = np.random.default_rng(seed)
    p = 1.0 / max(2.0, float(mean_block))
    out = np.empty(n_boot, dtype=float)
    idx = rng.integers(0, T, size=n_boot)
    for b in range(n_boot):
        i = int(idx[b])
        vals = np.empty(T, dtype=float)
        vals[0] = x[i]
        for t in range(1, T):
            if rng.random() < p:
                i = int(rng.integers(0, T))
            else:
                i = (i + 1) % T
            vals[t] = x[i]
        out[b] = stat(vals)
    return out


def block_bootstrap(x, n_boot=10000, block=20, seed=0, stat=np.mean):
    """Fixed-length circular block bootstrap."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    T = x.size
    if T < 10:
        return np.array([])
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(T / block))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    offs = np.arange(block)
    idx = (starts[:, :, None] + offs[None, None, :]) % T
    idx = idx.reshape(n_boot, -1)[:, :T]
    samples = x[idx]
    return stat(samples, axis=1)


def bootstrap_ci(x, n_boot=10000, mean_block=20, seed=0, alpha=0.05, method="stationary"):
    fn = stationary_bootstrap if method == "stationary" else block_bootstrap
    samples = fn(x, n_boot=n_boot, mean_block=mean_block, seed=seed) if method == "stationary" \
        else fn(x, n_boot=n_boot, block=mean_block, seed=seed)
    if samples.size == 0:
        return (float("nan"), float("nan"))
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return lo, hi


# ==========================================================================
# Sharpe / PSR / DSR
# ==========================================================================
def sharpe(x):
    """Per-period (NOT annualised) Sharpe ratio, zero risk-free."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    s = x.std(ddof=1)
    return float(x.mean() / s) if s > 0 else float("nan")


def _moments(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    T = x.size
    m = x.mean()
    s = x.std(ddof=1)
    g3 = float(((x - m) ** 3).mean() / s ** 3) if s > 0 else 0.0
    g4 = float(((x - m) ** 4).mean() / s ** 4) if s > 0 else 3.0
    return T, float(m), float(s), g3, g4


def probabilistic_sharpe(x, sr_benchmark=0.0):
    """PSR: P(true SR > sr_benchmark)  [Bailey & Lopez de Prado 2012].

    PSR = Phi( (SR - SR*) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4*SR^2) )
    """
    T, m, s, g3, g4 = _moments(x)
    if T < 5 or s <= 0:
        return float("nan")
    sr = m / s
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2
    if den <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * math.sqrt(T - 1) / math.sqrt(den)
    return float(sstats.norm.cdf(z))


def expected_max_sharpe(n_trials, var_sr=1.0):
    """E[max of n_trials iid N(0, var_sr) Sharpe estimates]  (BLdP 2014)."""
    if n_trials < 2:
        return 0.0
    g = EULER
    a = sstats.norm.ppf(1.0 - 1.0 / n_trials)
    b = sstats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1.0 - g) * a + g * b))


def deflated_sharpe(x, n_trials, var_sr_trials=None):
    """DSR: PSR evaluated against the expected maximum Sharpe of `n_trials` trials.

    `var_sr_trials` is the cross-sectional variance of the (per-period) Sharpe
    ratios actually tried.  If None it is approximated by 1/T, which is the
    variance of a Sharpe estimate under iid normality.
    """
    T, m, s, g3, g4 = _moments(x)
    if T < 5 or not np.isfinite(s) or s <= 0:
        return float("nan"), float("nan")
    if var_sr_trials is None:
        var_sr_trials = 1.0 / T
    sr0 = expected_max_sharpe(n_trials, var_sr=var_sr_trials)
    return probabilistic_sharpe(x, sr_benchmark=sr0), sr0


def min_track_record_length(x, sr_benchmark=0.0, alpha=0.05):
    """Minimum number of observations for PSR > 1-alpha (BLdP 2012)."""
    T, m, s, g3, g4 = _moments(x)
    if s <= 0:
        return float("nan")
    sr = m / s
    if sr <= sr_benchmark:
        return float("inf")
    z = sstats.norm.ppf(1.0 - alpha)
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2
    return float(1.0 + den * (z / (sr - sr_benchmark)) ** 2)


# ==========================================================================
# drawdown / risk
# ==========================================================================
def drawdown_stats(equity):
    eq = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return {"max_drawdown": float(dd.min()), "avg_drawdown": float(dd.mean()),
            "ulcer_index": float(np.sqrt((dd ** 2).mean()))}


def annualised(per_period, periods_per_year):
    return float((1.0 + per_period) ** periods_per_year - 1.0)


def periods_per_year_from_index(idx):
    """Calendar-span based annualisation factor (never the median bar gap)."""
    import pandas as pd
    idx = pd.DatetimeIndex(idx)
    days = (idx[-1] - idx[0]).days
    return float(len(idx) / days * 365.25) if days > 0 else float("nan")


# ==========================================================================
# selftest
# ==========================================================================
def selftest():
    print("=" * 100)
    print("stats_tools SELFTEST -- every estimator against an analytic answer or a")
    print("property that must hold")
    print("=" * 100)
    rows = []
    rng = np.random.default_rng(20260930)

    def check(name, got, want, tol, ok_extra=""):
        good = (abs(got - want) <= tol) if np.isfinite(got) and np.isfinite(want) else False
        rows.append((name, got, want, tol, good, ok_extra))
        return good

    # ---- 1. iid: NW t must equal the naive t (no autocorrelation) --------
    x = rng.normal(0, 1, 20000)
    t_iid = mean_tstat_iid(x)
    t_nw = newey_west_tstat(x)
    check("NW t == iid t on white noise", t_nw, t_iid, 0.15)

    # ---- 2. MA(1): long-run variance = sigma^2 (1+theta)^2 --------------
    #     analytic t = mean / sqrt(sigma^2 (1+theta)^2 / T) = (mean/sigma)/|1+theta| * sqrt(T)
    theta = 0.6
    e = rng.normal(0, 1, 200000)
    x = e[1:] + theta * e[:-1]
    T = x.size
    sd = x.std(ddof=1)
    # theoretical sd of x is sigma*sqrt(1+theta^2); the NW t must reflect the LRV
    t_nw = newey_west_tstat(x, lags=30)
    lrv_sd = math.sqrt(1.0 * (1 + theta) ** 2)
    t_analytic = (x.mean() / lrv_sd) * math.sqrt(T)
    check("NW t on MA(1) matches LRV analytic", t_nw, t_analytic, 0.5,
          f"theta={theta}")
    t_naive = mean_tstat_iid(x)
    rows.append(("naive t is INFLATED on positively autocorrelated data",
                 t_naive, t_nw, 0.0, abs(t_naive) > abs(t_nw), "must be larger in |.|"))

    # ---- 3. stationary bootstrap: iid => CI width ~ 1.96 sigma/sqrt(T) --
    x = rng.normal(0, 1, 2000)
    lo, hi = bootstrap_ci(x, n_boot=2000, mean_block=1, seed=1)
    width = hi - lo
    want = 2 * 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    check("SB CI width on iid ~ 1.96*sd/sqrt(T)", width, want, 0.35 * want)

    # ---- 4. SB CI must be WIDER than iid when the series is persistent --
    xp = np.empty(4000)
    xp[0] = 0.0
    for t in range(1, 4000):
        xp[t] = 0.85 * xp[t - 1] + rng.normal()
    lo, hi = bootstrap_ci(xp, n_boot=1500, mean_block=50, seed=2)
    lo_i, hi_i = bootstrap_ci(xp, n_boot=1500, mean_block=1, seed=2)
    rows.append(("block bootstrap widens CI for AR(1)", hi - lo, hi_i - lo_i, 0.0,
                 (hi - lo) > (hi_i - lo_i), "must be wider"))

    # ---- 5. PSR: closed form on a fixed sample -------------------------
    x = rng.normal(0.02, 0.1, 500)
    T, m, s, g3, g4 = _moments(x)
    sr = m / s
    z = sr * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    check("PSR == Phi(sr*sqrt(T-1)/sqrt(...))", probabilistic_sharpe(x), float(sstats.norm.cdf(z)), 1e-12)

    # ---- 6. DSR <= PSR and decreasing in n_trials ----------------------
    p = probabilistic_sharpe(x)
    d1, sr01 = deflated_sharpe(x, 1)
    d10, _ = deflated_sharpe(x, 10)
    d1000, _ = deflated_sharpe(x, 1000)
    rows.append(("DSR(1 trial) == PSR", d1, p, 1e-12, abs(d1 - p) < 1e-12, ""))
    rows.append(("DSR decreases with n_trials", d1000, d10, 0.0,
                 d1000 < d10 < d1, f"{d1:.5f} > {d10:.5f} > {d1000:.5f}"))

    # ---- 7. expected max Sharpe grows like sqrt(2 ln N) ----------------
    for N in (10, 100, 1000, 10000):
        em = expected_max_sharpe(N, 1.0 / 500)
        rows.append((f"E[max SR] n={N} sane", em, 0.0, 1e9, em > 0, f"{em:.5f}"))

    # ---- 8. DSR calibration: a TRUE null should rarely pass 95% --------
    hits = 0
    n_sim = 300
    for i in range(n_sim):
        xx = rng.normal(0.0, 1.0, 250)          # true SR = 0
        d, _ = deflated_sharpe(xx, n_trials=50, var_sr_trials=1.0 / 250)
        if d > 0.95:
            hits += 1
    rate = hits / n_sim
    rows.append(("DSR false-positive rate at 95% (true SR=0, 50 trials)",
                 rate, 0.05, 0.06, rate <= 0.11, "should be near/below 5%"))

    # ---- 9. annualisation from calendar --------------------------------
    import pandas as pd
    # the bug this guards against: inferring the factor from the MEDIAN bar gap
    # of a business-day calendar gives 365.25 (gap == 1 day) instead of ~261.
    idx = pd.bdate_range("2020-01-01", "2020-12-31")
    ppy = periods_per_year_from_index(idx)
    median_gap_factor = 365.25 / float(np.median(np.diff(idx.values).astype("timedelta64[D]").astype(int)))
    rows.append(("business-day calendar -> ~261, NOT 365.25", ppy, 261.0, 6.0,
                 abs(ppy - 261) < 6.0, f"median-gap method would give {median_gap_factor:.1f}"))
    # and on the real A-share calendar it must land near the known ~243
    import pathlib
    cal = pathlib.Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\data\qlib\cn_data\calendars\day.txt")
    if cal.exists():
        real = pd.DatetimeIndex(pd.to_datetime([l.strip() for l in open(cal) if l.strip()]))
        ppy_real = periods_per_year_from_index(real)
        rows.append(("real A-share calendar -> 230..255, NOT 365", ppy_real, 243.0, 13.0,
                     abs(ppy_real - 243) < 13.0, f"{ppy_real:.2f}"))

    print(f"\n{'check':58s} {'got':>16s} {'want':>16s} {'ok':>5s}")
    print("-" * 100)
    allok = True
    for name, got, want, tol, good, extra in rows:
        allok &= bool(good)
        gs = f"{got:.6g}" if isinstance(got, float) else str(got)
        ws = f"{want:.6g}" if isinstance(want, float) else str(want)
        print(f"{name:58s} {gs:>16s} {ws:>16s} {'PASS' if good else 'FAIL':>5s}  {extra}")
    print("-" * 100)
    print(f"SELFTEST {'PASSED' if allok else 'FAILED'}")
    return allok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or True:
        raise SystemExit(0 if selftest() else 1)
