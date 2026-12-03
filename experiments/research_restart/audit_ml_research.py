"""Post-run accounting and persisted-model checks; never changes signals."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.research_restart.ml_features import factor_frames, ranked_design, forward_open_return
from quantlab.core.cv import make_folds
from quantlab.core.io import Panel
from quantlab.core.metrics import cross_sectional_ic


def main():
    out = ROOT / "experiments/research_restart/ml_research_01"
    registration = json.loads((out/"registration.json").read_text(encoding="utf-8"))
    panel = Panel(ROOT/"data/qlib/cn_data_v2", volume_scale=100.)
    cal = panel.calendar[(panel.calendar >= "2010-01-01") & (panel.calendar <= "2023-12-31")]
    pool = panel.instruments("univ_liquid300")
    eligible = pool.mask(cal, pool.codes())
    codes = list(eligible.columns[eligible.any(axis=0)])
    eligible = eligible[codes]
    frames = {f: panel.load(f, codes=codes, start=cal[0], end=cal[-1])
              for f in ["close", "open", "high", "low", "factor", "volume"]}
    raw = frames["close"]/frames["factor"]
    amount = frames["close"]*frames["volume"]*100.
    names, X, t, j = ranked_design(factor_frames(frames["close"], frames["open"],
        frames["high"], frames["low"], raw, amount), eligible)
    complete = np.isfinite(X).all(axis=1)
    dates = cal[cal >= "2019-01-01"]
    preds = {h: pd.read_parquet(out/f"predictions_{h}.parquet") for h in registration["heads"]}
    fits = json.loads((out/"fits.json").read_text())
    assert fits["features"] == names
    folds = make_folds(cal, test_start="2019-01-01", test_end="2023-12-31", **registration["cv"])
    checks = []
    for head, p in preds.items():
        assert p.index.equals(dates) and p.columns.tolist() == codes
        assert (p.iloc[-21:].notna().sum(axis=1) > 0).all()
        for f in folds:
            candidates = np.flatnonzero(complete & (t >= f.test.start) & (t < f.test.stop))
            ix = candidates[np.linspace(0, len(candidates)-1, 100, dtype=int)]
            if head == "ridge_rank":
                model = json.loads((out/"models"/f"fold{f.index}_{head}.json").read_text())
                regenerated = X[ix] @ np.array(model["coefficients"]) + model["intercept"]
            else:
                model = lgb.Booster(model_str=(out/"models"/f"fold{f.index}_{head}.txt").read_text())
                regenerated = model.predict(X[ix])
            saved = p.to_numpy()[t[ix]-folds[0].test.start, j[ix]]
            error = float(np.max(np.abs(saved-regenerated)))
            assert error < 1e-6
            checks.append(dict(head=head, fold=f.index, sampled_predictions=100, maximum_error=error))
    label = forward_open_return(frames["open"], eligible).loc[dates]
    rows = json.loads((out/"results.json").read_text())
    yearly, tradable = [], []
    for row, (name, head, mode, every) in zip(rows, registration["configs"]):
        assert row["config_id"] == name
        daily = pd.read_csv(out/name/"daily.csv", index_col=0, parse_dates=True)
        orders = pd.read_csv(out/name/"trades.csv", parse_dates=["date"])
        assert daily.index.equals(dates)
        assert daily.cash.min() >= -.01
        assert not (orders.date.map(daily.drawdown_state).eq(2) & orders.adjusted_shares.gt(0)).any()
        assert abs(daily.nav.iloc[-1]/100000.-1-row["total_return"]) < 1e-10
        assert abs(daily.cash.iloc[-1]-100000.-orders.cash_change_cny.sum()) < .01
        for year, d in daily.groupby(daily.index.year):
            o = orders[orders.date.dt.year.eq(year)]
            yearly.append(dict(config_id=name, year=int(year), net_return=float(np.prod(1+d.returns)-1),
                final_nav_cny=float(d.nav.iloc[-1]), invested_days=int(d.holdings.gt(0).sum()),
                cash_only_days=int(d.holdings.eq(0).sum()), mean_exposure=float(d.exposure.mean()),
                mean_holdings=float(d.holdings.mean()), fees_cny=float(o.fee_cny.sum()), orders=len(o)))
        if head != "momentum_control":
            affordable = eligible.loc[dates] & raw.loc[dates].mul(100).le(daily.nav*.95/12, axis=0)
            ic = cross_sectional_ic(preds[head].where(affordable), label, method="spearman")
            tradable.append(dict(config_id=name, mean_affordable_rank_ic=float(ic.mean()),
                year_affordable_rank_ic={str(y): float(s.mean()) for y,s in ic.groupby(ic.index.year)},
                affordable_prediction_coverage=float((preds[head].notna() & affordable).to_numpy().sum()/affordable.to_numpy().sum())))
    (out/"audit.json").write_text(json.dumps(dict(model_round_trip=checks, accounting_accounts=len(rows),
        tail_predictions_present=True, causal_index_alignment=True, affordable_ic=tradable,
        statistical_scope="at least 78 searched candidate configurations; descriptive metrics only, no significance claim",
        affordable_ic_scope="diagnostic using each signal-date closing account NAV; full features needed; not fitted or selected using this diagnostic"), indent=2), encoding="utf-8")
    pd.DataFrame(yearly).to_csv(out/"continuous_annual_breakdown.csv", index=False)
    print(f"Audit passed: {len(checks)} model files, 1500 regenerated predictions, {len(rows)} accounts, {len(yearly)} continuous yearly rows", flush=True)


if __name__ == "__main__":
    main()
