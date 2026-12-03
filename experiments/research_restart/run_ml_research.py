"""Registered rolling model training and one continuous five-year account."""
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.research_restart.ml_features import factor_frames, ranked_design, forward_open_return
from experiments.research_restart.strategy_signals import portfolio_weights
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.cv import make_folds, assert_no_leakage
from quantlab.core.io import Panel
from quantlab.core.metrics import cross_sectional_ic, max_drawdown

OUT = Path(__file__).resolve().parent / "ml_research_01"
HEADS = ["ridge_rank", "lgb_rank", "lgb_relative_return"]
PARAMS = dict(num_leaves=15, min_data_in_leaf=500, learning_rate=.05,
              lambda_l2=10., max_bin=63, seed=42, num_threads=8,
              deterministic=True, force_col_wise=True, verbosity=-1)


def main():
    OUT.mkdir()
    constraints = json.loads((OUT.parent / "constraints.json").read_text(encoding="utf-8"))
    configs = [(f"{head}__{mode}__every{every}", head, mode, every)
               for head in HEADS for mode in ["pure", "half_momentum"] for every in [5, 20]]
    configs += [(f"momentum_control__every{every}", "momentum_control", "pure", every)
                for every in [5, 20]]
    registration = dict(
        date="2026-10-03", purpose="exploratory historical net-positive account; not independent validation",
        constraints=constraints, configs=configs, candidate_count=12, controls=2,
        heads=HEADS, ridge_alpha=10., lightgbm_params=PARAMS, max_rounds=250, early_stop=30,
        calendar="2010-2023", evaluation="continuous 2019-2023; no annual reset or reentry",
        cv=dict(train_span=1000, valid_span=125, test_span=252, step=252,
                label_horizon=21, embargo_days=5, mode="rolling", min_train=500),
        target="next open to open 20 trading days later; rank or cross-sectional demeaned return",
        sample_selection="complete causal features; training needs labels; prediction NEVER filters future labels",
        ensemble="equal weights of model percentile rank and raw momentum252_skip20/volatility60 rank",
        affordability="previous close raw price times 100 <= previous NAV times .95/12; fixed for all configs",
        execution="next open, 100-share lots, 12 targets, 95% exposure, 15% daily cap",
        cost=dict(buy=.0005, sell=.0015, minimum_per_order=5., slippage_bps=5., capacity=.1),
        limitations=["five years already explored; historical selection bias remains",
                     "archived liquidity universe has not passed full official PIT audit",
                     "historical ST, delisting, auction liquidity and dated broker fees unverified",
                     "latched stop can make an early gain remain positive for years of cash"],
        prior_candidate_count_at_least=66, no_post_result_parameter_search=True,
        versions=dict(lightgbm=lgb.__version__, sklearn=sklearn.__version__),
        source_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in [
            "experiments/research_restart/run_ml_research.py", "experiments/research_restart/ml_features.py",
            "quantlab/core/cv.py", "quantlab/core/backtest.py"]})
    (OUT / "registration.json").write_text(json.dumps(registration, ensure_ascii=False, indent=2), encoding="utf-8")
    panel = Panel(ROOT / "data/qlib/cn_data_v2", volume_scale=100.)
    cal = panel.calendar[(panel.calendar >= "2010-01-01") & (panel.calendar <= "2023-12-31")]
    pool = panel.instruments("univ_liquid300")
    mask = pool.mask(cal, pool.codes())
    codes = list(mask.columns[mask.any(axis=0)])
    mask = mask[codes]
    print(f"Registered 12 candidates and 2 controls; loading {len(codes)} stocks", flush=True)
    frames = {f: panel.load(f, codes=codes, start=cal[0], end=cal[-1])
              for f in ["close", "open", "high", "low", "factor", "volume"]}
    raw = frames["close"] / frames["factor"]
    amount = frames["close"] * frames["volume"] * 100.
    names, X, t, j = ranked_design(factor_frames(frames["close"], frames["open"],
        frames["high"], frames["low"], raw, amount), mask)
    label = forward_open_return(frames["open"], mask)
    rank_y = (label.rank(axis=1, pct=True) - .5).to_numpy()[t, j].astype(np.float32)
    return_y = label.sub(label.mean(axis=1), axis=0).to_numpy()[t, j].astype(np.float32)
    complete = np.isfinite(X).all(axis=1)
    labeled = complete & np.isfinite(rank_y) & np.isfinite(return_y)
    dates = cal[cal >= "2019-01-01"]
    folds = make_folds(cal, test_start="2019-01-01", test_end="2023-12-31", **registration["cv"])
    assert cal[np.concatenate([np.arange(f.test.start, f.test.stop) for f in folds])].equals(dates)
    predictions = {h: np.full(mask.shape, np.nan) for h in HEADS}
    fit_records = []
    model_dir = OUT / "models"
    model_dir.mkdir()
    for fold in folds:
        assert_no_leakage(fold, 21, 5)
        tr = labeled & (t >= fold.train.start) & (t < fold.train.stop)
        va = labeled & (t >= fold.valid.start) & (t < fold.valid.stop)
        te = complete & (t >= fold.test.start) & (t < fold.test.stop)
        assert t[tr].max() + 21 < fold.valid.start
        assert t[va].max() + 21 < fold.test.start
        print(fold.describe(cal), flush=True)
        for head in HEADS:
            y = return_y if head == "lgb_relative_return" else rank_y
            if head == "ridge_rank":
                model = Ridge(alpha=10.).fit(X[tr], y[tr])
                (model_dir / f"fold{fold.index}_{head}.json").write_text(json.dumps(dict(
                    features=names, coefficients=model.coef_.tolist(), intercept=float(model.intercept_))), encoding="utf-8")
                rounds = None
            else:
                objective = "huber" if head == "lgb_relative_return" else "regression"
                train = lgb.Dataset(X[tr], label=y[tr], feature_name=names)
                valid = lgb.Dataset(X[va], label=y[va], reference=train)
                model = lgb.train(dict(PARAMS, objective=objective, metric="l1" if objective == "huber" else "l2"),
                    train, num_boost_round=250, valid_sets=[valid], callbacks=[lgb.early_stopping(30, verbose=False)])
                (model_dir / f"fold{fold.index}_{head}.txt").write_text(model.model_to_string(), encoding="utf-8")
                rounds = model.best_iteration
            pred = model.predict(X[te])
            predictions[head][t[te], j[te]] = pred
            rec = dict(fold=fold.index, head=head, split=fold.describe(cal), train_samples=int(tr.sum()),
                       valid_samples=int(va.sum()), prediction_samples=int(te.sum()),
                       last_train_label_date=str(cal[t[tr].max()+21].date()),
                       last_valid_label_date=str(cal[t[va].max()+21].date()),
                       rounds=rounds, valid_mse=float(np.mean((model.predict(X[va])-y[va])**2)))
            fit_records.append(rec)
            print(f"  trained {head}, rounds={rounds}, test rows={te.sum()}", flush=True)
    (OUT / "fits.json").write_text(json.dumps(dict(features=names, fits=fit_records), indent=2), encoding="utf-8")
    vol = frames["close"].pct_change(fill_method=None).rolling(60, min_periods=60).std()
    anchor = ((frames["close"].shift(20)/frames["close"].shift(252)-1)/vol.where(vol>0)).where(mask)
    scores = {"momentum_control": anchor.loc[dates].rank(axis=1, pct=True)}
    diagnostics = []
    for head in HEADS:
        p = pd.DataFrame(predictions[head], index=cal, columns=codes).loc[dates]
        p.to_parquet(OUT / f"predictions_{head}.parquet")
        ic = cross_sectional_ic(p, label.loc[dates], method="spearman")
        ic.to_csv(OUT / f"rank_ic_{head}.csv")
        diagnostics.append(dict(head=head, mean_rank_ic=float(ic.mean()),
            prediction_coverage=float(p.notna().to_numpy().sum()/mask.loc[dates].to_numpy().sum()),
            year_rank_ic={str(y): float(s.mean()) for y,s in ic.groupby(ic.index.year)}))
        scores[head] = p.rank(axis=1, pct=True)
    (OUT / "prediction_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    rows = []
    raw_eval = raw.loc[dates].to_numpy()
    journal = (OUT / "trials.jsonl").open("w", encoding="utf-8")
    for name, head, mode, every in configs:
        signal = scores[head]
        if mode == "half_momentum":
            signal = .5*signal + .5*scores["momentum_control"]
        cfg = BacktestConfig(spec=PortfolioSpec(top_k=12, n_drop=1, max_weight=.15,
            signal_lag=1, deal_price="open", risk_degree=.95, rebalance_mode="target_weights", participation_limit=.1),
            cost=CostModel(buy_cost=.0005, sell_cost=.0015, min_cost=5., slippage_bps=5.),
            initial_cash=100000., rebalance_every=every, enforce_weight_limit=True, drawdown_limits=(.08,.10))
        def weights(i, score, eligible, held, nav):
            return portfolio_weights(score, eligible & (raw_eval[i]*100 <= nav*.95/12), held, top_k=12)
        result = run_backtest(signal, close_adj=frames["close"], open_adj=frames["open"],
            factor=frames["factor"], amount=amount, eligible=mask, config=cfg, weight_fn=weights)
        error = float(result.cash.iloc[-1]-100000.-result.trades.cash_change_cny.sum()-result.meta["writeoff_recovery_cny"])
        assert result.meta["cash_shortfall_days"] == 0 and abs(error) < .01
        assert not (result.trades.date.map(result.drawdown_state).eq(2) & result.trades.adjusted_shares.gt(0)).any()
        pause = result.drawdown_state.index[result.drawdown_state.eq(2)]
        row = dict(config_id=name, total_return=float(result.nav.iloc[-1]/100000.-1),
            final_nav_cny=float(result.nav.iloc[-1]), max_drawdown=float(max_drawdown(result.nav)),
            fees_cny=float(result.trades.fee_cny.sum()), orders=len(result.trades),
            mean_equity_exposure=float(result.weights.sum(axis=1).mean()),
            invested_days=int(result.n_holdings.gt(0).sum()), first_pause_date=str(pause[0].date()) if len(pause) else None,
            cash_reconciliation_error_cny=error, accepted_for_live_use=False,
            annual_returns={str(y): float(np.prod(1+s)-1) for y,s in result.returns.groupby(result.returns.index.year)})
        run_dir = OUT/name
        run_dir.mkdir()
        result.trades.to_csv(run_dir/"trades.csv", index=False)
        pd.DataFrame(dict(nav=result.nav, cash=result.cash, returns=result.returns,
            exposure=result.weights.sum(axis=1), holdings=result.n_holdings,
            drawdown_state=result.drawdown_state)).to_csv(run_dir/"daily.csv")
        (run_dir/"execution.json").write_text(json.dumps(result.meta, indent=2), encoding="utf-8")
        journal.write(json.dumps(row)+"\n")
        journal.flush()
        rows.append(row)
        print(f"{name}: net={row['total_return']:.2%}, DD={row['max_drawdown']:.2%}, paused={row['first_pause_date']}", flush=True)
    journal.close()
    (OUT/"results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT/"summary.csv", index=False)
    print("Finished 15 fitted models and 14 continuous-account replays", flush=True)


if __name__ == "__main__":
    main()
