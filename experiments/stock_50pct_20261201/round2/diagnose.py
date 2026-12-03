"""Descriptive diagnostics for the single selected score, including payment timing."""
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
from quantlab.core.io import Panel
from .book import CONFIG, prepare, read_events
from .share_book import run_share_portfolio

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DATA = HERE.parent / "data_audit"


def rank_diagnostics(scores, model, provider):
    panel = Panel(provider)
    codes = panel.codes("csi800_pit")
    px = panel.load("open",codes=codes).where(panel.load("volume",codes=codes).gt(0))
    labels = px.shift(-6).div(px.shift(-1)).sub(1)
    result = []
    for fold, period in scores.groupby("fold"):
        score = period[model].unstack("instrument").dropna(axis=1,how="all")
        boundary = panel.calendar[panel.calendar<=score.index.max()][-7]
        score = score.loc[:boundary]
        ret = labels.reindex_like(score)
        # Form the target top ten before looking up their realized returns.
        top = score.rank(axis=1,method="first",ascending=False).le(10)
        daily_ic = score.corrwith(ret,axis=1,method="spearman")
        basket = ret.where(top).mean(axis=1)
        pool = ret.where(score.notna()).mean(axis=1)
        result.append(dict(fold=fold,days=daily_ic.notna().sum(),rank_ic=daily_ic.mean(),
                           top10_forward=basket.mean(),scored_pool_forward=pool.mean(),
                           top10_minus_pool=(basket-pool).mean(),
                           top10_known_labels=int((top & ret.notna()).sum().sum())))
    return result


def main():
    model = json.loads((OUT/"freeze.json").read_text(encoding="utf-8"))["selected"]
    test = pd.read_pickle(OUT/"test_scores.pkl")
    provider = DATA / "test_csi800_2025_20261130_dolt"
    rows = rank_diagnostics(pd.read_pickle(OUT/"oof.pkl"),model,DATA/"train_csi800_2023_2025")
    rows += rank_diagnostics(test,model,provider)
    pd.DataFrame(rows).to_csv(OUT/"score_diagnostic.csv",index=False)
    market, _ = prepare(provider,"2026-11-30")
    cash,stock = read_events(DATA/"eastmoney_ex_dividends_20261130.csv",market["close_raw"].columns)
    cash = [replace(e,payment_date=e.ex_date) for e in cash if "2026-01-05"<=e.record_date<="2026-11-30"]
    stock = [e for e in stock if "2026-01-05"<=e.record_date<="2026-11-30"]
    account = run_share_portfolio(test,market["open_raw"],market["close_raw"],market["volume"],
                                  market["factor"],market["eligible"],market["upper_limit"],market["lower_limit"],
                                  cash,model,"TEST",config=CONFIG,share_distributions=stock)
    (OUT/"ex_date_payment.json").write_text(json.dumps(dict(assumption="cash dividend paid on ex-date",
        final_nav=account["daily"].nav.iloc[-1],trades=len(account["trades"]),
        net_return=account["metrics"]["net_return"]),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
