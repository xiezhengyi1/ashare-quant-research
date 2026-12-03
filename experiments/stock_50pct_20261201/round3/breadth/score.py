"""Fixed, close-of-day point-in-time scores for market-risk candidates."""

import argparse
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.io import Panel


UNIVERSE = "csi800_pit"
MODELS = (
    "defensive_low_risk",
    "persistent_trend",
    "market_residual_reversal",
    "compression_breakout",
)


class Market:
    def __init__(self, data_dir, end):
        self.panel = Panel(data_dir)
        self.end = end
        self.close = self.load("close")
        self.members = self.panel.instruments(UNIVERSE).mask(self.close.index, self.close.columns)
        self.active = self.close.gt(0) & self.load("volume").gt(0)
        self.prices = self.close.where(self.active)
        self.returns = self.prices.div(self.prices.shift()).sub(1)
        self.amount = self.load("amount")
        self.eligible = (
            self.members
            & self.active
            & self.active.cumsum().ge(120)
            & self.amount.rolling(20).median().ge(50_000)
        )

    def load(self, field):
        return self.panel.load(field, market=UNIVERSE, end=self.end).astype(float)

    def breadth(self, days):
        average = self.prices.rolling(days).mean()
        observed = self.members & self.active & average.notna()
        return self.prices.gt(average).astype(float).where(observed).mean(axis=1)

    @cached_property
    def daily_return(self):
        return self.returns.where(self.members.shift(fill_value=False)).mean(axis=1)

    @cached_property
    def level(self):
        return self.daily_return.add(1).cumprod()

    @cached_property
    def volatility(self):
        return self.returns.rolling(60).std(ddof=0)


def blend(eligible, *terms):
    for _, factor in terms:
        eligible = eligible & np.isfinite(factor)
    return sum(weight * factor.where(eligible).rank(axis=1, pct=True) for weight, factor in terms)


def defensive_low_risk(market):
    downside = market.returns.clip(upper=0).pow(2).rolling(60).mean().pow(.5)
    momentum = market.prices.div(market.prices.shift(60)).sub(1)
    scores = blend(market.eligible, (.50, -market.volatility), (.30, -downside), (.20, momentum))
    exposure = market.level.ge(market.level.rolling(120).mean()) | market.breadth(60).ge(.45)
    return scores, exposure


def persistent_trend(market):
    skip_week = market.prices.shift(5).div(market.prices.shift(60)).sub(1)
    momentum = market.prices.div(market.prices.shift(60)).sub(1)
    positive = market.returns.gt(0).where(market.returns.notna()).rolling(60).mean()
    scores = blend(market.eligible, (.50, skip_week), (.30, momentum.div(market.volatility)),
                   (.20, positive))
    exposure = market.breadth(60).ge(.52) & market.level.ge(market.level.rolling(60).mean())
    return scores, exposure


def market_residual_reversal(market):
    equity = market.returns
    index = market.daily_return
    paired_equity = equity.where(index.notna(), axis=0)
    index_average = index.rolling(60).mean()
    covariance = (
        paired_equity.mul(index, axis=0).rolling(60).mean()
        - paired_equity.rolling(60).mean().mul(index_average, axis=0)
    )
    beta = covariance.div(index.rolling(60).var(ddof=0), axis=0).shift()
    residual = equity - beta.mul(index, axis=0)
    scores = blend(market.eligible, (1., -residual.rolling(5).sum()))
    exposure = market.breadth(20).ge(.36) & market.level.pct_change(5, fill_method=None).ge(-.045)
    return scores, exposure


def compression_breakout(market):
    high = market.load("high").where(market.active)
    low = market.load("low").where(market.active)
    location = market.prices.div(high.rolling(40).max()).sub(1)
    daily_range = high.div(low).sub(1)
    compression = daily_range.shift().rolling(10).mean().div(daily_range.shift(11).rolling(40).mean())
    turnover_shock = np.sign(market.returns) * np.log(
        market.amount.div(market.amount.shift().rolling(20).median()).where(market.amount.gt(0))
    )
    scores = blend(market.eligible, (.45, location), (.30, -compression), (.25, turnover_shock))
    breadth = market.breadth(20)
    exposure = breadth.ge(.52) & breadth.ge(breadth.shift(5))
    return scores, exposure


SCORERS = dict(zip(MODELS, (
    defensive_low_risk, persistent_trend, market_residual_reversal, compression_breakout,
)))


def score(data_dir, start, end, models):
    market = Market(data_dir, end)
    scores = {}
    exposures = []
    for model in models:
        signal, exposure = SCORERS[model](market)
        scores[model] = signal.loc[start:end].rename_axis(
            index="datetime", columns="instrument"
        ).stack().dropna()
        row = exposure.loc[start:end].rename("exposure").rename_axis("date").reset_index()
        exposures.append(row.assign(model=model, exposure=row.exposure.astype(int)))
    return pd.DataFrame(scores).sort_index(), pd.concat(exposures)[["date", "model", "exposure"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    if args.model:
        if not args.start or not args.end:
            parser.error("--model requires --start and --end")
        scores, exposures = score(args.data_dir, args.start, args.end, [args.model])
        scores["fold"] = "TEST"
        filename = "test_scores.pkl"
    else:
        if args.start or args.end:
            parser.error("--start and --end are only available with --model")
        scores, exposures = score(args.data_dir, "2024-07-01", "2025-12-31", MODELS)
        dates = scores.index.get_level_values("datetime")
        scores["fold"] = np.select([dates.year == 2024, dates.month <= 6], ["A", "B"], default="C")
        filename = "train_scores.pkl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_pickle(args.out_dir / filename)
    exposures.to_csv(args.out_dir / "exposure.csv", index=False)


if __name__ == "__main__":
    main()

