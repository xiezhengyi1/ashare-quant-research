"""Audit frozen peer ranks against five-session adjusted open returns."""

from pathlib import Path

import numpy as np
import pandas as pd

from ...round2.book import prepare
from ...round3.stock_eval import TRAIN
from ..diffusion.replay import END, FOLDS
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent
SCORES = ["peer_diffusion", "own_reversal", "peer_component"]
EFFECTS = ["ic_diffusion", "ic_own", "ic_peer", "ic_diffusion_minus_own", "stratified_spread"]


def labels(index):
    panel = Panel(TRAIN)
    assert panel.calendar.max() == pd.Timestamp(END)
    adjusted_open = panel.load("open", market="csi800_pit", end=END).astype(float)
    market, _ = prepare(TRAIN, END)
    raw_open, volume = market["open_raw"], market["volume"]
    buy_limit, sell_limit = market["upper_limit"], market["lower_limit"]
    quoted = np.isfinite(adjusted_open) & adjusted_open.gt(0)
    quoted &= np.isfinite(raw_open) & raw_open.gt(0) & np.isfinite(volume) & volume.gt(0)
    has_rules = np.isfinite(buy_limit) & np.isfinite(sell_limit)
    fields = {
        "forward_return": adjusted_open.shift(-6).div(adjusted_open.shift(-1)).sub(1),
        "quoted": quoted.shift(-1, fill_value=False) & quoted.shift(-6, fill_value=False),
        "known_limits": has_rules.shift(-1, fill_value=False) & has_rules.shift(-6, fill_value=False),
        "entry_buy_blocked": raw_open.ge(buy_limit).shift(-1, fill_value=False),
        "exit_sell_blocked": raw_open.le(sell_limit).shift(-6, fill_value=False),
    }
    table = pd.DataFrame({key: frame.stack().reindex(index) for key, frame in fields.items()})
    return table, adjusted_open.index


def daily_record(day, active):
    returns = day.loc[active, "forward_return"]
    ic = day.loc[active, SCORES].rank().corrwith(returns.rank())
    spreads = (
        day.loc[active].groupby(["own_bin", "peer_side"])["forward_return"]
        .mean().unstack().reindex(columns=["high", "low"])
        .eval("high - low")
    )
    return dict(
        rows=len(returns), strata=spreads.notna().sum(), ic_diffusion=ic["peer_diffusion"],
        ic_own=ic["own_reversal"], ic_peer=ic["peer_component"],
        ic_diffusion_minus_own=ic["peer_diffusion"] - ic["own_reversal"],
        stratified_spread=spreads.mean(),
    )


def main():
    scores = pd.read_pickle(HERE.parent / "diffusion" / "scores.pkl")
    assert scores.index.is_unique and scores[SCORES[:2]].notna().all().all()
    scores["peer_component"] = scores["peer_diffusion"] - scores["own_reversal"]
    scores["own_bin"] = pd.cut(-scores["own_reversal"], np.linspace(0, 1, 6), labels=False, include_lowest=True)
    peer_order = scores.groupby(["datetime", "own_bin"])["peer_component"].rank(pct=True)
    scores["peer_side"] = np.select([peer_order.le(.2), peer_order.gt(.8)], ["low", "high"], default="middle")
    forward, calendar = labels(scores.index)
    scores = scores.join(forward)
    daily = []
    coverage = []
    for fold, (first, last) in FOLDS.items():
        fold_dates = calendar[(calendar >= first) & (calendar <= last)]
        signals = fold_dates[:-6]
        for i, date in enumerate(signals):
            day = scores.loc[date]
            assert day["fold"].eq(fold).all()
            entry, exit_ = fold_dates[[i + 1, i + 6]]
            keys = dict(fold=fold, phase=i % 5, signal_date=date, entry_date=entry, exit_date=exit_)
            quoted = day["quoted"] & np.isfinite(day["forward_return"])
            known = quoted & day["known_limits"]
            executable = known & ~day["entry_buy_blocked"] & ~day["exit_sell_blocked"]
            coverage.append(dict(**keys, scored=len(day), quoted=quoted.sum(), missing_quote=(~quoted).sum(),
                                 unknown_limits=(quoted & ~known).sum(),
                                 entry_buy_blocked=(known & day["entry_buy_blocked"]).sum(),
                                 exit_sell_blocked=(known & day["exit_sell_blocked"]).sum(),
                                 executable=executable.sum()))
            for sample, mask in (("executable", executable), ("quoted", quoted)):
                daily.append(dict(**keys, sample=sample, **daily_record(day, mask)))
    daily = pd.DataFrame(daily)
    coverage = pd.DataFrame(coverage)
    for fold, group in coverage.groupby("fold"):
        assert len(group) == scores.loc[scores.fold.eq(fold)].index.unique("datetime").size - 6
        for _, phase in group.groupby("phase"):
            assert (phase.entry_date.iloc[1:].to_numpy() >= phase.exit_date.iloc[:-1].to_numpy()).all()
    daily.to_csv(HERE / "daily.csv", index=False)
    coverage.to_csv(HERE / "daily_coverage.csv", index=False)
    groups = daily.groupby(["sample", "fold", "phase"], sort=True)
    estimates = groups.agg(days=("signal_date", "size"), first_signal=("signal_date", "min"),
                           last_signal=("signal_date", "max"), first_entry=("entry_date", "min"),
                           last_exit=("exit_date", "max"), mean_rows=("rows", "mean"),
                           min_strata=("strata", "min"))
    estimates = estimates.join(groups[EFFECTS].mean())
    for effect in EFFECTS:
        estimates[f"{effect}_sign"] = np.sign(estimates[effect]).astype(int)
    estimates.to_csv(HERE / "by_phase.csv")
    fold = daily.groupby(["sample", "fold"])[EFFECTS].mean()
    for effect in EFFECTS:
        signs = estimates[f"{effect}_sign"]
        fold[f"{effect}_positive_phases"] = signs.gt(0).groupby(level=[0, 1]).sum()
        fold[f"{effect}_negative_phases"] = signs.lt(0).groupby(level=[0, 1]).sum()
    fold.to_csv(HERE / "by_fold.csv")


if __name__ == "__main__":
    main()
