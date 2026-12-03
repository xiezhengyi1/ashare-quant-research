"""Lock the A/B decision before calculating the last half or path diagnostics."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PAIRS = {"diffusion": ("peer_diffusion", "own_reversal"),
         "etf": ("breadth_concentration", "plain_sector_momentum")}
LOCK = HERE / "ab_selection.json"


def fingerprints():
    files = [HERE / "PROTOCOL.md", Path(__file__).resolve()]
    for branch in PAIRS:
        files.extend(HERE / branch / name for name in ("design.md", "summary.csv", "replay.py"))
    files.extend([HERE / "etf/continuous_phase0_daily.csv",
                  HERE / "diffusion/continuous_peer_diffusion.csv",
                  HERE / "diffusion/continuous_own_reversal.csv",
                  HERE / "earnings/PROTOCOL.md"])
    return {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def fold_metrics(folds):
    rows = []
    for branch, (main, control) in PAIRS.items():
        with (HERE / branch / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
            frame = pd.DataFrame([r for r in csv.DictReader(file) if r["fold"] in folds])
        frame = frame.astype({"net_return": float, "max_drawdown": float, "phase": int})
        for fold, group in frame.groupby("fold"):
            assert len(group) == 10
            returns = group.pivot(index="phase", columns="model", values="net_return")
            assert list(returns.index) == list(range(5)) and returns.notna().all().all()
            delta = returns[main] - returns[control]
            rows.append(dict(branch=branch, main=main, control=control, fold=fold,
                             main_median=returns[main].median(), control_median=returns[control].median(),
                             paired_median=delta.median(), positive_pairs=int(delta.gt(0).sum()),
                             main_drawdown=group.loc[group.model.eq(main), "max_drawdown"].median(),
                             control_drawdown=group.loc[group.model.eq(control), "max_drawdown"].median()))
    table = pd.DataFrame(rows)
    assert len(table) == len(folds) * len(PAIRS)
    return table


def select():
    ab = fold_metrics("AB")
    ranking = ab.groupby("main").agg(worst=("main_median", "min"), excess=("paired_median", "min"),
                                      median=("main_median", "median")).reset_index()
    ranking = ranking.sort_values(["worst", "excess", "median", "main"], ascending=[False, False, False, True])
    record = dict(utc=datetime.now(timezone.utc).isoformat(), selected=ranking.iloc[0].main,
                  criterion="A/B worst median account return; paired excess only for ties",
                  exclusions={"earnings": "overlapping event study without a comparable cash account"},
                  ranking=ranking.to_dict("records"), training_rows=ab.to_dict("records"), sha256=fingerprints())
    with LOCK.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
    print(ranking.to_string(index=False))


def diagnose():
    record = json.loads(LOCK.read_text(encoding="utf-8"))
    assert record["sha256"] == fingerprints()
    fold_metrics("ABC").to_csv(HERE / "fold_comparison.csv", index=False)
    navs = pd.read_csv(HERE / "etf/continuous_phase0_daily.csv", index_col="date", parse_dates=True)
    for name in PAIRS["diffusion"]:
        data = pd.read_csv(HERE / "diffusion" / f"continuous_{name}.csv", index_col="date", parse_dates=True)
        assert data.index.equals(navs.index)
        navs[name] = data.nav
    assert len(navs) == 368 and navs.index.is_unique and navs.index.is_monotonic_increasing
    assert navs.index.min() == pd.Timestamp("2024-07-01") and navs.index.max() == pd.Timestamp("2025-12-31")
    assert navs.iloc[0].eq(200000).all() and navs.gt(0).all().all()
    daily = navs.div(navs.shift().fillna(200000)).sub(1)
    start_balances = np.vstack([np.full((1, navs.shape[1]), 200000), navs.to_numpy()])
    window = pd.DataFrame(navs.to_numpy()[218:] / start_balances[:-219] - 1,
                          index=navs.index[218:], columns=navs.columns)
    window.insert(0, "window_start", navs.index[:-218])
    window.to_csv(HERE / "rolling_219.csv", index_label="window_end")
    stats = []
    for name in navs:
        best_days = daily[name].nlargest(3)
        rest = daily[name].drop(best_days.index)
        values = window[name]
        stats.append(dict(model=name, observations=len(navs), window_count=len(values),
                          above_50=int(values.ge(.50).sum()), minimum=values.min(), median=values.median(),
                          maximum=values.max(), last=values.iloc[-1],
                          continuous_net=navs[name].iloc[-1]/200000-1, net_ex_best3=(1+rest).prod()-1,
                          best3_dates=" ".join(best_days.index.strftime("%Y-%m-%d"))))
    pd.DataFrame(stats).to_csv(HERE / "path_diagnostics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "diagnose"])
    args = parser.parse_args()
    if args.stage == "select":
        select()
    else:
        diagnose()
