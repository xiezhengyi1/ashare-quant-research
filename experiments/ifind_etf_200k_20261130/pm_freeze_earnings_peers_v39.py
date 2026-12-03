"""Rank same-group ETF peers on turnover before the first training fold."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from .pm_earnings_panel_readiness_v38 import weights
from .stability import FOLDS, digest
from .stability_new_listings_v12 import OUT as TRAIN
from .stability_sector_map import BENCHMARKS


OUT = TRAIN.parent / "official_source_adjudication_v39" / "fixed_peers"
ENDPOINT = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
IFIND_DISPLAY_YUAN = {
    ("510300.SH", "2024-04-11"): 1_884_070_000,
    ("510300.SH", "2024-07-12"): 3_066_850_000,
    ("510500.SH", "2024-04-11"): 1_641_700_000,
    ("510500.SH", "2024-07-12"): 753_020_000,
}


def fetch(code, days):
    digits, market = code.split(".")
    params = dict(secid=f"{1 if market == 'SH' else 0}.{digits}", klt=101, fqt=0,
                  beg=days[0].strftime("%Y%m%d"), end=days[-1].strftime("%Y%m%d"),
                  fields1="f1,f2,f3", fields2="f51,f57")
    url = ENDPOINT + "?" + urlencode(params)
    path = OUT / "raw" / f"{code}.json"
    if not path.exists():
        data = subprocess.check_output(["curl.exe", "-fsSL", "--max-time", "18", url])
        path.write_bytes(data)
    raw = json.loads(path.read_bytes())["data"]
    assert raw["code"] == digits
    pairs = [row.split(",") for row in raw["klines"]]
    dates = pd.DatetimeIndex([date for date, _ in pairs])
    assert dates.is_unique and dates.isin(days).all()
    series = pd.Series([float(amount) for _, amount in pairs], index=dates, name=code).reindex(days)
    return code, series, url, digest(path)


def main():
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    bars_path = TRAIN / "train_bars.csv"
    bars = pd.read_csv(bars_path, header=[0, 1], index_col=0, parse_dates=True)["open"]
    first = FOLDS["2024H2"][0]
    pre = bars.loc[bars.index < first].tail(63)
    assert len(pre) == 63 and pre.index[-1] < pd.Timestamp(first)
    targets = set(weights().fund)
    groups = {label: {codes for entry in group.values() for codes in entry.split()}
              for label, group in BENCHMARKS.items()}
    mapping = {fund: next(label for label, choices in groups.items() if fund.split(".")[0] in choices)
               for fund in sorted(targets)}
    available = {code for label in set(mapping.values()) for code in groups[label]}
    pool = sorted(code for code in pre if code.split(".")[0] in available and pre[code].gt(0).all())
    with ThreadPoolExecutor(max_workers=6) as threads:
        series = list(threads.map(lambda name: fetch(name, pre.index), pool))
    amounts = pd.concat([values for _, values, _, _ in series], axis=1)
    checked = {f"{code} {date}": amounts.at[pd.Timestamp(date), code] - expected
               for (code, date), expected in IFIND_DISPLAY_YUAN.items()}
    assert all(abs(difference) <= 5_000 for difference in checked.values())
    complete = [code for code in pool if amounts[code].gt(0).all()]
    medians = amounts[complete].median()
    detail, coverage = [], []
    for fund, label in mapping.items():
        choices = sorted((c for c in complete if c != fund and c.split(".")[0] in groups[label]),
                         key=lambda c: (-medians[c], c))
        coverage.append(dict(target=fund, asset_group=label, qualifying_peers=len(choices), can_compare=len(choices)>=5))
        for rank, code in enumerate(choices[:5], 1):
            detail.append(dict(target=fund, peer=code, rank=rank, median_daily_turnover_yuan=medians[code],
                               qualifies_for_benchmark=len(choices)>=5))
    outputs = [OUT / name for name in ("turnover_yuan.csv", "peer_ranking.csv", "target_eligibility.csv")]
    amounts.to_csv(outputs[0], index_label="date")
    pd.DataFrame(detail).to_csv(outputs[1], index=False)
    pd.DataFrame(coverage).to_csv(outputs[2], index=False)
    report = dict(
        pre_fold_sessions=len(pre), pre_fold_first=pre.index[0].date().isoformat(),
        pre_fold_last=pre.index[-1].date().isoformat(), holdings_targets=len(targets), cross_checks_yuan=checked,
        number_requested=len(pool), number_with_complete_eligible_turnover=len(complete),
        bar_input_sha256=digest(bars_path), sources={code:{"url":url,"sha256":sha} for code, _, url, sha in series},
        outputs={path.name:digest(path) for path in outputs},
    )
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(pd.DataFrame(coverage).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
