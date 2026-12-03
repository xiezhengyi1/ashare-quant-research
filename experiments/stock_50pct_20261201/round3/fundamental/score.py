"""Build deterministic cash-distribution scores from a bounded market provider."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
TRAIN_PROVIDER = EXPERIMENT / "data_audit/train_csi800_2023_2025"
TRAIN_EVENTS = EXPERIMENT / "round2/data/dividends_2024_2025.csv"
MODELS = ("pit_cash_yield", "pit_cash_repeat", "pit_cash_low_vol", "pit_cash_recent")
FOLD_ENDS = {"A": "2024-12-31", "B": "2025-06-30", "C": "2025-12-31"}
TRAIN_BEGIN = "2024-07-01"
TRAIN_END = FOLD_ENDS["C"]


def load_market(provider, end, models):
    calendar = pd.DatetimeIndex(
        pd.read_csv(provider / "calendars/day.txt", header=None, parse_dates=[0])[0],
        name="datetime",
    )
    calendar = calendar[calendar <= end]
    intervals = pd.read_csv(
        provider / "instruments/csi800_pit.txt",
        sep="\t",
        names=["instrument", "start", "end"],
        parse_dates=["start", "end"],
    )
    intervals = intervals[intervals["start"] <= end]
    codes = pd.Index(sorted(intervals.instrument.unique()), name="instrument")
    membership = pd.DataFrame(False, index=calendar, columns=codes)
    for code, begin, finish in intervals.itertuples(index=False, name=None):
        membership.loc[begin:finish, code] = True

    market = {}
    for field in ("close", "factor", "volume", "amount"):
        matrix = np.full(membership.shape, np.nan, dtype=np.float32)
        for column, code in enumerate(codes):
            path = provider / "features" / code.lower() / f"{field}.day.bin"
            with path.open("rb") as source:
                offset = int(np.fromfile(source, dtype="<f4", count=1)[0])
                values = np.fromfile(source, dtype="<f4", count=max(len(calendar) - offset, 0))
            matrix[offset : offset + len(values), column] = values
        market[field] = pd.DataFrame(matrix, index=calendar, columns=codes)

    traded = market["close"].gt(0) & market["volume"].gt(0)
    raw_close = market["close"].div(market["factor"]).where(traded & market["factor"].gt(0))
    liquid = market["amount"].rolling(20, min_periods=20).median().ge(50_000)
    eligible = membership & raw_close.notna() & traded.cumsum().ge(120) & liquid
    volatility = None
    if "pit_cash_low_vol" in models:
        volatility = market["close"].where(traded).pct_change(fill_method=None).rolling(60).std()
    return raw_close, eligible, volatility


def load_events(paths, dates, raw_close):
    notice = "NOTICE_DATE"
    record = "EQUITY_RECORD_DATE"
    ex_date = "EX_DIVIDEND_DATE"
    cash = "PRETAX_BONUS_RMB"
    status = "ASSIGN_PROGRESS"
    security = "SECUCODE"
    fields = [security, "REPORT_DATE", notice, record, ex_date, cash, status]
    pieces = []
    for path in paths:
        source = pd.read_csv(path, usecols=fields, parse_dates=[notice, record, ex_date])
        source = source[source[ex_date].between(dates.min(), dates.max())]
        pieces.append(source)
    events = pd.concat(pieces, ignore_index=True).drop_duplicates()
    events = events[
        events[cash].gt(0)
        & events[status].eq("实施分配")
        & events[notice].le(events[ex_date])
        & events[record].le(events[ex_date])
    ].copy()
    events["instrument"] = events[security].str[-2:] + events[security].str[:6]
    events = events[events.instrument.isin(raw_close.columns)]
    keys = ["instrument", ex_date, "REPORT_DATE"]
    if events.duplicated(keys).any():
        raise ValueError("Multiple nonidentical archived cash events share a security, ex-date and report date")

    yields = pd.DataFrame(0.0, index=dates, columns=raw_close.columns)
    counts = yields.copy()
    for name, stock_events in events.groupby("instrument", sort=False):
        prices = raw_close[name].dropna()
        event_dates = pd.DatetimeIndex(stock_events[ex_date])
        prior = prices.reindex(
            event_dates - pd.Timedelta(days=1),
            method="ffill",
            tolerance=pd.Timedelta(days=14),
        )
        values = stock_events[cash].to_numpy() / 10 / prior.to_numpy()
        admitted = pd.Series(values, index=event_dates).dropna()
        yields.loc[admitted.index.unique(), name] = admitted.groupby(level=0).sum()
        counts.loc[admitted.index.unique(), name] = admitted.groupby(level=0).size()
    return yields, counts


def score(provider, event_paths, begin, end, models):
    raw_close, eligible, volatility = load_market(provider, pd.Timestamp(end), models)
    calendar = eligible.index
    days = pd.date_range(calendar.min(), calendar.max(), name="datetime")
    event_yield, event_count = load_events(event_paths, days, raw_close)
    observed_yield = event_yield.shift(1, fill_value=0)
    cash180 = observed_yield.rolling(180).sum().reindex(calendar)
    eligible &= cash180.gt(0)

    def rank(values, mask=eligible):
        return values.where(mask).rank(axis=1, pct=True)

    ranks = {}
    for model in models:
        if model == "pit_cash_yield":
            ranks[model] = rank(cash180)
        elif model == "pit_cash_repeat":
            count180 = event_count.shift(1, fill_value=0).rolling(180).sum().reindex(calendar)
            ranks[model] = 0.75 * rank(count180) + 0.25 * rank(cash180)
        elif model == "pit_cash_low_vol":
            model_eligible = eligible & volatility.notna()
            ranks[model] = 0.40 * rank(cash180, model_eligible) + 0.60 * rank(-volatility, model_eligible)
        elif model == "pit_cash_recent":
            recent = sum(
                (30 - lag) / 30 * observed_yield.shift(lag, fill_value=0)
                for lag in range(30)
            ).reindex(calendar)
            ranks[model] = rank(recent, eligible & recent.gt(0))
    frame = pd.DataFrame(
        {model: values.loc[begin:end].stack().dropna() for model, values in ranks.items()},
        dtype=np.float32,
    ).sort_index()
    dates = calendar[(calendar >= begin) & (calendar <= end)]
    if len(models) == 1:
        missing_dates = dates.difference(frame.index.get_level_values("datetime"))
        missing_index = pd.MultiIndex.from_product(
            [missing_dates, raw_close.columns[:1]], names=frame.index.names
        )
        frame = frame.reindex(frame.index.union(missing_index))
    exposure = pd.MultiIndex.from_product([dates, models], names=["date", "model"]).to_frame(index=False)
    exposure["exposure"] = 1.0
    return frame, exposure


def train():
    frame, exposure = score(TRAIN_PROVIDER, [TRAIN_EVENTS], TRAIN_BEGIN, TRAIN_END, MODELS)
    dates = frame.index.get_level_values("datetime")
    frame["fold"] = np.select(
        [dates <= FOLD_ENDS["A"], dates <= FOLD_ENDS["B"]],
        ["A", "B"],
        default="C",
    )
    frame.to_pickle(HERE / "train_scores.pkl")
    exposure.to_csv(HERE / "exposure.csv", index=False)
    counts = frame.groupby(level="datetime").count()[list(MODELS)]
    counts.to_csv(HERE / "train_score_coverage.csv")
    print(counts.agg(["min", "median", "max"]).to_string())


def infer(args):
    frame, exposure = score(args.provider, args.events, args.begin, args.end, (args.model,))
    frame["fold"] = "TEST"
    frame.to_pickle(HERE / "inference_scores.pkl")
    exposure.to_csv(HERE / "test_exposure.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    inference = commands.add_parser("infer")
    inference.add_argument("--model", required=True, choices=MODELS)
    inference.add_argument("--provider", required=True, type=Path)
    inference.add_argument("--events", required=True, type=Path, nargs="+")
    inference.add_argument("--begin", required=True)
    inference.add_argument("--end", required=True)
    args = parser.parse_args()
    if args.command == "train":
        train()
    else:
        infer(args)


if __name__ == "__main__":
    main()
