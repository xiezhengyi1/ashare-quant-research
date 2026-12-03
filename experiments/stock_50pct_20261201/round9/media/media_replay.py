import argparse
import re
import sys
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
sys.path.insert(0, str(EXPERIMENT / "round7" / "etfconfirm"))

from runner import BOND, FOLDS, MODELS, POOL, RISK, TRAIN_INPUTS, account, load


TRAIN_NEWS = HERE.parent / "news" / "media_train.csv"
EQUITY = [code for code in RISK if code != "518880.SH"]
POSITIVE = "超预期 好于预期 降息 降准 净流入 资金流入 放量上涨 走强 反弹 回升 企稳 回暖 创新高".split()
NEGATIVE = "不及预期 低于预期 加息 净流出 资金流出 放量下跌 走弱 跳水 暴跌 下跌 下挫 创新低 违约 衰退 抛售".split()
POLARITY = {**dict.fromkeys(POSITIVE, 1), **dict.fromkeys(NEGATIVE, -1)}
TERMS = re.compile("|".join(sorted(POLARITY, key=len, reverse=True)))
NEGATION = re.compile("未|没有|并未|未能|不会|不再")
MARKET = re.compile(
    "股市|股指|股指期货|股价|股票|沪指|上证|深成指|创业板|恒指|港股|美股|日股|"
    "A股|a股|指数|标普|纳指|道指|日经|两市|北向|央行|美联储|利率|降准|通胀|"
    "CPI|PMI|GDP|经济|债市|债券|财政|货币政策|就业"
)
BREAKS = re.compile(r"[，。！？；、：,.!?;:\s]+")
DAYS = tuple(pd.Timedelta(days=n) for n in range(1, 4))


def headline_score(headline):
    votes = []
    for clause in BREAKS.split(headline):
        if not MARKET.search(clause):
            continue
        for match in TERMS.finditer(clause):
            preceding = re.findall(r"[\u4e00-\u9fff]", clause[:match.start()])
            multiplier = -1 if NEGATION.search("".join(preceding[-3:])) else 1
            votes.append(POLARITY[match.group()] * multiplier)
    net = sum(votes)
    return bool(votes), (net > 0) - (net < 0)


def news_signals(path, sessions):
    rows = pd.read_csv(path, usecols=["published", "headline", "source"], encoding="utf-8-sig")
    rows["date"] = pd.to_datetime(rows["published"], format="mixed").dt.normalize()
    rows["key"] = rows["headline"].str.casefold().str.replace(r"[^\w]+|_", "", regex=True)
    by_date = {}
    for row in rows.sort_values(["published", "source"]).itertuples():
        by_date.setdefault(row.date, {}).setdefault(row.key, headline_score(row.headline))

    results = []
    for session in sessions:
        day_rows = [by_date.get(session - delta, {}) for delta in DAYS]
        unique = {}
        for titles in day_rows:
            for key, score in titles.items():
                unique.setdefault(key, score)
        matched = sum(hit for hit, vote in unique.values())
        votes = [vote for _, vote in unique.values() if vote]
        mean = sum(votes) / len(votes) if votes else float("nan")
        if not unique:
            state = "no_titles"
        elif not matched:
            state = "no_match"
        elif not votes:
            state = "title_votes_cancel"
        elif mean <= -1 / 3:
            state = "risk_down"
        elif mean >= 1 / 3:
            state = "risk_up"
        else:
            state = "mixed"
        results.append((sum(map(bool, day_rows)), len(unique), matched, len(votes), mean, state))
    return pd.DataFrame(results, index=sessions,
                        columns=["headline_days", "titles", "matched", "directional", "score", "state"])


def weights_by_model(data, news):
    _, _, volumes, _, splits, _, levels = data
    split_factors = pd.DataFrame(1., index=volumes.index, columns=POOL)
    for split in splits:
        split_factors.loc[split.effective_date, split.code] *= split.ratio
    comparable_volume = volumes.div(split_factors.cumprod())[RISK]
    liquid = comparable_volume.rolling(5).mean().ge(
        comparable_volume.shift(5).rolling(20).mean()
    )
    prices = levels[RISK]
    price_gate = sum(prices.gt(prices.shift(n)).astype(int) for n in (21, 63, 105))
    base = .0825 * price_gate * (0.5 + 0.5 * liquid)
    primary = base.copy()
    scale = news["state"].map({"risk_down": .5, "risk_up": 1.25}).fillna(1.)
    primary[EQUITY] = base[EQUITY].mul(scale, axis=0).clip(upper=.2475)
    weights = {}
    for model, target in (("primary", primary), ("control", base)):
        target[BOND] = .99 - target.sum(axis=1)
        weights[model] = target.loc[:, list(POOL)]
    return weights


def run(inputs, news_path, folds, phases, output, sessions=None, save_ledgers=False):
    data = load(inputs)
    news = news_signals(news_path, data[1].index)
    weights = weights_by_model(data, news)
    rows = []
    coverage = []
    for fold, window in folds.items():
        dates = data[1].loc[window[0]:window[1]].index[:sessions]
        for phase in phases:
            decisions = dates[phase::5]
            signals = news.loc[decisions].copy()
            signals["changed_equity_target"] = weights["primary"].loc[decisions, EQUITY].ne(
                weights["control"].loc[decisions, EQUITY]
            ).any(axis=1)
            signals["has_next_open_in_window"] = decisions < dates[-1]
            signals = signals.rename_axis("decision_date").reset_index()
            coverage.append(signals.assign(fold=fold, phase=phase))
            for model in MODELS:
                metrics, ledger = account(data, weights[model], window, phase, sessions)
                rows.append(dict(model=model, fold=fold, phase=phase, **metrics))
                if save_ledgers:
                    for name, table in ledger.items():
                        path = output.with_name(f"{output.stem}_{fold}_{model}_{phase}_{name}.csv")
                        table.to_csv(path, index=name in ("daily", "positions"))
    pd.DataFrame(rows).to_csv(output, index=False)
    pd.concat(coverage, ignore_index=True).to_csv(
        output.with_name(f"{output.stem}_news_coverage.csv"), index=False
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ab", "c"):
        command = commands.add_parser(name)
        command.add_argument("--news", type=Path, default=TRAIN_NEWS)
        command.add_argument("--output", type=Path, default=HERE / f"{name}.csv")
    window = commands.add_parser("window")
    window.add_argument("--inputs", type=Path, required=True)
    window.add_argument("--news", type=Path, required=True)
    window.add_argument("--start", required=True)
    window.add_argument("--end", required=True)
    window.add_argument("--fold", required=True)
    window.add_argument("--sessions", type=int)
    window.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "window":
        run(args.inputs, args.news, {args.fold: (args.start, args.end)}, (0,), args.output,
            sessions=args.sessions, save_ledgers=True)
    else:
        folds = ("A", "B") if args.command == "ab" else ("C",)
        run(TRAIN_INPUTS, args.news, {fold: FOLDS[fold] for fold in folds}, range(5),
            args.output, save_ledgers=args.command == "c")


if __name__ == "__main__":
    main()
