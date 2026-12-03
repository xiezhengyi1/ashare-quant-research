"""Fit and lock the registered low-open entry gate using only 2024–2025."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ROUND13 = ROOT.parent / "round13" / "train"
PEERS = {"000063", "000725", "002281"}
FEATURES = ["opening_gap", "gap_recovery", "first_30m_close_position"]
THRESHOLD = 0.5
BUY_COST = 0.00051
SELL_COST = 0.00101
DATA_COLUMNS = [
    "code", "date", "open", "prev_close", "ma5", "ma20", "action", "limit_up",
    "limit_down", "confirm", "fill", "minute_volume", "high30", "low30",
]


def features(opening, prior_ref, confirm, high30, low30):
    return np.array([
        opening / prior_ref - 1,
        np.clip((confirm - opening) / (prior_ref - opening), 0, 2),
        (confirm - low30) / (high30 - low30) if high30 != low30 else 0.5,
    ])


def sigmoid(logit):
    return np.exp(-np.logaddexp(0, -logit))


def score(opening, prior_ref, confirm, high30, low30, params):
    """Return the fitted probability for a candidate already known to be low-open."""
    inputs = features(opening, prior_ref, confirm, high30, low30)
    return float(sigmoid(((inputs - params["mean"]) / params["scale"])
                         @ params["coefficients"] + params["intercept"]))


def accept_entry(opening, prior_ref, confirm, high30, low30, lock):
    """Apply the sealed score gate after checking the original entry conditions."""
    return (lock["selected_gate"] == "unfiltered"
            or score(opening, prior_ref, confirm, high30, low30, lock["model"])
            >= lock["threshold"])


def load_dates(path, **kwargs):
    frame = pd.read_csv(path, parse_dates=["date"], **kwargs)
    assert frame.date.max() <= pd.Timestamp("2025-12-31")
    return frame


def load_minutes(path):
    return load_dates(path, dtype={"code": str}).assign(
        code=lambda frame: frame.code.str.split(".").str[-1].str.zfill(6),
    )


def load_300308():
    daily_path = ROUND13 / "daily_300308.csv"
    minute_path = ROUND13 / "minute.csv"
    raw_path = ROUND13 / "minute_baostock_sz.300308.csv"
    daily = load_dates(daily_path).assign(code="300308")
    daily["action"] = daily.dividend.ne(0) | daily.multiplier.ne(1)
    raw = load_dates(raw_path, dtype={"time": str})
    ranges = raw[raw.time.str[8:12].between("0935", "1000")].groupby("date").agg(
        high30=("high", "max"), low30=("low", "min"),
    )
    minute = load_dates(minute_path).rename(columns={"volume": "minute_volume"})
    minute = minute.join(ranges, on="date", validate="one_to_one")
    data = daily.merge(minute, on="date", validate="one_to_one")
    assert len(data) == len(daily) == len(minute)
    return data[DATA_COLUMNS], [daily_path, minute_path, raw_path]


def load_peers(daily_path, minute_path, dividend_path):
    daily = load_dates(daily_path, dtype={"code": str})
    daily["code"] = daily.code.str.split(".").str[-1].str.zfill(6)
    daily = daily[daily.tradestatus.eq(1)].sort_values(["code", "date"]).copy()
    actions = pd.read_csv(dividend_path, dtype={"code": str}, parse_dates=["dividOperateDate"])
    assert actions.dividOperateDate.max() <= pd.Timestamp("2025-12-31")
    actions["code"] = actions.code.str.split(".").str[-1].str.zfill(6)
    observed_actions = pd.MultiIndex.from_frame(actions[["code", "dividOperateDate"]])
    ref_changed = daily.prev_close.sub(daily.groupby("code").close.shift()).abs().gt(0.0001)
    daily["action"] = ref_changed | pd.MultiIndex.from_frame(daily[["code", "date"]]).isin(observed_actions)
    daily["index"] = daily.close.div(daily.prev_close).groupby(daily.code).cumprod()
    for period in (5, 20):
        daily[f"ma{period}"] = daily.groupby("code")["index"].transform(
            lambda prices: prices.rolling(period).mean().shift()
        )
    bound = np.where(daily.isST.eq(1), 0.05, 0.10)
    daily["limit_up"] = np.floor(daily.prev_close * (1 + bound) * 100 + 0.5000001) / 100
    daily["limit_down"] = np.floor(daily.prev_close * (1 - bound) * 100 + 0.5000001) / 100
    daily = daily[daily.date.dt.year.ge(2024)]
    minute = load_minutes(minute_path)
    data = daily.merge(minute, on=["code", "date"], validate="one_to_one")
    assert len(data) == len(daily) == len(minute)
    assert set(data.code) == PEERS
    return data[DATA_COLUMNS]


def candidates(data):
    data = data.sort_values(["code", "date"]).copy()
    grouped = data.groupby("code")
    for field in ("date", "fill", "limit_down", "minute_volume"):
        data[f"exit_{field}"] = grouped[field].shift(-5)
    data["holds_across_action"] = pd.concat(
        [grouped.action.shift(-offset).eq(True) for offset in range(1, 6)], axis=1
    ).any(axis=1)
    data["year"] = data.date.dt.year
    rows = data[(data.open < data.prev_close) & (data.ma5 > data.ma20)
                & (data.confirm > data.open)].copy()
    rows[FEATURES] = [features(*row) for row in
                      rows[["open", "prev_close", "confirm", "high30", "low30"]].itertuples(
                          index=False, name=None)]
    rows["shares"] = np.floor((100_000 - 5) / (100 * rows.prev_close * (1 + BUY_COST))) * 100
    rows["entry_fillable"] = (rows.fill.lt(rows.prev_close) & rows.fill.lt(rows.limit_up)
                              & rows.minute_volume.gt(0) & rows.shares.gt(0))
    rows["exit_fillable"] = (rows.exit_fill.gt(rows.exit_limit_down) & rows.exit_minute_volume.gt(0))
    rows["same_year"] = rows.exit_date.dt.year.eq(rows.year)
    rows["labeled"] = (rows.entry_fillable & rows.exit_fillable & rows.same_year
                       & ~rows.holds_across_action)
    labels = rows.loc[rows.labeled]
    buy = labels.shares * labels.fill * (1 + BUY_COST) + 5
    sell = labels.shares * labels.exit_fill * (1 - SELL_COST) - 5
    rows.loc[rows.labeled, "net_return"] = sell.div(buy) - 1
    return rows


def fit(labeled):
    matrix = labeled[FEATURES].to_numpy()
    outcomes = labeled.net_return.gt(0).to_numpy(dtype=float)
    assert np.unique(outcomes).size == 2
    mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
    assert (scale > 0).all()
    design = np.column_stack((np.ones(len(matrix)), (matrix - mean) / scale))
    beta = np.zeros(design.shape[1])
    penalty = np.diag([0, 1, 1, 1])
    # Binomial negative log likelihood plus 0.5 * ||coefficients||² (C=1).
    for iteration in range(100):
        probs = sigmoid(design @ beta)
        gradient = design.T @ (probs - outcomes) + penalty @ beta
        if np.max(np.abs(gradient)) < 1e-9:
            break
        hessian = (design.T * (probs * (1 - probs))) @ design + penalty
        beta -= np.linalg.solve(hessian, gradient)
    assert np.max(np.abs(gradient)) < 1e-9, "Logistic fit did not converge"
    return dict(mean=mean.tolist(), scale=scale.tolist(), coefficients=beta[1:].tolist(),
                intercept=float(beta[0]), iterations=iteration)


def summarize(rows):
    labeled = rows[rows.labeled]
    accepted = labeled[labeled.accepted]
    def outcomes(events):
        return dict(count=len(events),
                    hit_rate=float(events.net_return.gt(0).mean()) if len(events) else None,
                    mean_net_return=float(events.net_return.mean()) if len(events) else None)

    return {
        "candidates": len(rows),
        "candidates_accepted": int(rows.accepted.sum()),
        "candidate_acceptance_rate": float(rows.accepted.mean()),
        "entry_fillable": int(rows.entry_fillable.sum()),
        "entry_fillable_accepted": int((rows.entry_fillable & rows.accepted).sum()),
        "entry_fillable_cross_year_or_no_exit_date": int((rows.entry_fillable & ~rows.same_year).sum()),
        "entry_fillable_holds_across_action_same_year": int(
            (rows.entry_fillable & rows.same_year & rows.holds_across_action).sum()),
        "entry_fillable_exit_unfillable_same_year_no_action": int(
            (rows.entry_fillable & rows.same_year & ~rows.holds_across_action & ~rows.exit_fillable).sum()),
        "labeled_acceptance_rate": len(accepted) / len(labeled) if len(labeled) else None,
        "all_labeled": outcomes(labeled),
        "accepted_labeled": outcomes(accepted),
        "excluded_labeled": outcomes(labeled[~labeled.accepted]),
    }


def report(lock):
    registered = lock["scope"] == "registered_four_stock_panel"
    title = "固定四股入场评分" if registered else "中际旭创单股诊断"
    judgment = "2025 年时间验证裁决" if registered else "单股样本按相同规则的裁决"
    gate = "启用入场评分" if lock["selected_gate"] == "logistic" else "保留原入场"
    lines = [
        f"# {title}", "",
        f"{judgment}为**{gate}**。表中各年的概率均由仅用 2024 年拟合的模型计算，"
        "命中指五日净收益严格大于零。", "",
        "| 样本 | 信号 | 信号通过率 | 买点可成交 | 有标签 | 通过且有标签 | 标签通过率 | 全部命中率 | 通过命中率 | 全部平均净收益 | 通过平均净收益 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def pct(value):
        return f"{value:.2%}" if value is not None else "—"

    for name, row in {**lock["annual"], **lock["by_year_stock"]}.items():
        baseline, accepted = row["all_labeled"], row["accepted_labeled"]
        values = [
            name, row["candidates"], pct(row["candidate_acceptance_rate"]),
            row["entry_fillable"], baseline["count"], accepted["count"],
            pct(row["labeled_acceptance_rate"]), pct(baseline["hit_rate"]),
            pct(accepted["hit_rate"]), pct(baseline["mean_net_return"]),
            pct(accepted["mean_net_return"]),
        ]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    validation = lock["annual"]["2025"]
    baseline = validation["all_labeled"]
    accepted = validation["accepted_labeled"]
    lines.extend(["", f"2025 年有标签的事件通过 {accepted['count']} 个，"
                  f"排除 {validation['excluded_labeled']['count']} 个。"])
    if accepted["count"]:
        hit_delta = (accepted["hit_rate"] - baseline["hit_rate"]) * 100
        net_delta = (accepted["mean_net_return"] - baseline["mean_net_return"]) * 100
        lines.append(f"通过组相对全部组的命中率变化为 {hit_delta:+.2f} 个百分点，"
                     f"五日平均净收益变化为 {net_delta:+.2f} 个百分点。")
    lines.extend([
        "", "信号使用当日实际低开、昨 MA5 高于昨 MA20、10:00 确认价高于开盘价。",
        "昨收参考价与开盘、确认及首半小时高低价使用原始价格，均线基于除权连续价格。",
        "评分时只使用截至 10:00 已知的数据，10:05 价格及区间量仅用于检验成交和生成标签。", "",
        "用 10 万元按昨收参考价和买入费用预算整手股数；在后续第 5 个股票交易日按 10:05 价格卖出。",
        "收益以含买费的投入为分母。双边每笔佣金 5 元，另计单边滑点 0.05%、过户费 0.001% 和卖出印花税 0.05%。",
        "剔除买卖点不可成交、入场后至退出日遇到除权除息、退出跨年或缺同年到期价格的信号。",
        "进出成交价用对应五分钟区间的开盘价近似。", "",
        "模型对有标签事件标准化后拟合无惩罚截距、L2 惩罚系数的逻辑回归，C 固定为 1。",
        "若 2025 年至少 10 个有标签事件通过、至少一个被排除且通过组平均净收益高于全部组，"
        "则用两年样本重新拟合并封存，阈值为 0.5。", "",
    ])
    return "\n".join(lines)


def train(data, paths, output, scope):
    rows = candidates(data)
    labeled = rows[rows.labeled]
    fitted = fit(labeled[labeled.year == 2024])
    rows["score"] = [score(*row, fitted) for row in
                     rows[["open", "prev_close", "confirm", "high30", "low30"]].itertuples(
                         index=False, name=None)]
    rows["accepted"] = rows.score.ge(THRESHOLD)
    annual = {str(year): summarize(events) for year, events in rows.groupby("year")}
    by_stock = {f"{year}/{code}": summarize(events)
                for (year, code), events in rows.groupby(["year", "code"])}
    validation = annual["2025"]
    accepted = validation["accepted_labeled"]
    baseline = validation["all_labeled"]
    passes = (accepted["count"] >= 10 and validation["excluded_labeled"]["count"] > 0
              and accepted["mean_net_return"] > baseline["mean_net_return"])
    lock = {
        "scope": scope,
        "stocks": sorted(data.code.unique()),
        "input_date_range": [data.date.min().date().isoformat(), data.date.max().date().isoformat()],
        "selected_gate": "logistic" if passes else "unfiltered",
        "features": FEATURES, "threshold": THRESHOLD, "C": 1,
        "label": {"holding_stock_sessions": 5, "buy_cost_rate": BUY_COST,
                  "sell_cost_rate": SELL_COST, "commission_per_order": 5,
                  "budget": 100_000, "entry_limit": "prior_close_reference",
                  "exclude_actions_after_buy_through_exit": True,
                  "exclude_labels_crossing_calendar_year": True},
        "selection": "2025 accepted >=10, excluded >0, accepted net mean > all labeled net mean",
        "final_fit_years": [2024, 2025] if passes else [],
        "model": fit(labeled) if passes else None,
        "validation_model_fitted_on_2024": fitted,
        "annual": annual, "by_year_stock": by_stock,
        "sha256": {path.resolve().relative_to(ROOT.parent).as_posix():
                   hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "candidates.csv", index=False)
    (output / "lock.json").write_text(json.dumps(lock, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(report(lock), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--peer-daily", type=Path)
    scope.add_argument("--300308-only", action="store_true", dest="single")
    parser.add_argument("--peer-minutes", type=Path)
    parser.add_argument("--peer-dividends", type=Path)
    args = parser.parse_args()
    data, paths = load_300308()
    if args.single:
        train(data, [*paths, Path(__file__), ROOT / "PROTOCOL.md"], ROOT / "train" / "300308_only",
              "single_stock_diagnostic")
    else:
        assert args.peer_minutes is not None and args.peer_dividends is not None
        peers = load_peers(args.peer_daily, args.peer_minutes, args.peer_dividends)
        train(pd.concat([data, peers]), [*paths, args.peer_daily, args.peer_minutes, args.peer_dividends,
                                        Path(__file__), ROOT / "PROTOCOL.md"],
              ROOT / "train", "registered_four_stock_panel")


if __name__ == "__main__":
    main()
