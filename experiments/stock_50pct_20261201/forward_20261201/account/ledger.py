"""Append-only forward paper accounts, with Shanghai session cutoffs."""
import argparse
import base64
from dataclasses import asdict
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .. import registration, session_calendar
from experiments.stock_50pct_20261201.round2.share_book import (
    ShareDistribution, StockConfig, run_share_portfolio, supported_stock,
)
from quantlab.core.fund_dividends import CashDistribution

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")
MODELS = ("peer_diffusion", "own_reversal")
CONFIG = StockConfig(max_weight=.095, gross_limit=.95)
MAX_SESSIONS = 219
SIGNAL_BUILDER = HERE.parent / "signals/build.py"
EXECUTION_COUNTS = ("blocked_missing", "blocked_limit", "forced_blocked", "buy_below_min_lot",
                    "sell_below_min_lot", "buy_cash_or_cap_blocked")
FIELDS = ("open", "close", "volume", "factor", "upper_limit", "lower_limit")
SOURCES = (
    Path(__file__).resolve(),
    HERE.parent / "registration.py",
    HERE.parent / "session_calendar.py",
    HERE.parents[1] / "round2/share_book.py",
    HERE.parents[1] / "execution_audit/stock_book.py",
    HERE.parents[1] / "execution_audit/strict_share_portfolio.py",
    *(REPO / "quantlab/core" / name for name in (
        "backtest_actions.py", "fund_dividends.py", "stock_dividend_tax.py",
    )),
)


def now():
    return datetime.now(SHANGHAI)


def cutoff(day, hour, minute=0):
    return datetime.combine(date.fromisoformat(day), time(hour, minute), SHANGHAI)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"


def freeze(path):
    data = path.read_bytes()
    return {"sha256": digest(data), "base64": base64.b64encode(data).decode()}


def thaw(record):
    data = base64.b64decode(record["base64"], validate=True)
    require(digest(data) == record["sha256"], "frozen artifact hash mismatch")
    return data


def read(path):
    return json.loads(path.read_bytes())


def publish(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    with lock.open("x"):
        pass
    try:
        require(not path.exists(), f"record already published: {path}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(encoded(record))
        try:
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    finally:
        lock.unlink()
    return record


def rules(protocol):
    return {
        "protocol": freeze(protocol),
        "registration": freeze(registration.RECORD),
        "implementation": {str(p.relative_to(REPO).as_posix()): digest(p.read_bytes()) for p in SOURCES},
        "models": list(MODELS), "phase": 0, "top_k": 10, "rotation_days": 5, "n_drop": 2,
        "stock_config": asdict(CONFIG),
    }


def init(root, start, protocol):
    experiment = registration.check()
    first = session_calendar.next_session(start)
    require(experiment["signal_anchor"] == start
            and datetime.fromisoformat(experiment["earliest_execution"]).date().isoformat() == first
            and protocol.resolve() == HERE.parent / "PROTOCOL.md", "registration does not match the account anchor")
    path = root / "genesis.json"
    frozen = rules(protocol)
    if path.exists():
        existing = read(path)
        require((existing["start"], existing["rules"]) == (start, frozen), "genesis differs")
        return existing
    require(cutoff(start, 15) <= now() < cutoff(first, 9, 15), "account registration is outside the sealing window")
    return publish(path, {
        "registered_at": now().isoformat(), "timezone": "Asia/Shanghai", "start": start,
        "first_execution": first, "latest_first_signal_seal": cutoff(first, 9, 15).isoformat(),
        "accounts": {model: {"cash": CONFIG.initial_cash, "positions": {}, "locked_positions": {},
                             "cumulative_execution_counts": {}} for model in MODELS},
        "rules": frozen,
    })


def genesis(root):
    record = read(root / "genesis.json")
    require(registration.HERE.joinpath("PROTOCOL.md").read_bytes() == thaw(record["rules"]["protocol"]),
            "experiment protocol changed")
    require(registration.RECORD.read_bytes() == thaw(record["rules"]["registration"]),
            "experiment registration changed")
    for source, expected in record["rules"]["implementation"].items():
        require(digest((REPO / source).read_bytes()) == expected, f"frozen implementation changed: {source}")
    return record


def parse_signals(bundle, day):
    status = json.loads(thaw(bundle["status.json"]))
    require(status["signal_date"] == day, "signal status date differs from intent")
    for name in ("rankings.csv", "eligible.csv"):
        require(status["outputs"][name] == bundle[name]["sha256"], f"signal output hash mismatch: {name}")
    table = pd.read_csv(BytesIO(thaw(bundle["rankings.csv"])))
    eligible = pd.read_csv(BytesIO(thaw(bundle["eligible.csv"])))
    names = eligible.symbol.tolist()
    require(len(names) == len(set(names)) and all(supported_stock(s) for s in names),
            "invalid eligible universe")
    require(status["status"] in ("ready", "no_candidates"), "signal data not ready")
    require((status["status"] == "ready") == bool(names), "signal status differs from eligible universe")
    require(table.signal_date.eq(day).all() and not table.duplicated(["model", "symbol"]).any()
            and set(table.model).issubset(MODELS) and np.isfinite(table.score.astype(float)).all(),
            "invalid rankings")
    for model in MODELS:
        require(set(table.loc[table.model.eq(model), "symbol"]) == set(names), f"incomplete ranking: {model}")
    return table, names


def seal(root, day, execute, signal_dir):
    registered = genesis(root)
    path = root / "intents" / f"{day}.json"
    bundle = {name: freeze(signal_dir / name) for name in ("status.json", "rankings.csv", "eligible.csv")}
    table, names = parse_signals(bundle, day)
    if path.exists():
        existing = read(path)
        require((existing["execute"], existing["signals"]) == (execute, bundle), "sealed intent differs")
        return existing
    previous = sorted((root / "intents").glob("*.json"))
    builder_hash = digest(SIGNAL_BUILDER.read_bytes())
    require(json.loads(thaw(bundle["status.json"]))["signal_builder_sha256"] == builder_hash,
            "signal builder hash differs from status")
    require(not previous or read(previous[0])["signal_builder_sha256"] == builder_hash,
            "signal builder differs from first sealed version")
    require(len(previous) < MAX_SESSIONS, "forward observation is complete")
    expected = read(previous[-1])["execute"] if previous else registered["start"]
    require(day == expected and execute == session_calendar.next_session(day),
            "session chain must start on registration date and use the next exchange session")
    require(not previous or (root / "settlements" / f"{day}.json").exists(),
            "settle the previous intent before freezing the next signal")
    timestamp = now()
    require(cutoff(day, 15) <= timestamp < cutoff(execute, 9, 15), "intent is outside the sealing window")
    return publish(path, {
        "sealed_at": timestamp.isoformat(), "signal_date": day, "execute": execute,
        "genesis_sha256": digest((root / "genesis.json").read_bytes()),
        "signal_builder_sha256": builder_hash,
        "calendar": {p.name: freeze(p) for p in {session_calendar.month_path(date.fromisoformat(value))
                                                for value in (day, execute)}},
        "signals": bundle, "signal_index": len(previous), "rotate": len(previous) % 5 == 0,
        "eligible_count": len(names), "ranking_rows": len(table),
    })


def load_market(artifact, session):
    data = json.loads(thaw(artifact))
    require(data["session"] == session and data["source"].strip(), "wrong market session or missing provenance")
    quotes = pd.DataFrame(data["quotes"], columns=("symbol", *FIELDS)).set_index("symbol")
    require(quotes.index.is_unique and all(supported_stock(s) for s in quotes.index), "invalid quote symbols")
    quotes = quotes.astype(float)
    require(not (quotes.volume < 0).any() and not (quotes.factor <= 0).any()
            and not (quotes.open <= 0).any() and not (quotes.close <= 0).any()
            and not ((quotes.lower_limit <= 0) & np.isfinite(quotes.lower_limit)).any()
            and not (quotes.upper_limit < quotes.lower_limit).any(), "invalid market quote")
    cash_actions = [CashDistribution(**row) for row in data["cash_distributions"]]
    share_actions = [ShareDistribution(**row) for row in data["share_distributions"]]
    for event in cash_actions + share_actions:
        require(event.record_date == session and event.record_date < event.ex_date
                and supported_stock(event.code), "actions must be supplied on the record session")
    for event in cash_actions:
        require(event.payment_date >= event.ex_date and event.per_share > 0, "invalid cash distribution")
    for event in share_actions:
        require(event.listing_date is not None and event.listing_date >= event.ex_date,
                "verified listing date required")
    require(len(set(cash_actions)) == len(cash_actions) and len(set(share_actions)) == len(share_actions),
            "duplicate distributions")
    return quotes, cash_actions, share_actions


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=10))


def cash_accounts(session):
    zero = dict(market_value=0.0, receivable=0.0, dividend_cash=0.0, tax_liability=0.0,
                tax_paid=0.0, holdings=0, stock_receivable=0.0)
    return {model: {
        "balances": dict(date=session, nav=CONFIG.initial_cash, cash=CONFIG.initial_cash, **zero),
        "positions": {}, "locked_positions": {}, "action_blocks": [], "unresolved_actions": [],
        "cumulative_execution_counts": dict.fromkeys(EXECUTION_COUNTS, 0),
        "session_execution_counts": dict.fromkeys(EXECUTION_COUNTS, 0),
        "trades": [], "dividends": [], "share_journal": [], "tax_journal": [],
    } for model in MODELS}


def settle(root, session, market):
    registered = genesis(root)
    path = root / "settlements" / f"{session}.json"
    current = freeze(market)
    if path.exists():
        existing = read(path)
        require(existing["market"] == current, "session already settled with different market evidence")
        return existing
    require(now() >= cutoff(session, 15), "closing and market evidence are unavailable before close")
    intents = [(p, read(p)) for p in sorted((root / "intents").glob("*.json"))]
    require(intents and intents[-1][1]["execute"] == session, "no sealed intent for session")
    quotes, eligibility, predictions, dividends, distributions = {}, {}, [], [], []
    previous_accounts = registered["accounts"]
    previous_settlements = []
    genesis_hash = digest((root / "genesis.json").read_bytes())
    for number, (intent_path, intent) in enumerate(intents):
        day, execute = intent["signal_date"], intent["execute"]
        require(intent["signal_index"] == number and intent["genesis_sha256"] == genesis_hash
                and cutoff(day, 15) <= datetime.fromisoformat(intent["sealed_at"]) < cutoff(execute, 9, 15),
                "invalid intent chronology or genesis")
        for month, artifact in intent["calendar"].items():
            require(session_calendar.DIRECTORY.joinpath(month).read_bytes() == thaw(artifact),
                    "sealed month calendar changed")
        history = current
        if execute != session:
            prior = read(root / "settlements" / f"{execute}.json")
            require(prior["intent_sha256"] == digest(intent_path.read_bytes()), "prior intent was modified")
            history = prior["market"]
            previous_accounts = prior["accounts"]
            previous_settlements.append(prior)
        price_frame, cash_actions, share_actions = load_market(history, execute)
        quotes[execute] = price_frame
        dividends.extend(cash_actions)
        distributions.extend(share_actions)
        table, eligibility[day] = parse_signals(intent["signals"], day)
        predictions.append(table)
    dates = pd.to_datetime([registered["start"], *quotes])
    codes = sorted({code for names in eligibility.values() for code in names}
                   | {event.code for event in dividends + distributions})
    settlement = {"session": session, "session_number": len(intents), "settled_at": now().isoformat(),
                  "intent_sha256": digest(intents[-1][0].read_bytes()), "market": current}
    if not codes:
        return publish(path, dict(settlement, accounts=cash_accounts(session)))
    frames = [pd.DataFrame([quotes[day][field].reindex(codes) if day in quotes else
                            pd.Series(np.nan, index=codes) for day in dates.strftime("%Y-%m-%d")],
                           index=dates, columns=codes) for field in FIELDS]
    opened, closed, volume, factors, upper, lower = frames
    allowed = pd.DataFrame([[code in set(eligibility.get(day, ())) for code in codes]
                            for day in dates.strftime("%Y-%m-%d")], index=dates, columns=codes)
    wide = pd.concat(predictions).pivot(index=["signal_date", "symbol"], columns="model", values="score")
    wide.index = wide.index.set_names(["datetime", "instrument"])
    wide.index = pd.MultiIndex.from_arrays([pd.to_datetime(wide.index.get_level_values(0)),
                                           wide.index.get_level_values(1)], names=wide.index.names)
    # The ledger uses prediction endpoints to define its date range.
    endpoints = pd.MultiIndex.from_product([dates[[0, -1]], [codes[0]]],
                                           names=wide.index.names)
    wide = wide.reindex(wide.index.union(endpoints)).reindex(columns=MODELS)
    wide["fold"] = "forward"
    accounts = {}
    for model in MODELS:
        masked_open = opened.copy()
        for prior in previous_settlements:
            masked_open.loc[prior["session"], prior["accounts"][model]["action_blocks"]] = np.nan
        result = run_share_portfolio(wide, masked_open, closed, volume, factors, allowed,
                                     upper, lower, dividends, model, "forward", config=CONFIG,
                                     share_distributions=distributions)
        anomalies = result["unresolved_actions"]
        anomalies = anomalies.loc[anomalies.date.eq(session)] if not anomalies.empty else anomalies
        uncertain = set(anomalies.loc[(anomalies.factor_ratio - 1).abs().gt(.001), "code"]) if not anomalies.empty else set()
        held = set(previous_accounts[model]["positions"]) | set(previous_accounts[model]["locked_positions"])
        missing_factors = {code for code in held if pd.isna(factors.at[dates[-1], code])}
        action_blocks = sorted(uncertain | missing_factors)
        if action_blocks:
            masked_open.loc[session, action_blocks] = np.nan
            result = run_share_portfolio(wide, masked_open, closed, volume, factors, allowed,
                                         upper, lower, dividends, model, "forward", config=CONFIG,
                                         share_distributions=distributions)
        balances = records(result["daily"].reset_index())
        require(all(balance == prior["accounts"][model]["balances"]
                    for balance, prior in zip(balances[1:-1], previous_settlements)),
                "replay changed historical balances")
        position = result["positions"].iloc[-1]
        share_journal = result["share_journal"]
        locked = (share_journal.loc[share_journal.kind.eq("accrue")].groupby("code").shares.sum()
                  .subtract(share_journal.loc[share_journal.kind.eq("list")].groupby("code").shares.sum(),
                            fill_value=0))
        totals = {key: result["metrics"][key] for key in EXECUTION_COUNTS}
        accounts[model] = {
            "balances": balances[-1], "positions": {code: int(qty) for code, qty in position.items() if qty},
            "locked_positions": {code: int(qty) for code, qty in locked.items() if qty},
            "action_blocks": action_blocks,
            "unresolved_actions": records(anomalies),
            "cumulative_execution_counts": totals,
            "session_execution_counts": {key: value - previous_accounts[model]["cumulative_execution_counts"].get(
                key, 0) for key, value in totals.items()},
            **{key: records(result[key].loc[result[key].date.eq(session)]) if not result[key].empty else []
               for key in ("trades", "dividends", "share_journal")},
            "tax_journal": records(result["tax_journal"].loc[result["tax_journal"].sold.eq(session)])
            if not result["tax_journal"].empty else [],
        }
    return publish(path, dict(settlement, accounts=accounts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=HERE / "live")
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("init")
    registration.add_argument("start")
    registration.add_argument("protocol", type=Path)
    intent = commands.add_parser("seal")
    intent.add_argument("signal_date")
    intent.add_argument("execute")
    intent.add_argument("signal_dir", type=Path)
    settlement = commands.add_parser("settle")
    settlement.add_argument("session")
    settlement.add_argument("market", type=Path)
    args = parser.parse_args()
    if args.command == "init":
        record = init(args.ledger, args.start, args.protocol)
        print(record["registered_at"])
    elif args.command == "seal":
        record = seal(args.ledger, args.signal_date, args.execute, args.signal_dir)
        print(record["sealed_at"])
    else:
        record = settle(args.ledger, args.session, args.market)
        print({model: record["accounts"][model]["balances"] for model in MODELS})


if __name__ == "__main__":
    main()

