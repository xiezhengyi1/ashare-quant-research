"""Build a settlement input from verified daily bars and record-date evidence."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from . import ledger

MARKET = ledger.HERE.parent / "market"


def bars(directory, session):
    manifest_path = directory / f"manifest_{session}.json"
    data_path = directory / f"bars_{session}.csv"
    manifest = ledger.read(manifest_path)
    if manifest["date"] != session or manifest["bars_sha256"] != ledger.digest(data_path.read_bytes()):
        raise ValueError("market date or bars hash differs from manifest")
    data = pd.read_csv(data_path, dtype={"date": str}).set_index("code", verify_integrity=True)
    if not data.date.eq(session).all() or len(data) != manifest["market_bar_rows"]:
        raise ValueError("market bars do not match the session and row count")
    return data, {str(path): ledger.digest(path.read_bytes()) for path in (manifest_path, data_path)}


def focus(root, session):
    genesis = ledger.genesis(root)
    path = next((path for path in sorted((root / "intents").glob("*.json"))
                 if ledger.read(path)["execute"] == session), None)
    if path is None:
        raise ValueError("no sealed intent for this session")
    intent = ledger.read(path)
    signal = intent["signal_date"]
    accounts = genesis["accounts"] if intent["signal_index"] == 0 else ledger.read(
        root / "settlements" / f"{signal}.json")["accounts"]
    rankings, _ = ledger.parse_signals(intent["signals"], signal)
    rules = genesis["rules"]
    symbols = set()
    for model, account in accounts.items():
        held = set(account["positions"]) | set(account["locked_positions"])
        symbols.update(held)
        if intent["rotate"]:
            # Opening forced/queued sales and still-owned positions can remove
            # at most the pre-open positions from the ranked candidate list.
            count = rules["top_k"] + (rules["n_drop"] + len(held) if held else 0)
            order = rankings.loc[rankings.model.eq(model)].sort_values(
                ["score", "symbol"], ascending=[False, True])
            symbols.update(order.head(count).symbol)
    return sorted(symbols), {str(path): ledger.digest(path.read_bytes())}


def quotes_for(data, symbols):
    rows = data.reindex(symbols)
    quotes = []
    gaps = {}
    for code, row in rows.iterrows():
        traded = row.status == "traded"
        if not traded and row.status not in ("suspended", "delisted", "code_changed"):
            gaps[code] = ["verified trading status"]
        raw = dict(symbol=code, open=row.open, close=row.close, volume=row.volume_shares,
                   factor=row.factor, upper_limit=row.upper_limit, lower_limit=row.lower_limit)
        if traded:
            missing = [field for field in ledger.FIELDS if pd.isna(raw[field])]
            if missing:
                gaps[code] = missing
        if not traded or pd.isna(raw["factor"]) or pd.isna(raw["close"]):
            raw["open"] = None
        for field in ("upper_limit", "lower_limit"):
            if pd.notna(raw[field]) and math.isinf(float(raw[field])):
                raw[field] = str(float(raw[field]))
        quotes.append({key: None if pd.isna(value) else value for key, value in raw.items()})
    return quotes, gaps


def record_date_actions(path, session, symbols):
    actions = ledger.read(path)
    if actions["session"] != session or not actions["source"].strip():
        raise ValueError("action evidence lacks the matching session or source")
    evidence = {}
    for name, expected in actions["evidence_sha256"].items():
        archive = path.parent / name
        actual = ledger.digest(archive.read_bytes())
        if actual != expected:
            raise ValueError(f"corporate action evidence hash differs: {archive}")
        evidence[str(archive)] = actual
    missing = sorted(set(symbols) - set(actions["record_date_coverage"]))
    if missing or not evidence:
        raise ValueError(f"unverified record-date corporate actions for {', '.join(missing) or 'all focus symbols'}")
    return actions, evidence


def build(root, session, directory, actions_path, output):
    if ledger.now() < ledger.cutoff(session, 15):
        raise ValueError("wait for the observed session to close")
    symbols, sources = focus(root, session)
    data, market_sources = bars(directory, session)
    quotes, gaps = quotes_for(data, symbols)
    actions, evidence = record_date_actions(actions_path, session, symbols)
    result = {
        "session": session, "source": "Manifest-verified raw close archive, sealed account and record-date evidence",
        "source_sha256": {**sources, **market_sources, **evidence, str(actions_path): ledger.digest(actions_path.read_bytes())},
        "quotes": quotes, "quote_gaps": gaps,
        "cash_distributions": [event for event in actions["cash_distributions"] if event["code"] in symbols],
        "share_distributions": [event for event in actions["share_distributions"] if event["code"] in symbols],
    }
    content = ledger.encoded(result)
    ledger.load_market({"sha256": ledger.digest(content),
                        "base64": ledger.base64.b64encode(content).decode()}, session)
    if output.exists():
        if ledger.read(output) != result:
            raise ValueError(f"a different bundle already exists: {output}")
    else:
        ledger.publish(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("actions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--market", type=Path, default=MARKET)
    parser.add_argument("--ledger", type=Path, default=ledger.HERE / "live")
    args = parser.parse_args()
    result = build(args.ledger, args.session, args.market, args.actions, args.output)
    print(json.dumps({"session": args.session, "symbols": len(result["quotes"]),
                      "quote_gaps": result["quote_gaps"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
