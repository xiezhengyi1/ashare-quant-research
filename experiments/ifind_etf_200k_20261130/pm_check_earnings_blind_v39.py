"""Compare the frozen independent review against one archived parser run."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .stability import digest


BASE = Path(__file__).resolve().parent / "stability_v2_60pct"
AUDIT = BASE / "official_audit_v39"
SCORED = BASE / "official_scored_v39"
AUDIT_SHA = "7091a962ae1a0b6b0522ab4a2b142558a2b681bdb345917084baf6bd9f0d7367"
PERIOD = {"Q1": "03-31", "H1": "06-30", "Q3": "09-30", "FY": "12-31"}
DATES = ["publication_date", "signal_date", "first_open"]
KEY = ["announcement_id", "code", "kind", *DATES]


def main(initial):
    suffix = "_initial" if initial else ""
    manual_path = AUDIT / "manual_review.csv"
    parser_path = SCORED / f"official_direction{suffix}.csv"
    assert digest(manual_path) == AUDIT_SHA
    manual = pd.read_csv(manual_path, dtype=str, keep_default_na=False)
    parser = pd.read_csv(parser_path, dtype=str, keep_default_na=False)
    assert len(manual) == 23 and len(parser) == 204
    assert parser.announcement_id.is_unique and manual.announcement_id.is_unique
    table = manual[KEY + ["status", "sign", "period_end"]].merge(
        parser[KEY + ["direction", "report_period", "unknown_reason", "event_role", "method"]],
        how="left", on=KEY, validate="one_to_one", indicator=True,
    )
    assert table._merge.eq("both").all()
    table["parsed_period_end"] = table.report_period.map(
        lambda period: f"{period[:4]}-{PERIOD[period[4:]]}" if period else ""
    )
    table["parsed_sign"] = table.direction.map({"up": "1", "down": "-1", "flat": "0"})
    known = table.status.eq("known")
    table["period_agrees"] = table.period_end.eq(table.parsed_period_end)
    table["sign_agrees"] = known & table.sign.eq(table.parsed_sign)
    table["ineligible_agrees"] = ~known & (
        (table.code.eq("600030") & table.parsed_sign.isna() & table.unknown_reason.eq("third_party_subject")) |
        (table.code.eq("600188") & table.event_role.str.contains("supersed", case=False))
    )
    table["agrees"] = (known & table.sign_agrees & table.period_agrees) | table.ineligible_agrees
    output = AUDIT / f"parser_comparison{suffix}.csv"
    table.drop(columns="_merge").to_csv(output, index=False)
    result = dict(
        count=len(table), known=int(known.sum()), sign_matches=int(table.sign_agrees.sum()),
        known_sign_and_period_matches=int((known & table.agrees).sum()),
        ineligible_matches=int(table.ineligible_agrees.sum()),
        agreed=int(table.agrees.sum()),
        discrepancies=table.loc[~table.agrees, "announcement_id"].tolist(),
        inputs={manual_path.name: AUDIT_SHA, parser_path.name: digest(parser_path)},
        code_sha256=digest(Path(__file__)), comparison_sha256=digest(output),
    )
    (AUDIT / f"parser_comparison{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--initial", action="store_true")
    main(args.parse_args().initial)
