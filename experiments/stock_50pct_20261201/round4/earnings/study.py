"""Evaluate archived parent-profit turnaround events on training bars."""
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from experiments.stock_50pct_20261201.round2.book import prepare
from experiments.stock_50pct_20261201.execution_audit.stock_book import StockConfig, components

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ARCHIVE = STUDY.parent / "ifind_etf_200k_20261130/stability_v2_60pct"
FOLDS = {"A": ("2024-07-01", "2024-12-31"), "B": ("2025-01-01", "2025-06-30"), "C": ("2025-07-01", "2025-12-31")}
ENDINGS = {"H1": "06-30", "Q1": "03-31", "Q3": "09-30", "FY": "12-31"}
TURNAROUND_TEXT = re.compile(
    r"(?<![□])(?:扭亏为盈|扭亏转盈|由亏转盈|由亏损转为盈利)"
    r"|(?:盈利|预计净利润为正)[^。；]{0,55}亏损|(?:上年同期|同期)亏损[^。；]{0,40}(?:转盈|转为盈)"
)
CONFIG = StockConfig()
NOTIONAL = 20_000


def records(folds):
    inputs = [
        ("official_scored_v39/official_direction.csv", "earliest_official_v38/official_documents"),
        ("official_catalogue_2025_v39/machine_diagnostic/official_direction.csv", "official_catalogue_2025_v39/official_documents"),
    ]
    items = []
    for path, documents in inputs:
        frame = pd.read_csv(ARCHIVE / path, dtype=str, keep_default_na=False)
        frame["archive_csv"] = path
        frame["archive_dir"] = documents
        frame["period_end"] = frame.report_period.map(lambda p: f"{p[:4]}-{ENDINGS[p[4:]]}" if p else "")
        items.append(frame)
    table = pd.concat(items, ignore_index=True).drop_duplicates("announcement_id")
    adjudication_a = pd.read_csv(ARCHIVE / "official_source_adjudication_v39/review.csv", dtype=str, keep_default_na=False)
    adjudication_b = pd.read_csv(ARCHIVE / "official_source_adjudication_2025_v39/all37_adjudication.csv", dtype=str, keep_default_na=False)
    other = pd.concat([
        adjudication_a.loc[adjudication_a.assessment.str.startswith("eligible"), ["code", "publication_date", "period_end", "announcement_id"]],
        adjudication_b.loc[adjudication_b.category.eq("parent"), ["code", "publication_date", "vendor_periods", "pdf_ids"]]
        .rename(columns={"vendor_periods": "period_end", "pdf_ids": "announcement_id"})
        .assign(period_end=lambda x: x.period_end.str.split(r"[;|,]")).explode("period_end"),
    ])
    versions = pd.concat([table[["code", "publication_date", "period_end", "announcement_id"]], other]).drop_duplicates()
    versions = versions[versions.period_end.ne("")]
    keys = ["code", "period_end"]
    first = versions.groupby(keys).publication_date.transform("min")
    first_versions = versions.loc[versions.publication_date.eq(first)].groupby(keys).agg(
        first_archived_publication=("publication_date", "min"), first_day_archived_ids=("announcement_id", "nunique")
    )
    table = table.join(first_versions, on=keys)
    table["current_amount"] = pd.to_numeric(table.current_amount)
    table["previous_amount"] = pd.to_numeric(table.previous_amount)
    table["fold"] = ""
    for fold in folds:
        start, end = FOLDS[fold]
        table.loc[table.publication_date.between(start, end), "fold"] = fold
    known = table.loc[table.fold.ne("") & table.kind.eq("forecast")].copy()
    known["status"] = np.select(
        [known.period_end.eq(""),
         ~known.version.eq("initial_or_other") | known.title.str.contains("修正|更正|补充|更新|调整"),
         ~known.event_role.eq("single") | known.first_day_archived_ids.ne(1),
         known.first_archived_publication.ne(known.publication_date) | known.period_end.ge(known.publication_date),
         ~known.method.eq("parent_amount_vs_prior") | known.current_amount.mul(known.previous_amount).ge(0) |
         known.current_amount.isna() | known.previous_amount.isna(),
         ~known.evidence_text.str.contains(r"盈\s*利|净\s*利\s*润") |
         ~known.evidence_text.str.contains(r"亏\s*损")],
        ["report_period_unconfirmed", "amendment", "multiple_versions",
         "prior_archived_version_or_period_open", "no_explicit_sign_crossing", "no_explicit_loss_label"],
        default="original_pending",
    )
    return table, known


def net_return(gross):
    buy = sum(components(NOTIONAL, True, CONFIG).values()) / NOTIONAL
    sell = sum(components(NOTIONAL, False, CONFIG).values()) / NOTIONAL
    return (1 + gross) * (1 - sell) / (1 + buy) - 1


def source_admission(pool):
    reviewed = pd.read_csv(HERE / "manual_review.csv", dtype={"announcement_id": str})
    assert reviewed.announcement_id.is_unique
    audit = pool.merge(reviewed, on="announcement_id", how="left", validate="one_to_one")
    audit["decision"] = "excluded"
    for row in audit.itertuples():
        root = ARCHIVE / row.archive_dir
        txt = root / f"{row.announcement_id}.txt"
        original = re.sub(r"\s+", "", txt.read_text(encoding="utf-8-sig"))
        indicators = list(dict.fromkeys(match.group() for match in TURNAROUND_TEXT.finditer(original)))
        audit.loc[row.Index, "source_indicators"] = " | ".join(indicators)
        if row.status in {"amendment", "multiple_versions", "prior_archived_version_or_period_open"}:
            continue
        if pd.notna(row.review_reason):
            pdf = root / f"{row.announcement_id}.pdf"
            assert sha256(pdf.read_bytes()).hexdigest() == row.pdf_sha256
            assert sha256(txt.read_bytes()).hexdigest() == row.text_sha256
            if row.review_reason == "strict_turnaround" and row.status != "report_period_unconfirmed":
                assert 0 < row.current_low_wan <= row.current_high_wan and row.prior_wan < 0
                audit.loc[row.Index, "decision"] = "admitted"
        elif indicators or (row.status == "original_pending" and row.current_amount > 0):
            audit.loc[row.Index, "decision"] = "source_review_pending"
    return audit


def main(folds):
    universe, pool = records(folds)
    audit = source_admission(pool)
    end = FOLDS[folds[-1]][1]
    market, _ = prepare(STUDY / "data_audit/train_csi800_2023_2025", end)
    eligible = market["eligible"]
    dates = eligible.index
    adjusted_open = market["open_raw"] * market["factor"]
    adjusted_close = (market["close_raw"] * market["factor"]).where(market["volume"].gt(0)).ffill()
    buyable = market["volume"].gt(0) & market["open_raw"].lt(market["upper_limit"])
    sellable = market["volume"].gt(0) & market["open_raw"].gt(market["lower_limit"])
    news = universe.loc[universe.publication_date.le(end) & universe.direction.isin(["up", "down", "flat"])]
    news = news.assign(trade_code=news.code.map(lambda code: ("SH" if code.startswith("6") else "SZ") + code))
    rows, peers = [], []
    for row in audit.loc[audit.decision.eq("admitted")].itertuples():
        code = ("SH" if row.code.startswith("6") else "SZ") + row.code
        start = dates.searchsorted(pd.Timestamp(row.publication_date), side="right")
        fold_end = pd.Timestamp(FOLDS[row.fold][1])
        signal = dates[start] if start < len(dates) else pd.NaT
        entry = dates[start + 1] if start + 1 < len(dates) else pd.NaT
        for horizon in (5, 20):
            exit_index = start + 1 + horizon
            dates_valid = exit_index < len(dates) and dates[exit_index] <= fold_end
            exit_date = dates[exit_index] if dates_valid else pd.NaT
            result = dict(announcement_id=row.announcement_id, fold=row.fold, code=code, publication_date=row.publication_date,
                          signal_date=signal, entry_date=entry, exit_date=exit_date, horizon=horizon)
            if not dates_valid:
                result["status"] = "fold_end_censor"
            elif code not in eligible.columns or not eligible.at[signal, code]:
                result["status"] = "outside_pit_pool"
            elif not buyable.at[entry, code]:
                result["status"] = "entry_unavailable"
            elif not sellable.at[exit_date, code]:
                result["status"] = "exit_unavailable"
            else:
                same_signal = news.publication_date.between(
                    dates[start - 1].strftime("%Y-%m-%d"), (signal - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
                excluded = set(news.loc[same_signal, "trade_code"]) | {code}
                peer_codes = eligible.columns[eligible.loc[signal]].difference(excluded)
                can_buy = buyable.loc[entry, peer_codes]
                can_sell = sellable.loc[exit_date, peer_codes]
                open_entry = adjusted_open.loc[entry, peer_codes]
                exit_mark = adjusted_open.loc[exit_date, peer_codes].where(can_sell, adjusted_close.loc[exit_date, peer_codes])
                peer_net = net_return(exit_mark.div(open_entry).sub(1)).where(can_buy, 0)
                event_net = net_return(adjusted_open.at[exit_date, code] / adjusted_open.at[entry, code] - 1)
                assert peer_net.notna().all()
                result.update(status="scored", event_net=event_net, pool_net=peer_net.mean(),
                              excess_net=event_net - peer_net.mean(), peer_count=len(peer_codes),
                              peers_entry_available=int(can_buy.sum()), peers_exit_at_open=int((can_buy & can_sell).sum()),
                              raw_entry=market["open_raw"].at[entry, code], raw_exit=market["open_raw"].at[exit_date, code],
                              adjusted_entry=adjusted_open.at[entry, code], adjusted_exit=adjusted_open.at[exit_date, code])
                peers.append(pd.DataFrame(dict(announcement_id=row.announcement_id, horizon=horizon,
                                                code=peer_codes, can_buy=can_buy.to_numpy(), can_sell=can_sell.to_numpy(),
                                                return_net=peer_net.to_numpy())))
            rows.append(result)
    results = pd.DataFrame(rows)
    key = "".join(folds)
    audit_columns = ["fold", "code", "period_end", "publication_date", "announcement_id", "title", "version",
                     "first_archived_publication", "first_day_archived_ids", "archive_csv", "archive_dir",
                     "source_url", "pdf_sha256", "text_sha256", "decision", "review_reason",
                     "current_low_wan", "current_high_wan", "prior_wan", "source_excerpt", "source_indicators",
                     "status", "direction", "current_amount", "previous_amount", "evidence_text"]
    audit[audit_columns].to_csv(HERE / ("admission_audit.csv" if key == "ABC" else f"admission_audit_{key}.csv"), index=False)
    audit.groupby(["fold", "decision"]).size().rename("rows").to_csv(HERE / f"source_flow_{key}.csv")
    results.to_csv(HERE / f"events_{key}.csv", index=False)
    results.groupby(["fold", "horizon", "status"]).size().rename("rows").to_csv(HERE / f"event_flow_{key}.csv")
    pd.concat(peers).to_csv(HERE / f"peer_rows_{key}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    scored = results.loc[results.status.eq("scored")]
    summary = scored.groupby(["fold", "horizon"]).agg(
        events=("code", "size"), days=("signal_date", "nunique"), mean_event_net=("event_net", "mean"),
        mean_pool_net=("pool_net", "mean"), mean_excess=("excess_net", "mean"), median_excess=("excess_net", "median"),
        excess_win_rate=("excess_net", lambda x: x.gt(0).mean()),
    )
    summary.to_csv(HERE / f"summary_{key}.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
