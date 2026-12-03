"""Build the frozen peer and reversal rankings from dated closing evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...round3.stock_eval import TEST
from ...round4.diffusion.replay import MODELS
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent
CUTOFF = pd.Timestamp("2026-11-30")
FIRST = pd.Timestamp("2026-12-01")
MARKET = "csi800_pit"
FIELDS = ("close", "volume", "factor", "amount")
RANK_COLUMNS = ["signal_date", "model", "symbol", "score", "rank"]
GRAPH_COLUMNS = ["month_start", "graph_as_of", "instrument", "peer", "correlation"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history(provider, through):
    panel = Panel(provider)
    fields = panel.load_many(FIELDS, market=MARKET, end=through)
    close = fields["close"]
    fields["member"] = panel.instruments(MARKET).mask(close.index, close.columns)
    return fields


def inputs(fields):
    close = fields["close"]
    active = close.gt(0) & fields["volume"].gt(0)
    eligible = (fields["member"] & active & active.cumsum().ge(120)
                & fields["amount"].rolling(20, min_periods=20).median().ge(50000))
    executable_volume = fields["volume"] * fields["factor"].astype(float) * 100
    close = close.where(executable_volume.gt(0) & close.gt(0))
    returns = close.div(close.shift()).sub(1)
    residual = returns.sub(returns.where(eligible).median(axis=1), axis=0)
    return eligible, residual, residual.rolling(3).sum().where(eligible)


def month_graph(eligible, residual, day):
    dates = eligible.index
    start = dates.searchsorted(day.to_period("M").start_time)
    assert start > 120
    codes = eligible.columns[eligible.iloc[start - 1]].sort_values()
    window = residual.iloc[start - 120:start]
    corr = window[codes].corr(min_periods=90).to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)
    corr = np.where(corr > 0, corr, -np.inf)
    neighbors = np.argsort(-corr, axis=1, kind="stable")[:, :10]
    qualified = (neighbors.shape[1] == 10) & np.isfinite(
        np.take_along_axis(corr, neighbors, axis=1)).all(axis=1)
    links = neighbors[qualified]
    graph = pd.DataFrame({
        "month_start": dates[start] if start < len(dates) else day,
        "graph_as_of": dates[start - 1],
        "instrument": np.repeat(codes[qualified], 10),
        "peer": codes.to_numpy()[links.ravel()],
        "correlation": np.take_along_axis(corr[qualified], links, axis=1).ravel(),
    }, columns=GRAPH_COLUMNS)
    return graph, window.index, codes, qualified, links


def score_day(shock, day, codes, qualified, links):
    own = shock.loc[[day]]
    peer = pd.DataFrame(index=own.index, columns=own.columns, dtype=float)
    values = own[codes].to_numpy()[:, links]
    count = np.isfinite(values).sum(axis=2)
    peer.loc[own.index, codes[qualified]] = (
        np.nansum(values, axis=2) / np.where(count >= 5, count, np.nan)
    )
    valid = own.notna() & peer.notna()
    own_rank = own.where(valid).rank(axis=1, pct=True)
    peer_rank = peer.where(valid).rank(axis=1, pct=True)
    scores = pd.concat({"peer_diffusion": (peer_rank - own_rank).stack(),
                        "own_reversal": -own_rank.stack()}, axis=1).dropna()
    scores.index.names = ["datetime", "instrument"]
    return scores


def fingerprint(fields):
    h = hashlib.sha256()
    close = fields["close"]
    h.update(close.index.strftime("%Y-%m-%d").str.cat(sep="\n").encode())
    h.update("\n".join(close.columns).encode())
    for name, frame in fields.items():
        h.update(name.encode())
        if name == "member":
            h.update(frame.to_numpy(dtype=bool).tobytes())
        else:
            payload = frame.to_numpy(dtype="<f4", copy=True)
            payload[np.isnan(payload)] = np.nan
            h.update(payload.tobytes())
    return h.hexdigest()


def ranked(scores, day):
    rows = []
    for model in MODELS:
        stock_scores = scores[model].droplevel("datetime")
        order = stock_scores.sort_index().sort_values(ascending=False, kind="stable")
        rows.extend((day, model, code, score, rank)
                    for rank, (code, score) in enumerate(order.items(), start=1))
    return pd.DataFrame(rows, columns=RANK_COLUMNS)


class PendingData(Exception):
    pass


def evidence_files(directory, day):
    return [directory / f"{kind}_{day.date()}.{extension}"
            for kind, extension in (("manifest", "json"), ("bars", "csv"), ("membership", "csv"))]


def forward_sessions(directory, day):
    sessions = {}
    while day > CUTOFF:
        manifest_path, bars_path, members_path = evidence_files(directory, day)
        missing = [path.name for path in (manifest_path, bars_path, members_path) if not path.is_file()]
        if missing:
            raise PendingData(f"{day.date()} missing {', '.join(missing)}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert pd.Timestamp(manifest["date"]) == day
        if not manifest["coverage"]["csi800_complete"]:
            raise PendingData(f"{day.date()} incomplete CSI 800 membership evidence")
        previous = pd.Timestamp(manifest["previous_session"])
        assert CUTOFF <= previous < day and (previous > CUTOFF or day == FIRST)
        sessions[day] = manifest, manifest_path, bars_path, members_path
        day = previous
    return dict(sorted(sessions.items()))


def extend(fields, sessions):
    observed = []
    provenance = {}
    appended = {key: [] for key in fields}
    base = fields["close"]
    listings = {}
    definitely_too_young = {}
    calendar = base.index.append(pd.DatetimeIndex(sessions))
    for day, (manifest, manifest_path, bars_path, members_path) in sessions.items():
        bars_hash, members_hash = digest(bars_path), digest(members_path)
        provenance[str(day.date())] = {"manifest_sha256": digest(manifest_path),
                                        "bars_sha256": bars_hash,
                                        "membership_sha256": members_hash}
        assert bars_hash == manifest["bars_sha256"] and members_hash == manifest["membership_sha256"]
        bars = pd.read_csv(bars_path, parse_dates=["date"]).set_index("code")
        members = pd.read_csv(members_path, parse_dates=["date"]).set_index("code")
        assert bars.index.is_unique and members.index.is_unique
        assert len(bars) == manifest["market_bar_rows"] and len(members) == manifest["csi800_members"]
        assert bars.date.eq(day).all() and members.date.eq(day).all()
        for code, listing in manifest.get("verified_listing_dates", {}).items():
            listing_day = pd.Timestamp(listing["date"])
            assert listing["source"] and listing_day <= day
            assert code not in listings or listings[code] == listing_day
            listings[code] = listing_day
        young = pd.Index([code for code in members.index if code in listings
                          and listings[code] >= calendar[0]
                          and len(calendar[(calendar >= listings[code]) & (calendar <= day)]) < 120])
        definitely_too_young[day] = young
        close_bars = bars.loc[bars.status.isin(["traded", "suspended", "delisted"])]
        active = close_bars.status.eq("traded")
        usable = (close_bars.adjusted_close.gt(0) & close_bars.factor.gt(0)
                  & close_bars.volume_shares.gt(0) & close_bars.amount_cny.gt(0))
        confirmed = close_bars.index[~active | usable]
        possible_members = members.index.difference(young)
        unknown = possible_members.difference(base.columns)
        if len(unknown):
            raise PendingData(f"{day.date()} missing historical qualification for {','.join(unknown)}")
        missing = possible_members.difference(confirmed)
        if len(missing):
            raise PendingData(f"{day.date()} unconfirmed adjusted close/status for {','.join(missing)}")
        assert close_bars.loc[confirmed, "source"].notna().all()
        trading = close_bars.loc[confirmed[active.reindex(confirmed)]]
        values = {"close": trading.adjusted_close,
                  "volume": trading.volume_shares / (100 * trading.factor),
                  "factor": trading.factor,
                  "amount": close_bars.loc[confirmed, "amount_cny"] / 1000,
                  "member": pd.Series(base.columns.isin(possible_members), index=base.columns)}
        for name, series in values.items():
            dtype = bool if name == "member" else np.float32
            appended[name].append(series.reindex(base.columns).astype(dtype).rename(day))
        observed.append(pd.Series(base.columns.isin(confirmed), index=base.columns, name=day))

    availability = pd.DataFrame(observed)
    for code in base.columns.intersection(listings.keys()):
        availability.loc[availability.index < listings[code], code] = True
    extended = {name: pd.concat([frame, pd.DataFrame(appended[name])]) for name, frame in fields.items()}
    base_active = (base.gt(0) & fields["volume"].gt(0)).sum()
    for day in availability.index:
        members = extended["member"].columns[extended["member"].loc[day]]
        known = availability.loc[:day, members]
        documented_window = known.tail(20).all()
        documented_age = base_active[members].ge(120) | known.all()
        missing = members[~(documented_window & documented_age)]
        if len(missing):
            raise PendingData(f"{day.date()} unconfirmed qualification history for {','.join(missing)}")
    return extended, availability, provenance, definitely_too_young


def write_results(output, graph, scores, day, status):
    output.mkdir(parents=True, exist_ok=True)
    rankings = ranked(scores, day)
    rankings.to_csv(output / "rankings.csv", index=False)
    rankings.loc[rankings["rank"].le(10)].to_csv(output / "candidates.csv", index=False)
    pd.DataFrame({"symbol": scores.index.get_level_values("instrument")}).to_csv(output / "eligible.csv", index=False)
    graph.to_csv(output / "peer_graph.csv", index=False)
    status["outputs"] = {name: digest(output / name)
                         for name in ("rankings.csv", "candidates.csv", "eligible.csv", "peer_graph.csv")}
    (output / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extended_return_dates(dates, window):
    first = dates.get_loc(window[0])
    return dates[first - 1:dates.get_loc(window[-1]) + 1]


def build(day, market_directory, output, history_provider=TEST):
    fields = history(TEST, CUTOFF)
    assert fields["close"].index[-1] == CUTOFF
    status = {"signal_date": str(day.date()), "history_end": str(CUTOFF.date()),
              "history_provider": TEST.relative_to(TEST.parents[1]).as_posix(),
              "history_panel_sha256": fingerprint(fields),
              "frozen_replay_sha256": digest(HERE.parents[1] / "round4/diffusion/replay.py"),
              "signal_builder_sha256": digest(Path(__file__))}
    if history_provider.resolve() != TEST.resolve():
        supplemental = history(history_provider, CUTOFF)
        for name, original in fields.items():
            pd.testing.assert_frame_equal(supplemental[name][original.columns], original, check_exact=True)
        new_codes = supplemental["close"].columns.difference(fields["close"].columns)
        assert not supplemental["member"][new_codes].any().any()
        fields = supplemental
        status["supplemental_history_provider"] = str(history_provider.resolve())
        status["supplemental_history_panel_sha256"] = fingerprint(fields)
    graph = pd.DataFrame(columns=GRAPH_COLUMNS)
    scores = pd.DataFrame(columns=MODELS, index=pd.MultiIndex.from_arrays([[], []], names=["datetime", "instrument"]))
    window = pd.DatetimeIndex([])
    try:
        sessions = forward_sessions(market_directory, day)
        extended, availability, provenance, young = extend(fields, sessions)
        status["forward_sources"] = provenance
        status["verified_under_120_sessions"] = young[day].tolist()
        eligible, residual, shock = inputs(extended)
        new_graph, lookback, codes, qualified, links = month_graph(eligible, residual, day)
        dates_to_confirm = extended_return_dates(residual.index, lookback).intersection(availability.index)
        known = availability.loc[dates_to_confirm, codes].all()
        missing = codes[~known]
        if len(missing):
            raise PendingData(f"unconfirmed graph lookback observations for {','.join(missing)}")
        graph, window = new_graph, lookback
        scores = score_day(shock, day, codes, qualified, links)
        status["status"] = "no_candidates" if scores.empty else "ready"
    except PendingData as error:
        status.update(status="pending_data", reason=str(error))
        status["available_evidence_sha256"] = {
            path.name: digest(path) for path in evidence_files(market_directory, day) if path.is_file()}
        if day.to_period("M") == FIRST.to_period("M"):
            eligible, residual, _ = inputs(fields)
            graph, window, *_ = month_graph(eligible, residual, FIRST)
    if len(window):
        status["graph_window"] = [str(window[0].date()), str(window[-1].date())]
        status["graph_sessions"] = len(window)
        status["graph_as_of"] = str(window[-1].date())
    status["eligible_scores"] = len(scores)
    write_results(output, graph, scores, day, status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=pd.Timestamp)
    parser.add_argument("--market-dir", type=Path, default=HERE.parent / "market")
    parser.add_argument("--history-provider", type=Path, default=TEST)
    args = parser.parse_args()
    if args.date < FIRST or args.date.normalize() != args.date:
        parser.error("date must be a session on or after 2026-12-01")
    output = HERE / str(args.date.date())
    print(json.dumps(build(args.date, args.market_dir, output, args.history_provider), ensure_ascii=False))


if __name__ == "__main__":
    main()
