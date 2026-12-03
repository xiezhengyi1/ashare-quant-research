"""Frozen rotation accounting with cash, bonus shares and reserve transfers."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
import numpy as np
import pandas as pd

from quantlab.core.backtest_actions import topk_dropout_weights
from quantlab.core.fund_dividends import DividendBook
from quantlab.core.stock_dividend_tax import StockDividendTax
from experiments.stock_50pct_20261201.execution_audit.stock_book import StockConfig, components
from experiments.stock_50pct_20261201.execution_audit.strict_share_portfolio import quantity_for, supported_stock


@dataclass(frozen=True)
class ShareDistribution:
    code: str
    record_date: str
    ex_date: str
    bonus_ratio: float  # shares per 10 original shares
    it_ratio: float
    listing_date: str | None = None


def distribution_shares(event, held):
    """Round combined entitlement down; allocate whole bonus shares first."""
    scale = Decimal(held) / 10
    bonus = Decimal(str(event.bonus_ratio))
    transfer = Decimal(str(event.it_ratio))
    return int(scale * bonus), int(scale * (bonus + transfer)) - int(scale * bonus)


def run_share_portfolio(predictions, open_raw, close_raw, volume, factor, eligible,
                        upper_limit, lower_limit, dividends, model, fold, phase=0,
                        config=StockConfig(max_weight=.095, gross_limit=.95), *, share_distributions=()):
    sample = predictions.loc[predictions.fold == fold]
    observed = sample.index.get_level_values("datetime")
    dates = open_raw.loc[observed.min():observed.max()].index
    codes = list(open_raw.columns)
    frames = [frame.loc[dates, codes] for frame in (open_raw, close_raw, volume, factor,
                                                     eligible, upper_limit, lower_limit)]
    assert config.lag >= 1 and all(supported_stock(code) for code in codes)
    assert all(frame.index.equals(dates) and list(frame.columns) == codes for frame in frames)
    assert set(sample.index.get_level_values("instrument")).issubset(codes)
    assert all(pd.Timestamp(event.record_date) in dates for event in dividends)
    opening, closing, volume_frame, factors, pool, upper, lower = frames
    scores = sample[model].unstack("instrument").reindex(index=dates, columns=codes)
    op = np.round(opening.to_numpy(float), 2)
    cl = np.round(closing.to_numpy(float), 2)
    vol = volume_frame.to_numpy(float)
    fac = factors.ffill().to_numpy(float)
    allow = pool.to_numpy(bool)
    up = np.round(upper.to_numpy(float), 2)
    down = np.round(lower.to_numpy(float), 2)
    rank = scores.to_numpy(float)
    cash_per_share = np.zeros_like(cl)
    for event in dividends:
        if pd.Timestamp(event.ex_date) in dates:
            cash_per_share[dates.get_loc(pd.Timestamp(event.ex_date)), codes.index(event.code)] += event.per_share

    n = len(codes)
    shares = np.zeros(n, dtype=int)
    locked = np.zeros(n, dtype=int)
    rotation_exit = np.zeros(n, dtype=bool)
    record_events, accrue_events, list_events = defaultdict(list), defaultdict(list), defaultdict(list)
    ratio = np.zeros_like(cl)
    entitlements, share_journal = {}, []
    for number, event in enumerate(share_distributions):
        record, ex = pd.Timestamp(event.record_date), pd.Timestamp(event.ex_date)
        assert record in dates and record < ex
        assert event.bonus_ratio >= 0 and event.it_ratio >= 0
        j = codes.index(event.code)
        record_events[event.record_date].append((number, j, event))
        if ex in dates:
            i = dates.get_loc(ex)
            ratio[i, j] += (event.bonus_ratio + event.it_ratio) / 10
            accrue_events[event.ex_date].append((number, j))
            if event.listing_date is not None:
                listing = pd.Timestamp(event.listing_date)
                assert listing >= ex and (listing > dates[-1] or listing in dates)
                list_events[event.listing_date].append((number, j))
            elif i + 1 < len(dates):
                list_events[str(dates[i + 1].date())].append((number, j))
    last_mark = np.zeros(n)
    pending_forced = np.zeros(n, dtype=bool)
    cash = float(config.initial_cash)
    book, tax = DividendBook(dividends), StockDividendTax()
    daily, positions, trades, unresolved = [], [], [], []
    blocked_missing = blocked_limit = forced_blocked = 0
    buy_below_min_lot = sell_below_min_lot = buy_cash_or_cap_blocked = 0
    new_buy_below_min_lot = rebalance_buy_below_min_lot = 0
    for i, date in enumerate(dates):
        day = str(date.date())
        pre_action_position = shares + locked
        for number, j in accrue_events[day]:
            entry = entitlements[number]
            locked[j] += entry["shares"]
            if entry["record_shares"]:
                share_journal.append(dict(**entry, date=day, kind="accrue"))
        for number, j in list_events[day]:
            entry = entitlements[number]
            quantity = entry["shares"]
            locked[j] -= quantity
            shares[j] += quantity
            if quantity:
                tax.change_at_close(day, codes[j], quantity)
            if entry["record_shares"]:
                share_journal.append(dict(**entry, date=day, kind="list"))
        opening_shares = shares.copy()
        credit = book.begin_session(day)
        tax_paid = tax.settle(day)
        cash += credit - tax_paid
        liability = tax.liquidation_liability(day)
        if i:
            changed = (pre_action_position > 0) & np.isfinite(fac[i]) & np.isfinite(fac[i - 1]) & (fac[i - 1] > 0)
            changed &= np.abs(np.divide(fac[i], fac[i - 1], out=np.ones(n), where=fac[i - 1] > 0) - 1) > 1e-6
            for j in np.flatnonzero(changed):
                declared_cash = cash_per_share[i, j]
                expected = (1 + ratio[i, j]) * last_mark[j] / (last_mark[j] - declared_cash) if declared_cash < last_mark[j] else 1.
                actual = fac[i, j] / fac[i - 1, j]
                if (declared_cash == 0 and ratio[i, j] == 0) or abs(actual - expected) > .001:
                    unresolved.append(dict(date=day, code=codes[j], shares=int(pre_action_position[j]),
                                           factor_ratio=float(actual), known_cash_per_share=float(declared_cash),
                                           known_share_ratio=ratio[i, j]))
        fallback_mark = np.maximum(last_mark - cash_per_share[i], 0.) / (1 + ratio[i])
        valid_open = np.isfinite(op[i]) & (op[i] > 0) & np.isfinite(vol[i]) & (vol[i] > 0)
        execution_mark = np.where(valid_open, op[i], fallback_mark)
        valid_rule = ~np.isnan(up[i]) & ~np.isnan(down[i])
        opening_fen = np.rint(op[i] * 100)
        upper_fen = np.rint(up[i] * 100)
        lower_fen = np.rint(down[i] * 100)
        buy_blocked = ~valid_open | ~valid_rule | (opening_fen >= upper_fen)
        sell_blocked = ~valid_open | ~valid_rule | (opening_fen <= lower_fen)
        sold_today = np.zeros(n, dtype=bool)
        signal_day = i - config.lag
        if signal_day >= 0:
            pending_forced |= (shares + locked > 0) & ~allow[signal_day]

            def sell(j, reason, requested=None):
                nonlocal cash, blocked_missing, blocked_limit, forced_blocked, sell_below_min_lot
                if sell_blocked[j]:
                    blocked_missing += int(not valid_open[j] or not valid_rule[j])
                    blocked_limit += int(valid_open[j] and valid_rule[j])
                    forced_blocked += int(reason == "forced")
                    return
                requested = shares[j] if requested is None else requested
                full_exit = requested >= shares[j]
                quantity = quantity_for(codes[j], requested, shares[j], 1_000_000, False, full_exit)
                if not quantity:
                    sell_below_min_lot += 1
                    return
                notional = quantity * op[i, j]
                costs = components(notional, False, config)
                fee = sum(costs.values())
                cash += notional - fee
                shares[j] -= quantity
                if shares[j] + locked[j] == 0:
                    pending_forced[j] = False
                    rotation_exit[j] = False
                sold_today[j] = True
                trades.append(dict(date=day, signal_date=str(dates[signal_day].date()), code=codes[j],
                    side="sell", reason=reason, shares=int(quantity), price=op[i, j], notional=notional,
                    **costs, fee=fee, cash_change=notional-fee))

            for j in np.flatnonzero((shares > 0) & pending_forced):
                sell(j, "forced")
            for j in np.flatnonzero((shares > 0) & rotation_exit & ~pending_forced):
                sell(j, "rotation")

            if signal_day % 5 == phase:
                owned = shares + locked
                target = config.max_weight * (cash + book.receivable + np.dot(owned, execution_mark) - liability)
                current_eligibility = allow[signal_day] & ~sold_today
                rank_score = np.where(current_eligibility, rank[signal_day], np.nan)
                exiting = pending_forced | rotation_exit
                protected = (owned > 0) & ~exiting & ~np.isfinite(rank_score)
                held = set(np.flatnonzero((owned > 0) & ~exiting & ~protected).tolist())
                slots = 10 - int(((owned > 0) & exiting).sum()) - int(protected.sum())
                rank_score[rotation_exit] = np.nan
                selected = set(topk_dropout_weights(rank_score, current_eligibility, held, top_k=slots, n_drop=2)) if np.isfinite(rank_score).any() else held
                selected.update(np.flatnonzero(protected).tolist())
                for j in sorted(held - selected):
                    rotation_exit[j] = locked[j] > 0
                    if shares[j]:
                        sell(j, "rotation")
                candidate = [j for j in selected if owned[j] == 0 and not sold_today[j]]
                candidate.sort(key=lambda j: (-rank_score[j], j))
                candidate = candidate[:max(0, 10 - int((shares + locked > 0).sum()))]
                kept = sorted(j for j in selected if owned[j] > 0 and not exiting[j])
                for j in kept:
                    excess = (shares[j] + locked[j]) * execution_mark[j] - target
                    if excess > 0 and shares[j]:
                        sell(j, "rebalance", excess / execution_mark[j])
                for j in kept + candidate:
                    if sold_today[j]:
                        continue
                    needed = target - (shares[j] + locked[j]) * execution_mark[j]
                    if needed <= 0:
                        continue
                    if buy_blocked[j]:
                        blocked_missing += int(not valid_open[j] or not valid_rule[j])
                        blocked_limit += int(valid_open[j] and valid_rule[j])
                        continue
                    price = op[i, j]
                    requested = quantity_for(codes[j], needed / price, shares[j], 1_000_000, True, False)
                    if not requested:
                        buy_below_min_lot += 1
                        if shares[j] == 0:
                            new_buy_below_min_lot += 1
                        else:
                            rebalance_buy_below_min_lot += 1
                        continue
                    current_value = float(np.dot(shares + locked, execution_mark))
                    current_nav = cash + book.receivable + current_value - liability
                    variable = config.slippage + config.transfer_fee
                    cash_shares = (cash - liability - config.commission) / (price * (1 + variable))
                    single_shares = (config.max_weight * (current_nav - config.commission) - (shares[j] + locked[j]) * price) / (price * (1 + config.max_weight * variable))
                    gross_shares = (config.gross_limit * (current_nav - config.commission) - current_value) / (price * (1 + config.gross_limit * variable))
                    maximum = max(0, int(np.floor(min(needed / price, cash_shares, single_shares, gross_shares))))
                    quantity = quantity_for(codes[j], maximum, shares[j], 1_000_000, True, False)
                    if not quantity:
                        buy_cash_or_cap_blocked += 1
                        continue
                    notional = quantity * price
                    costs = components(notional, True, config)
                    fee = sum(costs.values())
                    cash -= notional + fee
                    reason = "rebalance" if shares[j] else "rotation"
                    shares[j] += quantity
                    trades.append(dict(date=day, signal_date=str(dates[signal_day].date()), code=codes[j],
                        side="buy", reason=reason, shares=int(quantity), price=price, notional=notional,
                        **costs, fee=fee, cash_change=-notional-fee))

        for j, code in enumerate(codes):
            delta = int(shares[j] - opening_shares[j])
            if delta:
                tax.change_at_close(day, code, delta)
        for number, event in enumerate(dividends):
            if event.record_date == day:
                tax.record_dividend(str(number), day, event.code, event.per_share, event.payment_date, event.ex_date)
        for number, j, event in record_events[day]:
            held_on_record = int(shares[j])
            bonus, transfer = distribution_shares(event, held_on_record)
            entry = dict(code=event.code, event_id=number, record_date=day, ex_date=event.ex_date,
                         record_shares=held_on_record, bonus_shares=bonus, transfer_shares=transfer,
                         shares=bonus + transfer)
            entitlements[number] = entry
            if held_on_record:
                share_journal.append(dict(**entry, date=day, kind="record"))
            if bonus:
                # Model assumption: RMB 1 per bonus share taxable on original lots;
                # reserve transfers exempt. A listed share carries no duplicate claim.
                tax.record_dividend(f"share-{number}", day, event.code, bonus / held_on_record,
                                    event.ex_date, event.ex_date)
        paid_at_close = tax.settle(day)
        cash -= paid_at_close
        tax_paid += paid_at_close
        liability = tax.liquidation_liability(day)
        book.record_close(day, dict(zip(codes, shares)))
        last_mark = np.where(np.isfinite(cl[i]) & (cl[i] > 0) & np.isfinite(vol[i]) & (vol[i] > 0), cl[i], fallback_mark)
        stock_receivable = float(np.dot(locked, last_mark))
        market_value = float(np.dot(shares + locked, last_mark))
        nav = cash + book.receivable + market_value - liability
        assert cash >= -1e-7 and (shares >= 0).all() and (locked >= 0).all() and np.isfinite(nav)
        daily.append(dict(date=day, nav=nav, cash=cash, market_value=market_value, receivable=book.receivable,
                          dividend_cash=credit, tax_liability=liability, tax_paid=tax_paid,
                          holdings=int((shares + locked > 0).sum()), stock_receivable=stock_receivable))
        positions.append(shares.copy())
    assert len({(row["date"], row["code"], row["side"]) for row in trades}) == len(trades)
    trade_cols = ["date", "signal_date", "code", "side", "reason", "shares", "price", "notional",
                  "commission", "stamp_duty", "transfer_fee", "slippage", "fee", "cash_change"]
    frame = pd.DataFrame(daily).set_index("date")
    peak = np.maximum.accumulate(np.r_[config.initial_cash, frame.nav.to_numpy()])[1:]
    return dict(daily=frame, positions=pd.DataFrame(positions, index=dates, columns=codes),
                trades=pd.DataFrame(trades, columns=trade_cols), dividends=pd.DataFrame(book.journal),
                tax_journal=pd.DataFrame(tax.journal), unresolved_actions=pd.DataFrame(unresolved),
                share_journal=pd.DataFrame(share_journal, columns=["date", "code", "kind", "event_id",
                    "record_date", "ex_date", "record_shares", "bonus_shares", "transfer_shares", "shares"]),
                metrics=dict(net_return=float(frame.nav.iloc[-1] / config.initial_cash - 1),
                    max_drawdown=float(np.min(frame.nav.to_numpy() / peak - 1)),
                    blocked_missing=blocked_missing, blocked_limit=blocked_limit, forced_blocked=forced_blocked,
                    buy_below_min_lot=buy_below_min_lot, sell_below_min_lot=sell_below_min_lot,
                    new_buy_below_min_lot=new_buy_below_min_lot,
                    rebalance_buy_below_min_lot=rebalance_buy_below_min_lot,
                    buy_cash_or_cap_blocked=buy_cash_or_cap_blocked,
                    mean_exposure=float((frame.market_value / frame.nav).mean()),
                    median_exposure=float((frame.market_value / frame.nav).median()),
                    ending_exposure=float(frame.market_value.iloc[-1] / frame.nav.iloc[-1]),
                    mean_holdings=float(frame.holdings.mean()), median_holdings=float(frame.holdings.median()),
                    minimum_holdings=int(frame.holdings.min()), maximum_holdings=int(frame.holdings.max()),
                    ending_holdings=int(frame.holdings.iloc[-1]),
                    unresolved_held_actions=len(unresolved),
                    held_share_distributions=sum(row["kind"] == "record" for row in share_journal),
                    accrued_bonus_shares=sum(row["bonus_shares"] for row in share_journal if row["kind"] == "accrue"),
                    accrued_transfer_shares=sum(row["transfer_shares"] for row in share_journal if row["kind"] == "accrue"),
                    max_stock_receivable=float(frame.stock_receivable.max())),
                scope="raw integer shares; cash dividends and declared share distributions; absent listing date uses the next market session after ex-date")
