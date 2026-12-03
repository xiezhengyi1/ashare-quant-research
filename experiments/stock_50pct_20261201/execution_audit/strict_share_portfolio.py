"""Frozen momentum rotation with raw prices, integer shares and cash dividends.

The caller supplies daily qualification, actual or explicitly approximated price
limits, raw volume, adjustment factors and documented cash distributions.
Non-cash corporate actions remain unresolved and are reported on held positions.
"""

import numpy as np
import pandas as pd

from quantlab.core.backtest_actions import topk_dropout_weights
from quantlab.core.fund_dividends import DividendBook
from quantlab.core.stock_dividend_tax import StockDividendTax
from .stock_book import StockConfig, components, is_star as stock_is_star, supported_stock as stock_is_supported


def is_star(code):
    code = code.upper()
    return stock_is_star(code) or code.startswith("SH689") or code.startswith("689") and code.endswith(".SH")


def supported_stock(code):
    code = code.upper()
    return stock_is_supported(code) or len(code) == 8 and code.startswith("SH689") and code[2:].isdigit() or len(code) == 9 and code.startswith("689") and code.endswith(".SH") and code[:6].isdigit()


def quantity_for(code, difference, held, capacity, buy, full_exit):
    maximum = min(int(np.floor(abs(difference))), int(capacity), 100_000 if is_star(code) else 1_000_000)
    if not buy:
        maximum = min(maximum, int(held))
    if is_star(code):
        return maximum if maximum >= 200 or not buy and held < 200 and maximum == held and full_exit else 0
    if not buy and full_exit and maximum == held:
        return maximum
    return maximum // 100 * 100


def run_share_portfolio(predictions, open_raw, close_raw, volume, factor, eligible,
                        upper_limit, lower_limit, dividends, model, fold, phase=0,
                        config=StockConfig(max_weight=.095, gross_limit=.95)):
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
        opening_shares = shares.copy()
        credit = book.begin_session(day)
        tax_paid = tax.settle(day)
        cash += credit - tax_paid
        liability = tax.liquidation_liability(day)
        if i:
            changed = (shares > 0) & np.isfinite(fac[i]) & np.isfinite(fac[i - 1]) & (fac[i - 1] > 0)
            changed &= np.abs(np.divide(fac[i], fac[i - 1], out=np.ones(n), where=fac[i - 1] > 0) - 1) > 1e-6
            for j in np.flatnonzero(changed):
                declared_cash = cash_per_share[i, j]
                expected = last_mark[j] / (last_mark[j] - declared_cash) if 0 < declared_cash < last_mark[j] else 1.
                actual = fac[i, j] / fac[i - 1, j]
                if declared_cash == 0 or abs(actual - expected) > .001:
                    unresolved.append(dict(date=day, code=codes[j], shares=int(shares[j]),
                                           factor_ratio=float(actual), known_cash_per_share=float(declared_cash)))
        fallback_mark = np.maximum(last_mark - cash_per_share[i], 0.)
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
            pending_forced |= (shares > 0) & ~allow[signal_day]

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
                if shares[j] == 0:
                    pending_forced[j] = False
                sold_today[j] = True
                trades.append(dict(date=day, signal_date=str(dates[signal_day].date()), code=codes[j],
                    side="sell", reason=reason, shares=int(quantity), price=op[i, j], notional=notional,
                    **costs, fee=fee, cash_change=notional-fee))

            for j in np.flatnonzero((shares > 0) & pending_forced):
                sell(j, "forced")

            if signal_day % 5 == phase:
                target = config.max_weight * (cash + book.receivable + np.dot(shares, execution_mark) - liability)
                current_eligibility = allow[signal_day] & ~sold_today
                rank_score = np.where(current_eligibility, rank[signal_day], np.nan)
                protected = (shares > 0) & ~pending_forced & ~np.isfinite(rank_score)
                held = set(np.flatnonzero((shares > 0) & ~pending_forced & ~protected).tolist())
                slots = 10 - int(((shares > 0) & pending_forced).sum()) - int(protected.sum())
                selected = set(topk_dropout_weights(rank_score, current_eligibility, held, top_k=slots, n_drop=2)) if np.isfinite(rank_score).any() else held
                selected.update(np.flatnonzero(protected).tolist())
                for j in sorted(held - selected):
                    sell(j, "rotation")
                candidate = [j for j in selected if shares[j] == 0 and not sold_today[j]]
                candidate.sort(key=lambda j: (-rank_score[j], j))
                candidate = candidate[:max(0, 10 - int((shares > 0).sum()))]
                kept = sorted(j for j in selected if shares[j] > 0 and not pending_forced[j])
                for j in kept:
                    excess = shares[j] * execution_mark[j] - target
                    if excess > 0:
                        sell(j, "rebalance", excess / execution_mark[j])
                for j in kept + candidate:
                    if sold_today[j]:
                        continue
                    needed = target - shares[j] * execution_mark[j]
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
                    current_value = float(np.dot(shares, execution_mark))
                    current_nav = cash + book.receivable + current_value - liability
                    variable = config.slippage + config.transfer_fee
                    cash_shares = (cash - liability - config.commission) / (price * (1 + variable))
                    single_shares = (config.max_weight * (current_nav - config.commission) - shares[j] * price) / (price * (1 + config.max_weight * variable))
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
        paid_at_close = tax.settle(day)
        cash -= paid_at_close
        tax_paid += paid_at_close
        liability = tax.liquidation_liability(day)
        book.record_close(day, dict(zip(codes, shares)))
        last_mark = np.where(np.isfinite(cl[i]) & (cl[i] > 0) & np.isfinite(vol[i]) & (vol[i] > 0), cl[i], fallback_mark)
        market_value = float(np.dot(shares, last_mark))
        nav = cash + book.receivable + market_value - liability
        assert cash >= -1e-7 and (shares >= 0).all() and np.isfinite(nav)
        daily.append(dict(date=day, nav=nav, cash=cash, market_value=market_value, receivable=book.receivable,
                          dividend_cash=credit, tax_liability=liability, tax_paid=tax_paid, holdings=int((shares > 0).sum())))
        positions.append(shares.copy())
    assert len({(row["date"], row["code"], row["side"]) for row in trades}) == len(trades)
    trade_cols = ["date", "signal_date", "code", "side", "reason", "shares", "price", "notional",
                  "commission", "stamp_duty", "transfer_fee", "slippage", "fee", "cash_change"]
    frame = pd.DataFrame(daily).set_index("date")
    peak = np.maximum.accumulate(np.r_[config.initial_cash, frame.nav.to_numpy()])[1:]
    return dict(daily=frame, positions=pd.DataFrame(positions, index=dates, columns=codes),
                trades=pd.DataFrame(trades, columns=trade_cols), dividends=pd.DataFrame(book.journal),
                tax_journal=pd.DataFrame(tax.journal), unresolved_actions=pd.DataFrame(unresolved),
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
                    unresolved_held_actions=len(unresolved)),
                scope="integer-share simulation; supplied cash dividends only; limits and corporate actions require source coverage")
