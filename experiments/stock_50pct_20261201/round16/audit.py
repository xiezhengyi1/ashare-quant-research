"""Independently reconstruct the ratchet from holding streaks and public bars."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..round15.train.train import load
from ..round15.validate import panel
from .engine import simulate


HERE = Path(__file__).resolve().parent


def audit_book(frame, book, window):
    book = book.sort_values("date").set_index("date")
    assert book.index.equals(frame.index) and frame.tradable.all()
    scale = (frame.close.shift(fill_value=1).div(frame.prev_close)).cumprod()
    bars = frame[["low", "close", "fill"]].mul(scale, axis=0)
    signal = ""
    buy = None
    counts = dict(rows=len(book), raises=0, trailing_exits=0)
    for i, row in enumerate(book.itertuples()):
        bar = frame.iloc[i]
        level = np.nan
        if buy is not None:
            sellable = bar.tradable and bar.volume > 0 and bar.fill > bar.limit_down
            expected = "trend" if bar.ma5 <= bar.ma20 else signal
            assert (row.order < 0) == bool(sellable and expected), row
            if row.order < 0:
                assert row.reason == expected and row.fill == bar.fill
                counts["trailing_exits"] += int(expected == "trailing")
                buy = None
            else:
                level = levels(bars.iloc[buy:i], window).iloc[-1]
        elif row.order > 0:
            buy = i

        signal = ""
        next_level = np.nan
        if buy is not None:
            streak = bars.iloc[buy:i + 1]
            if row.order <= 0 and streak.close.iloc[-1] < level - 1e-12:
                signal = "entry_low" if streak.close.iloc[-1] < streak.low.iloc[0] - 1e-12 else "trailing"
            next_level = levels(streak, window).iloc[-1]
            counts["raises"] += int(next_level > level + 1e-12)
        np.testing.assert_allclose(
            [row.close_test_level, row.next_level, row.close_index],
            [level, next_level, bars.close.iloc[i]], rtol=0, atol=1e-10,
        )
        assert row.close_signal == signal, row
    return counts


def levels(streak, window):
    floor = streak.low.iloc[0]
    rolled = streak.low.rolling(window).min() if window else streak.low * np.nan
    permitted = rolled.where(streak.close > streak.fill.iloc[0]).clip(lower=floor)
    return permitted.fillna(floor).cummax()


def synthetic():
    frame = pd.DataFrame(
        dict(prev_close=[128, 105, 105, 100, 52, 49], low=[80, 96, 99, 102, 44.5, 47],
             close=[105, 105, 100, 104, 49, 49], fill=[100, 103, 100, 103, 50, 49.5],
             share_multiplier=[1, 1, 1, 1, 2, 1],
             tradable=True, volume=1000, open=98, confirm=102, limit_down=35, limit_up=150,
             ma5=2., ma20=1., cash_dividend_per_share=0.),
        index=pd.bdate_range("2025-01-02", periods=6),
    )
    book = simulate("300308", frame, window=2)
    assert book.reason.tolist() == ["entry", "", "", "", "", "trailing"]
    assert book.close_signal.tolist() == ["", "", "", "", "trailing", ""]
    np.testing.assert_array_equal(book.next_level.iloc[:-1].mul(128), [80, 80, 80, 99, 99])
    assert book.share_credit.iloc[4] == book.order.iloc[0]
    assert book.order.iloc[5] == -2 * book.order.iloc[0] and book.fill.iloc[5] == 49.5
    audit_book(frame, book, 2)

    altered = frame.copy()
    altered.loc[frame.index[4:6], "low"] = 35
    altered_book = simulate("300308", altered, window=2)
    np.testing.assert_array_equal(altered_book.order, book.order)
    audit_book(altered, altered_book, 2)

    hard_break = frame.copy()
    hard_break.loc[frame.index[4], "close"] = 39
    hard_break.loc[frame.index[5], "prev_close"] = 39
    hard_break.loc[frame.index[4:6], "low"] = 35
    base = simulate("300308", hard_break)
    assert base.reason.iloc[-1] == "entry_low"
    audit_book(hard_break, base, 0)


def audit_accounts(frames, ledger, group_columns):
    rows = []
    for key, book in ledger.groupby(group_columns, sort=True):
        frame = frames[key[-1]].loc[book.date.min():book.date.max()]
        rows.append({**dict(zip(group_columns, key)), **audit_book(frame, book, int(book.window.iloc[0]))})
    return pd.DataFrame(rows)


def main():
    synthetic()
    train_frames, _ = load()
    options = dict(parse_dates=["date"], dtype={"code": str}, keep_default_na=False,
                   na_values={"close_test_level": [""], "next_level": [""]})
    train = pd.read_csv(HERE / "train/accounts.csv", **options)
    print(audit_accounts(train_frames, train, ["year", "window", "code"]).to_string(index=False))
    replay_frames = {code: panel(code, exchange) for code, exchange in (("300308", "sz"), ("688825", "sh"))}
    replay = pd.read_csv(HERE / "accounts.csv", **options)
    print(audit_accounts(replay_frames, replay, ["model", "code"]).to_string(index=False))


if __name__ == "__main__":
    main()
