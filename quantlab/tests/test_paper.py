from datetime import datetime, timedelta

import pytest

from quantlab.paper.broker import PaperBroker, SH


@pytest.fixture
def broker(tmp_path):
    clock = [datetime(2026, 10, 9, 10, 0, tzinfo=SH)]
    broker = PaperBroker(tmp_path / "paper.sqlite", clock=lambda: clock[0])
    broker.test_clock = clock
    yield broker
    broker.db.close()


def tick(b, seconds=0, price="40", amount="100000000", change="0"):
    b.test_clock[0] += timedelta(seconds=seconds)
    return b.ingest([{"symbol": "600036.SH", "price": price, "amount": amount,
                      "change_pct": change, "time": b.test_clock[0].isoformat()}])


def buy(b, qty=100):
    tick(b)
    b.submit("one", "600036.SH", "buy", qty, "41.00")
    return tick(b, 60, amount="120000000")


def test_actual_cash_fee_and_one_fill(broker):
    account = buy(broker)
    assert account["cash"] == "95993.00"
    assert account["positions"] == {"600036.SH": 100}
    assert account["nav"] == "99993.00"
    tick(broker, 60, amount="120000000")
    assert len(broker.rows("fills")) == 1


def test_stale_or_same_quote_never_fills_new_order(broker):
    tick(broker)
    broker.submit("one", "600036.SH", "buy", 100, "41")
    tick(broker)
    assert broker.rows("fills") == []
    stale = broker.quotes()["600036.SH"]
    broker.test_clock[0] += timedelta(minutes=10)
    stale["time"] = (broker.test_clock[0] - timedelta(minutes=5)).isoformat()
    stale["amount"] = "200000000"
    broker.ingest([stale])
    assert broker.rows("fills") == []


def test_idempotency_conflict(broker):
    a = broker.submit("one", "600036.SH", "buy", 100, "41")
    assert broker.submit("one", "600036.SH", "buy", 100, "41") == a
    with pytest.raises(ValueError, match="different order"):
        broker.submit("one", "600036.SH", "buy", 200, "41")


def test_t1_then_next_day_sell(broker):
    buy(broker)
    broker.submit("sell", "600036.SH", "sell", 100, "39")
    tick(broker, 60, amount="130000000")
    assert len(broker.rows("fills")) == 1
    assert broker.rows("orders")[-1]["reason"] == "insufficient_T1_available_shares"
    broker.test_clock[0] = datetime(2026, 10, 12, 10, tzinfo=SH)
    tick(broker, amount="100000000")
    tick(broker, 60, amount="110000000")
    assert broker.account()["positions"] == {}
    assert len(broker.rows("fills")) == 2


@pytest.mark.parametrize("price,amount,change,qty,reason", [
    ("42", "110000000", "0", 100, "limit_not_reached"),
    ("40", "100000000", "0", 100, "insufficient_observed_turnover"),
    ("40", "110000000", "9.8", 100, "near_daily_limit"),
    ("40", "200000000", "0", 400, "single_name_weight_over_15pct"),
    ("40", "300000000", "0", 2600, "insufficient_cash"),
])
def test_execution_constraints(broker, price, amount, change, qty, reason):
    tick(broker)
    broker.submit("one", "600036.SH", "buy", qty, "41")
    tick(broker, 60, price, amount, change)
    assert broker.rows("fills") == []
    assert broker.rows("orders")[0]["reason"] == reason


def test_closed_market_and_future_quote(broker):
    tick(broker)
    broker.submit("one", "600036.SH", "buy", 100, "41")
    broker.test_clock[0] = datetime(2026, 10, 9, 16, tzinfo=SH)
    tick(broker, amount="200000000")
    assert broker.rows("fills") == []
    q = broker.quotes()["600036.SH"]
    q["time"] = (broker.test_clock[0] + timedelta(minutes=1)).isoformat()
    with pytest.raises(ValueError, match="future"):
        broker.ingest([q])


def test_drawdown_pause_queues_virtual_exit(broker):
    buy(broker, 300)
    tick(broker, 60, price="5", amount="200000000", change="-9.9")
    assert broker.account()["risk_state"] == 2
    assert broker.rows("orders")[-1]["reason"] == "drawdown_reduction"
    assert broker.rows("orders")[-1]["side"] == "sell"
    assert broker.account()["positions"] == {"600036.SH": 300}
