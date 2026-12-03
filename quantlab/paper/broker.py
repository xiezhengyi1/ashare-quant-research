"""A-share snapshot simulation: virtual cash, limit orders, T+1, explicit fees."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP

SH = timezone(timedelta(hours=8))
SYMBOLS = ("600036.SH", "601318.SH", "600900.SH", "000333.SZ")
D = lambda value: Decimal(str(value))
money = lambda value: D(value).quantize(D(".01"), rounding=ROUND_HALF_UP)


def now():
    return datetime.now(SH)


def market_open(timestamp):
    t = timestamp.astimezone(SH)
    hm = t.strftime("%H:%M:%S")
    return t.weekday() < 5 and ("09:30:00" <= hm <= "11:30:00" or "13:00:00" <= hm < "14:57:00")


class PaperBroker:
    def __init__(self, path, clock=now):
        self.clock = clock
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT OR IGNORE INTO meta VALUES('initial_cash', '100000.00');
            INSERT OR IGNORE INTO meta VALUES('peak_nav', '100000.00');
            INSERT OR IGNORE INTO meta VALUES('risk_state', '0');
            CREATE TABLE IF NOT EXISTS quotes(symbol TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS orders(
                client_order_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, side TEXT NOT NULL,
                quantity INTEGER NOT NULL, limit_price TEXT NOT NULL, created_at TEXT NOT NULL,
                status TEXT NOT NULL, reason TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS fills(
                client_order_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, quantity INTEGER NOT NULL,
                price TEXT NOT NULL, fee TEXT NOT NULL, cash_change TEXT NOT NULL, time TEXT NOT NULL);
        """)

    def rows(self, table):
        return [dict(row) for row in self.db.execute(f"SELECT * FROM {table}")]

    def quotes(self):
        return {row["symbol"]: json.loads(row["payload"]) for row in self.rows("quotes")}

    def account(self):
        initial = D(self.db.execute("SELECT value FROM meta WHERE key='initial_cash'").fetchone()[0])
        cash = initial
        positions = {}
        for fill in self.rows("fills"):
            cash += D(fill["cash_change"])
            symbol = fill["symbol"]
            positions[symbol] = positions.get(symbol, 0) + fill["quantity"]
        quotes = self.quotes()
        value = sum((D(quotes[s]["price"]) * qty for s, qty in positions.items() if qty), D(0))
        return {"mode": "paper", "initial_cash": str(initial), "cash": str(cash),
                "market_value": str(money(value)), "nav": str(money(cash + value)),
                "pnl": str(money(cash + value - initial)),
                "risk_state": int(self.db.execute("SELECT value FROM meta WHERE key='risk_state'").fetchone()[0]),
                "positions": {s: qty for s, qty in positions.items() if qty},
                "valuation_times": {s: quotes[s]["time"] for s, qty in positions.items() if qty}}

    def submit(self, client_order_id, symbol, side, quantity, limit_price):
        price = D(limit_price)
        if not client_order_id or symbol not in SYMBOLS or side not in ("buy", "sell"):
            raise ValueError("Provide an order ID, supported symbol and buy/sell side")
        if type(quantity) is not int or quantity <= 0 or quantity % 100:
            raise ValueError("Quantity must be a positive multiple of 100")
        if not price.is_finite() or price <= 0 or price != money(price):
            raise ValueError("Limit price must be positive and quoted in cents")
        existing = self.db.execute("SELECT * FROM orders WHERE client_order_id=?", (client_order_id,)).fetchone()
        if existing:
            if (existing["symbol"], existing["side"], existing["quantity"], D(existing["limit_price"])) != (symbol, side, quantity, price):
                raise ValueError("Order ID is already used for a different order")
            return dict(existing)
        with self.db:
            self.db.execute("INSERT INTO orders VALUES(?,?,?,?,?,?,?,?)",
                            (client_order_id, symbol, side, quantity, str(price), self.clock().isoformat(), "pending", "waiting_for_new_quote"))
        return self.rows("orders")[-1]

    def cancel(self, client_order_id):
        with self.db:
            row = self.db.execute("SELECT * FROM orders WHERE client_order_id=?", (client_order_id,)).fetchone()
            if row is None or row["status"] != "pending":
                raise ValueError("Only an existing pending paper order can be cancelled")
            self.db.execute("UPDATE orders SET status='cancelled', reason='user_cancelled' WHERE client_order_id=?", (client_order_id,))
        return {"mode": "paper", "client_order_id": client_order_id, "status": "cancelled"}

    def ingest(self, quotes):
        """One atomic snapshot batch. Old observations never execute a new order."""
        clock = self.clock()
        for q in quotes:
            ts = datetime.fromisoformat(q["time"])
            if q["symbol"] not in SYMBOLS or ts.utcoffset() != timedelta(hours=8):
                raise ValueError("Unsupported symbol or quote timezone")
            numbers = [D(q[k]) for k in ("price", "amount", "change_pct")]
            if not all(n.is_finite() for n in numbers) or numbers[0] <= 0 or numbers[1] < 0 or ts > clock:
                raise ValueError("Invalid quote price, amount or future timestamp")
        with self.db:
            previous = self.quotes()
            fresh = []
            for q in quotes:
                old = previous.get(q["symbol"])
                if old and q["time"] <= old["time"]:
                    continue
                self.db.execute("INSERT OR REPLACE INTO quotes VALUES(?,?)", (q["symbol"], json.dumps(q)))
                fresh.append((q, old))
            self.update_risk()
            for q, old in fresh:
                ts = datetime.fromisoformat(q["time"])
                # Session timestamps are supplied by the market feed, not a weekday calendar.
                if not market_open(ts) or (clock - ts).total_seconds() > 120 or old is None:
                    continue
                amount_before = D(old["amount"]) if old["time"][:10] == q["time"][:10] else D(q["amount"])
                capacity = max(D(0), (D(q["amount"]) - amount_before) * D(".001"))
                for order in self.rows("orders"):
                    if order["status"] != "pending" or order["symbol"] != q["symbol"] or order["created_at"] >= q["time"]:
                        continue
                    buy = order["side"] == "buy"
                    rounding = ROUND_CEILING if buy else ROUND_FLOOR
                    price = (D(q["price"]) * (D("1.0005") if buy else D(".9995"))).quantize(D(".01"), rounding=rounding)
                    qty = order["quantity"]
                    notional = price * qty
                    fee = money(max(D(5), notional * (D(".0005") if buy else D(".0015"))))
                    reason = ""
                    if (buy and price > D(order["limit_price"])) or (not buy and price < D(order["limit_price"])):
                        reason = "limit_not_reached"
                    elif (buy and D(q["change_pct"]) >= D("9.5")) or (not buy and D(q["change_pct"]) <= D("-9.5")):
                        reason = "near_daily_limit"
                    elif notional > capacity:
                        reason = "insufficient_observed_turnover"
                    account = self.account()
                    held = account["positions"].get(q["symbol"], 0)
                    if buy and not reason:
                        if account["risk_state"] == 2:
                            reason = "drawdown_pause"
                        elif notional + fee > D(account["cash"]):
                            reason = "insufficient_cash"
                        elif price * (held + qty) > D(account["nav"]) * (D(".075") if account["risk_state"] == 1 else D(".15")):
                            reason = "single_name_weight_over_15pct"
                    if not buy and not reason:
                        bought_today = sum(f["quantity"] for f in self.rows("fills") if f["symbol"] == q["symbol"] and f["time"][:10] == q["time"][:10] and f["quantity"] > 0)
                        if qty > held - bought_today:
                            reason = "insufficient_T1_available_shares"
                    if reason:
                        self.db.execute("UPDATE orders SET reason=? WHERE client_order_id=?", (reason, order["client_order_id"]))
                        continue
                    signed_qty = qty if buy else -qty
                    cash_change = -notional - fee if buy else notional - fee
                    self.db.execute("INSERT INTO fills VALUES(?,?,?,?,?,?,?)", (order["client_order_id"], q["symbol"], signed_qty, str(price), str(fee), str(cash_change), q["time"]))
                    self.db.execute("UPDATE orders SET status='filled', reason='snapshot_model' WHERE client_order_id=?", (order["client_order_id"],))
                    capacity -= notional
            self.update_risk()
        return self.account()

    def update_risk(self):
        account = self.account()
        peak = max(D(account["nav"]), D(self.db.execute("SELECT value FROM meta WHERE key='peak_nav'").fetchone()[0]))
        drawdown = 1 - D(account["nav"]) / peak
        state = max(account["risk_state"], 2 if drawdown >= D(".10") else 1 if drawdown >= D(".08") else 0)
        self.db.execute("UPDATE meta SET value=? WHERE key='peak_nav'", (str(peak),))
        self.db.execute("UPDATE meta SET value=? WHERE key='risk_state'", (str(state),))
        if state == 0:
            return
        self.db.execute("UPDATE orders SET status='cancelled', reason='drawdown_risk' WHERE side='buy' AND status='pending'")
        quotes = self.quotes()
        for symbol, qty in account["positions"].items():
            target = 0 if state == 2 else int(D(account["nav"]) * D(".075") / D(quotes[symbol]["price"]) / 100) * 100
            pending_sell = self.db.execute("SELECT 1 FROM orders WHERE symbol=? AND side='sell' AND status='pending'", (symbol,)).fetchone()
            if qty > target and pending_sell is None:
                stamp = self.clock().isoformat()
                self.db.execute("INSERT INTO orders VALUES(?,?,?,?,?,?,?,?)", (f"risk-{state}-{symbol}-{stamp}", symbol, "sell", qty-target, "0.01", stamp, "pending", "drawdown_reduction"))
