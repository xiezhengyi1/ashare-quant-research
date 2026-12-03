"""Controlled forward-clock checks. Run with python -m unittest."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import ledger


class ForwardLedgerTest(unittest.TestCase):
    def signal(self, directory, day, symbols):
        directory.mkdir(exist_ok=True)
        (directory / "eligible.csv").write_text("symbol\n" + "\n".join(symbols))
        rows = [f"{day},{model},{code},{10-i},{i+1}"
                for model in ledger.MODELS for i, code in enumerate(symbols)]
        (directory / "rankings.csv").write_text("signal_date,model,symbol,score,rank\n" + "\n".join(rows))
        status = {
            "status": "ready" if symbols else "no_candidates",
            "signal_date": day,
            "signal_builder_sha256": ledger.digest(ledger.SIGNAL_BUILDER.read_bytes()),
            "outputs": {name: ledger.digest((directory / name).read_bytes())
                        for name in ("eligible.csv", "rankings.csv")},
        }
        (directory / "status.json").write_text(json.dumps(status))
        return directory

    def market(self, path, day, symbols):
        quotes = [dict(symbol=code, open=10, close=10, volume=100000,
                       factor=1, upper_limit=11, lower_limit=9) for code in symbols]
        path.write_text(json.dumps(dict(session=day, source="controlled fixture",
                                        cash_distributions=[], share_distributions=[], quotes=quotes)))
        return path

    def test_sealing_cutoff_replay_and_costs(self):
        day, first, second = "2026-12-01", "2026-12-02", "2026-12-03"
        code, missing = "SH600000", "SH600001"
        for symbols in ([code, missing], []):
            with self.subTest(symbols=symbols), TemporaryDirectory(dir=ledger.HERE) as directory:
                root = Path(directory)
                signal = self.signal(root / "signals", day, symbols)
                market = self.market(root / "market.json", first, symbols[:1])
                with patch.object(ledger, "now", return_value=ledger.cutoff(day, 18)):
                    ledger.init(root, day, ledger.HERE.parent / "PROTOCOL.md")
                    with self.assertRaisesRegex(ValueError, "before close"):
                        ledger.settle(root, first, market)
                with patch.object(ledger, "now", return_value=ledger.cutoff(first, 9, 15)):
                    with self.assertRaisesRegex(ValueError, "sealing window"):
                        ledger.seal(root, day, first, signal)
                with patch.object(ledger, "now", return_value=ledger.cutoff(day, 18)):
                    ledger.seal(root, day, first, signal)
                with patch.object(ledger, "now", return_value=ledger.cutoff(first, 16)):
                    result = ledger.settle(root, first, market)
                    self.assertEqual(result, ledger.settle(root, first, market))
                    primary = result["accounts"]["peer_diffusion"]
                    if symbols:
                        self.assertEqual(primary["positions"], {code: 1800})
                        self.assertAlmostEqual(primary["trades"][0]["fee"], 14.18)
                        self.assertEqual(primary["session_execution_counts"]["blocked_missing"], 1)
                    else:
                        self.assertEqual(primary["balances"]["nav"], 200000)
                        self.assertEqual(primary["trades"], [])
                    ledger.seal(root, first, second, self.signal(signal, first, symbols))
                with patch.object(ledger, "now", return_value=ledger.cutoff(second, 16)):
                    result = ledger.settle(root, second, self.market(market, second, symbols))
                    self.assertEqual(result["accounts"]["peer_diffusion"]["trades"], [])

    def test_declared_dividend_and_limit(self):
        anchor, record, ex_date = "2026-12-01", "2026-12-02", "2026-12-03"
        purchased, limit_up = "SH600000", "SH600001"
        with TemporaryDirectory(dir=ledger.HERE) as directory:
            root = Path(directory)
            signal_dir = root / "signals"
            symbols = [purchased, limit_up]
            signal = self.signal(signal_dir, anchor, symbols)
            market = self.market(root / "market.json", record, symbols)
            first = json.loads(market.read_text())
            first["quotes"][1]["upper_limit"] = 10
            first["cash_distributions"] = [dict(code=purchased, record_date=record,
                                                ex_date=ex_date, payment_date=ex_date, per_share=.2)]
            market.write_text(json.dumps(first))
            with patch.object(ledger, "now", return_value=ledger.cutoff(anchor, 18)):
                ledger.init(root, anchor, ledger.HERE.parent / "PROTOCOL.md")
                ledger.seal(root, anchor, record, signal)
            with patch.object(ledger, "now", return_value=ledger.cutoff(record, 18)):
                result = ledger.settle(root, record, market)["accounts"]["peer_diffusion"]
                self.assertEqual(result["positions"], {purchased: 1800})
                self.assertEqual(result["session_execution_counts"]["blocked_limit"], 1)
                self.assertEqual(result["dividends"][0]["amount"], 360)
                ledger.seal(root, record, ex_date, self.signal(signal_dir, record, symbols))
            market = self.market(market, ex_date, symbols)
            second = json.loads(market.read_text())
            second["quotes"][0].update(open=9.8, close=9.8, factor=10 / 9.8)
            market.write_text(json.dumps(second))
            with patch.object(ledger, "now", return_value=ledger.cutoff(ex_date, 18)):
                result = ledger.settle(root, ex_date, market)["accounts"]["peer_diffusion"]
                self.assertEqual(result["balances"]["dividend_cash"], 360)
                self.assertEqual(result["balances"]["tax_liability"], 72)
                self.assertEqual(result["action_blocks"], [])
