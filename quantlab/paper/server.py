"""Run: python -m quantlab.paper.server --port 8766"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .broker import PaperBroker, SYMBOLS
from .ifind import snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--db", type=Path, default=Path("output/paper/account.sqlite"))
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    broker = PaperBroker(args.db)

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            routes = {"/health": lambda: {"mode": "paper", "symbols": SYMBOLS, "broker_connected": False},
                      "/account": broker.account, "/quotes": broker.quotes,
                      "/orders": lambda: broker.rows("orders"), "/fills": lambda: broker.rows("fills")}
            if self.path not in routes:
                self.send(404, {"error": "unknown endpoint"})
                return
            self.send(200, routes[self.path]())

        def do_POST(self):
            if self.headers.get("Content-Type") != "application/json":
                self.send(415, {"error": "Content-Type must be application/json"})
                return
            if self.path not in ("/refresh", "/orders", "/cancel"):
                self.send(404, {"error": "unknown endpoint"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/refresh":
                    quotes = snapshot()
                    result = {"quotes": quotes, "account": broker.ingest(quotes)}
                elif self.path == "/orders":
                    result = broker.submit(**body)
                else:
                    result = broker.cancel(**body)
            except (ValueError, TypeError, KeyError) as error:
                self.send(400, {"error": str(error)})
                return
            except OSError as error:
                self.send(502, {"error": f"Market-data request failed: {type(error).__name__}"})
                return
            self.send(200, result)

    print(f"Paper API http://127.0.0.1:{args.port}; db={args.db.resolve()}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
