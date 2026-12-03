"""Read-only iFinD MCP adapter, using the existing local Codex credential."""
import json
import tomllib
import urllib.request
from datetime import datetime
from pathlib import Path

from .broker import SH, SYMBOLS


def query(tool, arguments):
    if tool not in ("security_highfreq_quotes", "get_security_indicators", "fetch_edb"):
        raise ValueError("Only read-only market and macro data tools are supported")
    config = tomllib.loads((Path.home() / ".codex/config.toml").read_text(encoding="utf-8"))["mcp_servers"]["hexin-ifind-ds-mcp"]
    headers = {**config["http_headers"], "Accept": "application/json, text/event-stream",
               "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}

    def rpc(payload):
        request = urllib.request.Request(config["url"], data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            session = response.headers.get("Mcp-Session-Id")
            if session:
                headers["Mcp-Session-Id"] = session
            body = response.read()
        return json.loads(body) if body else None

    rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "quantlab-paper", "version": "1.0"}}})
    headers["MCP-Protocol-Version"] = "2025-03-26"
    rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
    result = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": tool, "arguments": arguments}})
    if result["result"].get("isError"):
        raise ValueError(result["result"]["content"][0]["text"])
    payload = json.loads(result["result"]["content"][0]["text"])
    if payload["code"] != 1:
        raise ValueError(f"iFinD query failed: {payload['msg']}")
    return payload


def snapshot():
    payload = query("security_highfreq_quotes", {"market": "A股", "symbols": ",".join(SYMBOLS),
                    "indicators": "最新价,成交额,成交量,涨跌幅", "data_mode": "real_time"})
    table = payload["data"]["tables"]
    rows = [dict(zip(table[0], row)) for row in table[1:]]
    return [{"symbol": row["证券代码"], "name": row["证券简称"], "source": "iFinD",
             "time": datetime.fromisoformat(row["time"]).replace(tzinfo=SH).isoformat(),
             "price": row["最新价"], "amount": row["成交额"], "change_pct": row["涨跌幅"]} for row in rows]
