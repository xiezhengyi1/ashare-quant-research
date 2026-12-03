# -*- coding: utf-8 -*-
"""东方财富 (Eastmoney) HTTP 客户端 —— 日频 K 线。

数据源（无需 token，实测可用）:
  https://push2his.eastmoney.com/api/qt/stock/kline/get
    secid = <mkt>.<code>      mkt: 沪市=1, 深市=0
    klt   = 101               日线
    fqt   = 0 不复权 / 1 前复权 / 2 后复权
    beg/end = YYYYMMDD
  返回 data.klines 为字符串列表: "日期,开,收,高,低,成交量(手),成交额(元)"

注意:
  * push2.eastmoney.com 的 clist / ulist 列表接口当前返回 502（实测 2026-09-30），
    因此股票清单改用「代码空间全量扫描」得到（见 universe.py），这同时天然包含退市股。
  * 不复权与后复权返回的 volume 字段是同一个值（原始成交量，单位「手」），
    复权 volume 需自行用 factor 反推（见 build_csv.py）。
"""

from __future__ import annotations

import json
import random
import threading
import time

import requests

KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
    "Accept": "*/*",
    "Connection": "keep-alive",
}

# A 股代码空间（不含 B 股 900/200，不含北交所 4xx/8xx/920）
CODE_SPACE = [
    ("SH", 600000, 605999),  # 沪市主板
    ("SH", 688000, 689999),  # 科创板
    ("SZ", 1, 3999),         # 深市主板（含原中小板 002/003）
    ("SZ", 300000, 301999),  # 创业板
]

# 明显不是普通股票的名字关键字（指数 / 基金 / 债券 / 回购等）
NON_STOCK_KEYWORDS = (
    "指数", "基金", "ETF", "债", "回购", "优先", "LOF", "LOF基金", "国债", "企债", "指",
)


def market_of(code: str) -> int:
    """SH -> 1, SZ -> 0"""
    return 1 if code.upper().startswith("SH") else 0


def secid(code: str) -> str:
    return f"{market_of(code)}.{code[2:]}"


def candidate_codes() -> list[str]:
    """全部候选 A 股代码（含已退市），顺序固定以保证可复现。"""
    out: list[str] = []
    for prefix, lo, hi in CODE_SPACE:
        width = 6
        for n in range(lo, hi + 1):
            out.append(f"{prefix}{n:0{width}d}")
    return out


def kline_url(code: str, fqt: int, beg: str = "19900101", end: str = "20500101") -> str:
    return (
        f"{KLINE_URL}?secid={secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt={fqt}&beg={beg}&end={end}"
    )


class EMClient:
    """带重试 + 指数退避的东财客户端（线程安全）。"""

    def __init__(self, workers: int = 10, max_retries: int = 4, base_sleep: float = 0.6,
                 timeout: float = 30.0):
        self.workers = workers
        self.max_retries = max_retries
        self.base_sleep = base_sleep
        self.timeout = timeout
        self._local = threading.local()
        self._lock = threading.Lock()
        self.n_ok = 0
        self.n_empty = 0
        self.n_fail = 0
        self.errors: list[str] = []

    @property
    def session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update(HEADERS)
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=self.workers * 2, pool_maxsize=self.workers * 2, max_retries=0
            )
            s.mount("https://", adapter)
            s.mount("http://", adapter)
            self._local.session = s
        return s

    def get_json(self, url: str) -> dict:
        """GET + 重试。失败抛最后一次异常。"""
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self.session.get(url, timeout=self.timeout)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return json.loads(r.text)
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < self.max_retries:
                    sleep = self.base_sleep * (2 ** attempt) + random.uniform(0, 0.4)
                    time.sleep(sleep)
        raise RuntimeError(f"get_json failed after {self.max_retries + 1} tries: {last!r}")

    def fetch_kline(self, code: str, fqt: int) -> dict:
        """返回 {'name':str|None,'klines':list[str]}；代码不存在时 klines 为空。"""
        j = self.get_json(kline_url(code, fqt))
        data = j.get("data")
        if not data:
            with self._lock:
                self.n_empty += 1
            return {"name": None, "klines": []}
        with self._lock:
            self.n_ok += 1
        return {"name": data.get("name"), "klines": data.get("klines") or []}

    def note_fail(self, msg: str) -> None:
        with self._lock:
            self.n_fail += 1
            if len(self.errors) < 200:
                self.errors.append(msg)
