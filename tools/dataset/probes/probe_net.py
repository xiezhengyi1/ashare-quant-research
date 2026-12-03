# -*- coding: utf-8 -*-
"""网络连通性与东财备用入口诊断。"""
import socket
import ssl
import time
import requests

PATH = "/api/qt/stock/kline/get?secid=1.600000&fields1=f1,f2,f3&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt=0&beg=20260101&end=20500101"
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
     "Referer": "https://quote.eastmoney.com/"}

print("=== TCP connect 测试 (端口 443) ===")
for host in ["push2his.eastmoney.com", "push2.eastmoney.com", "quote.eastmoney.com",
             "pypi.org", "www.baidu.com"]:
    try:
        ip = socket.gethostbyname(host)
        t0 = time.time()
        s = socket.create_connection((host, 443), timeout=8)
        s.close()
        print(f"  {host:28s} ip={ip:16s} TCP OK {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"  {host:28s} TCP FAIL {type(e).__name__}: {e}")

print("\n=== 裸 TLS 握手（看是否 record layer failure）===")
for host in ["push2his.eastmoney.com", "quote.eastmoney.com", "pypi.org"]:
    try:
        ctx = ssl.create_default_context()
        t0 = time.time()
        with socket.create_connection((host, 443), timeout=8) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ss:
                print(f"  {host:28s} TLS OK {ss.version()} {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"  {host:28s} TLS FAIL {type(e).__name__}: {e}")

print("\n=== HTTPS 请求测试 ===")
tests = [
    ("pypi.org", "https://pypi.org/simple/"),
    ("baidu", "https://www.baidu.com/"),
    ("em quote", "https://quote.eastmoney.com/"),
    ("push2his https", "https://push2his.eastmoney.com" + PATH),
    ("push2his http", "http://push2his.eastmoney.com" + PATH),
    ("1.push2his", "https://1.push2his.eastmoney.com" + PATH),
    ("7.push2his", "https://7.push2his.eastmoney.com" + PATH),
    ("33.push2his", "https://33.push2his.eastmoney.com" + PATH),
    ("push2 https", "https://push2.eastmoney.com" + PATH),
    ("push2delay", "https://push2delay.eastmoney.com" + PATH),
]
for name, url in tests:
    try:
        r = requests.get(url, headers=H, timeout=15)
        body = r.text[:120].replace("\n", " ")
        print(f"  [{name:15s}] {r.status_code} len={len(r.text)} | {body}")
    except Exception as e:
        print(f"  [{name:15s}] FAIL {type(e).__name__}: {str(e)[:110]}")
