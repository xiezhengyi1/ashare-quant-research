"""Probe: is $close adjusted? is $vwap usable? what does Alpha158vwap do?"""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import qlib  # noqa: E402
sys.path.append(_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import expy  # noqa: E402

expy.bootstrap()
from quantlab.alpha import qdata  # noqa: E402

URI = expy.DEFAULT_PROVIDER_URI
expy.init_qlib(str(URI))
from qlib.data import D  # noqa: E402

insts = ["SH600000", "SZ000001", "SH601318", "SZ000002", "SH600519"]
df = D.features(insts, ["$close", "$factor", "$change", "$vwap", "$volume", "$amount"], start_time="2015-01-01", end_time="2020-08-31")
df.columns = ["close", "factor", "change", "vwap", "volume", "amount"]
print("shape", df.shape)
print("NaN fraction per column:")
print(df.isna().mean())

w = df["close"].unstack("instrument")
f = df["factor"].unstack("instrument")
ch = df["change"].unstack("instrument")

raw_ret = w.pct_change()
adj_ret_a = (w / f).pct_change()          # close/factor
adj_ret_b = (w * f).pct_change()          # close*factor

for name, r in [("raw", raw_ret), ("close/factor", adj_ret_a), ("close*factor", adj_ret_b)]:
    err = (r - ch).abs().mean().mean()
    print(f"{name:14s} mean|ret - stored change| = {err:.3e}")

print("\nfactor range:", float(f.min().min()), float(f.max().max()))
print("factor nunique per inst:", f.nunique().to_dict())

print("\nvwap NaN frac:", df["vwap"].isna().mean())
print("amount NaN frac:", df["amount"].isna().mean())

# What is stored in change vs close ratio for SH600000 around a big move?
print("\nSH600000 sample:")
print(df.loc[(slice("2019-01-02", "2019-01-10"), "SH600000"), :])
