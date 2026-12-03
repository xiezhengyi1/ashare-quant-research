"""Phase-0 smoke test: verify venv + qlib data access + estimate feature build cost."""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import qlib  # noqa: E402  must be imported before _ROOT joins sys.path
sys.path.append(_ROOT)

from quantlab.alpha import expy  # noqa: E402

expy.bootstrap()
from quantlab.alpha import qdata  # noqa: E402

URI = expy.DEFAULT_PROVIDER_URI

t0 = time.time()
cal = qdata.get_calendar(URI, "2008-01-01", "2020-08-31")
print(f"calendar {cal[0].date()}..{cal[-1].date()} n={len(cal)}  [{time.time()-t0:.1f}s]")

t0 = time.time()
mask = qdata.membership_mask(URI, "csi300", cal)
print(f"membership mask {mask.shape} members/day mean={mask.sum(1).mean():.1f}  [{time.time()-t0:.1f}s]")

insts = qdata.universe_instruments(URI, "csi300", "2008-01-01", "2020-08-31")
print(f"universe union n={len(insts)}")

# --- raw panel timing on a small subset first
t0 = time.time()
raw_small = qdata.load_raw(URI, insts[:20], "2019-01-01", "2020-08-31", use_cache=False)
print(f"raw 20 insts 20 months: {raw_small.shape}  [{time.time()-t0:.1f}s]")
print(raw_small.head(2))

# --- alpha158 throughput probe on a small subset
fields, names = qdata.feature_config("alpha158", "csi300", "2008-01-01", "2020-08-31")
print(f"alpha158 fields={len(fields)} names={len(names)} sample={names[:4]} {names[-3:]}")
print("expr sample:", fields[:3])

t0 = time.time()
feat_small = qdata.load_features(URI, "alpha158", "csi300", "2019-01-01", "2020-08-31", use_cache=False)
print(f"alpha158 full universe 20 months: {feat_small.shape}  [{time.time()-t0:.1f}s]")

bench = qdata.load_benchmark(URI, "SH000300", "2017-01-01", "2020-08-31", use_cache=False)
print("bench", bench.shape, bench.head(2).to_dict(), bench.tail(1).to_dict())
print("SMOKE TEST OK")
