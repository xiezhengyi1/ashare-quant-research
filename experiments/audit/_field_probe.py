"""Field-semantics probe for cn_data_v2: what IS close / adjclose / factor / volume / amount?"""
import struct, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\data\qlib\cn_data_v2")
C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])


def rd(code, field):
    p = D / "features" / code.lower() / f"{field}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0])
    n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


for code in ["sh600000", "sz000001", "sz300750"]:
    print("=" * 110)
    print(code)
    df = pd.DataFrame({f: rd(code, f) for f in
                       ("close", "adjclose", "factor", "open", "high", "low", "volume", "amount", "change", "vwap")})
    for d in ["2024-06-03", "2020-09-01", "2026-09-29", "2019-07-05"]:
        t = pd.Timestamp(d)
        if t in df.index:
            r = df.loc[t]
            print(f"  {d}: close={r['close']:.4f} adjclose={r['adjclose']:.4f} factor={r['factor']:.6f} "
                  f"open={r['open']:.4f} high={r['high']:.4f} low={r['low']:.4f} vwap={r['vwap']:.4f}")
            print(f"            volume={r['volume']:.4e} amount={r['amount']:.4e} change={r['change']:.6f}")
            print(f"            close/factor={r['close']/r['factor']:.4f}  adjclose/factor={r['adjclose']/r['factor']:.4f}")
            print(f"            close*volume={r['close']*r['volume']:.4e}  adjclose*volume={r['adjclose']*r['volume']:.4e}  amount={r['amount']:.4e}")
            print(f"            (close*volume)/amount={(r['close']*r['volume'])/r['amount']:.6f}   factor={(r['factor']):.6f}")
    print()
    # large factor moves
    f = df["factor"].dropna()
    ratio = f / f.shift(1)
    big = ratio[(ratio - 1).abs() > 0.005]
    print(f"  factor: n={len(f)}  min={f.min():.6f} max={f.max():.6f}")
    print(f"  factor moves >0.5%: {len(big)} events (corporate actions)")
    for d, v in list(big.items())[:6]:
        print(f"      {d.date()}  ratio={v:.6f}   close={df.loc[d,'close']:.4f} "
              f"prev_close={df['close'].shift(1).loc[d]:.4f} raw={df.loc[d,'close']/df.loc[d,'factor']:.4f} "
              f"prev_raw={(df['close'].shift(1).loc[d])/(df['factor'].shift(1).loc[d]):.4f}")
    # daily drift of the factor
    dd = ratio.dropna()
    print(f"  |daily factor change|: median={ (dd-1).abs().median():.3e}  p99={(dd-1).abs().quantile(.99):.3e}  max={(dd-1).abs().max():.3e}")
