"""
data_audit_1.py -- internal-consistency + survivorship audit of data/qlib/cn_data_v2.

No network.  Everything is derived from the .bin files with my own reader and
from the instruments/*.txt metadata, independent of tools/dataset/.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\data_audit_1.py
"""
from __future__ import annotations

import os
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
D = WS / "data" / "qlib" / "cn_data_v2"
OUT = WS / "experiments" / "audit"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def cal() -> pd.DatetimeIndex:
    return pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])


def read_bin(p: Path):
    raw = p.read_bytes()
    st = struct.unpack("<f", raw[:4])[0]
    return int(st), np.frombuffer(raw[4:], dtype="<f4").astype(np.float64)


def load_field(code: str, field: str, C: pd.DatetimeIndex):
    p = D / "features" / code.lower() / f"{field}.day.bin"
    if not p.exists():
        return None
    st, v = read_bin(p)
    return pd.Series(v, index=C[st: st + len(v)])


def read_instruments(name: str):
    rows = []
    for line in open(D / "instruments" / f"{name}.txt", encoding="utf-8"):
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            rows.append((parts[0], pd.Timestamp(parts[1]), pd.Timestamp(parts[2])))
    return pd.DataFrame(rows, columns=["code", "start", "end"])


def main():
    C = cal()
    last = C[-1]
    say("=" * 120)
    say("DATA AUDIT 1 -- data/qlib/cn_data_v2  (internal consistency + survivorship)")
    say("=" * 120)
    say(f"calendar: {len(C)} days  {C[0].date()} .. {C[-1].date()}")
    say(f"calendar monotonic: {C.is_monotonic_increasing}   unique: {C.is_unique}")

    feats = sorted(p.name for p in (D / "features").iterdir() if p.is_dir())
    say(f"feature dirs: {len(feats)}")

    allrows = read_instruments("all")
    say(f"instruments/all.txt: {len(allrows)} rows, {allrows.code.nunique()} unique codes")

    # ------------------------------------------------------------------
    # 1. SURVIVORSHIP
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[1] SURVIVORSHIP / DELISTING COVERAGE  <-- the blocking question")
    say("=" * 120)
    ended = allrows[allrows.end < last]
    alive = allrows[allrows.end >= last]
    say(f"    rows ending BEFORE the last calendar day ({last.date()}): "
        f"{len(ended)}  ({len(ended)/len(allrows):.2%})")
    say(f"    rows still 'alive' at the end:                          "
        f"{len(alive)}  ({len(alive)/len(allrows):.2%})")
    say("")
    say("    end-date distribution by CALENDAR YEAR (top 15):")
    yc = Counter(ended.end.dt.year)
    for y, n in sorted(yc.items()):
        say(f"       {y}  {n:5d}")
    say("")
    say("    the suspicious cluster at 2025-09-30:")
    c2025 = ended[ended.end == pd.Timestamp("2025-09-30")]
    say(f"       exactly 2025-09-30 : {len(c2025)} instruments")
    if len(c2025):
        say(f"       sample codes: {sorted(c2025.code)[:12]}")
        say(f"       exchange mix: {Counter(c[:2] for c in c2025.code)}")
        say(f"       board mix   : {Counter('BJ' if c.startswith('BJ') else ('STAR' if c[2:5]=='688' else ('CHINEXT' if c[:2]=='SZ' and c[2:4]=='30' else 'MAIN')) for c in c2025.code)}")

    # ------------------------------------------------------------------
    # 2. first/last OBSERVATION vs declared instrument range
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[2] DECLARED RANGE vs ACTUAL DATA RANGE (sampled)")
    say("=" * 120)
    rng = np.random.default_rng(20260930)
    sample = list(rng.choice(feats, size=min(400, len(feats)), replace=False))
    mism = []
    for code in sample:
        s = load_field(code, "close", C)
        if s is None:
            mism.append((code, "no close.day.bin"))
            continue
        nz = s.dropna()
        if len(nz) == 0:
            mism.append((code, "all-NaN close"))
            continue
        row = allrows[allrows.code.str.lower() == code.lower()]
        if row.empty:
            mism.append((code, "not in all.txt"))
            continue
        ds, de = nz.index[0], nz.index[-1]
        ds0, de0 = row.iloc[0]["start"], row.iloc[0]["end"]
        if ds != ds0 or de != de0:
            mism.append((code, f"declared {ds0.date()}..{de0.date()} actual {ds.date()}..{de.date()}"))
    say(f"    sampled {len(sample)} instruments; declared-vs-actual mismatches: {len(mism)}")
    for m in mism[:15]:
        say(f"       {m[0]:12s} {m[1]}")

    # ------------------------------------------------------------------
    # 3. suspension handling
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[3] SUSPENSION HANDLING (NaN vs forward-fill vs zero)")
    say("=" * 120)
    tot_nan = tot_rows = 0
    ff_hits = 0
    zero_vol_nan_px = 0
    nan_with_vol_examples = []
    for code in sample[:200]:
        c = load_field(code, "close", C)
        v = load_field(code, "volume", C)
        if c is None:
            continue
        tot_rows += len(c)
        nanmask = c.isna()
        tot_nan += int(nanmask.sum())
        if v is not None:
            m = nanmask & (v.reindex(c.index).fillna(0) > 0)
            n = int(m.sum())
            zero_vol_nan_px += n
            if n and len(nan_with_vol_examples) < 5:
                nan_with_vol_examples.append((code, [str(d.date()) for d in c.index[m][:4]]))
        nz = c.dropna()
        if len(nz) < 20:
            continue
        chg = nz.diff()
        run = mx = 0
        for x in chg.to_numpy():
            if x == 0:
                run += 1
                mx = max(mx, run)
            else:
                run = 0
        if mx >= 10:
            ff_hits += 1
    say(f"    close cells inspected: {tot_rows}   NaN (suspended/no-data): {tot_nan} "
        f"({tot_nan/max(1,tot_rows):.3%})")
    say("    NOTE: the denominator above includes the whole 2000-2026 calendar, so this")
    say("    rate is an upper bound; inside each instrument's declared active range it is")
    say("    much lower (see [2]).")
    say(f"    NaN close WITH non-zero volume: {zero_vol_nan_px}  (should be 0)")
    for e in nan_with_vol_examples:
        say(f"        e.g. {e[0]} on {e[1]}")
    say(f"    instruments with a >=10-day constant-price run: {ff_hits} / 200 sampled")
    say("    -> a long constant run is the forward-fill signature; a real suspended")
    say("       stock in qlib convention has NaN, not a repeated price.")

    # ------------------------------------------------------------------
    # 3b. known delisted / merged names -- the sharpest survivorship test
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[3b] KNOWN DELISTED / MERGED / SUSPENDED-FOR-YEARS NAMES present in the panel?")
    say("=" * 120)
    known_delisted = [
        ("SH600001", "邯郸钢铁 (merged into 河北钢铁 2009)"),
        ("SH600002", "齐鲁石化 (delisted 2006)"),
        ("SH600005", "武钢股份 (merged into 宝钢 2016)"),
        ("SH600065", "*ST联谊 (delisted 2007)"),
        ("SH600087", "退市长油 (delisted 2014, first delisting)"),
        ("SH600102", "莱钢股份 (merged 2011)"),
        ("SH600181", "云大科技 (delisted 2007)"),
        ("SH600205", "山东铝业 (delisted 2007)"),
        ("SH600296", "S兰铝 (merged 2007)"),
        ("SH600357", "承德钒钛 (merged 2010)"),
        ("SH600472", "包头铝业 (merged 2008)"),
        ("SH600627", "上电股份 (merged 2008)"),
        ("SH600631", "百联股份 (merged 2011)"),
        ("SH600632", "华联商厦 (delisted 2004)"),
        ("SH600786", "东方锅炉 (merged 2008)"),
        ("SH600842", "中西药业 (merged 2010)"),
        ("SH600849", "上海医药 (merged 2011)"),
        ("SH600991", "广汽长丰 (merged 2012)"),
        ("SH601268", "*ST二重 (delisted 2015)"),
        ("SH600806", "*ST昆机 (delisted 2019)"),
        ("SZ000003", "PT金田A (delisted 2002)"),
        ("SZ000013", "*ST石化A (delisted 2004)"),
        ("SZ000024", "招商地产 (merged 2015)"),
        ("SZ000025", "特力A? (still listed - control)"),
        ("SZ000406", "石油大明 (delisted 2006)"),
        ("SZ000527", "美的电器 (merged 2013)"),
        ("SZ000542", "TCL通讯 (merged 2004)"),
        ("SZ000578", "盐湖集团 (merged 2011)"),
        ("SZ000594", "国恒退 (delisted 2015)"),
        ("SZ000618", "吉林化工 (delisted 2006)"),
        ("SZ000620", "新华联? (control)"),
        ("SZ000653", "ST九州 (delisted 2004)"),
        ("SZ000689", "ST汕头 (delisted 2005)"),
        ("SZ000730", "*ST环保 (delisted 2004)"),
        ("SZ000763", "锦州石化 (delisted 2006)"),
        ("SZ000787", "*ST创智 (delisted 2013)"),
        ("SZ000805", "*ST炎黄 (delisted 2013)"),
        ("SZ000817", "辽河油田 (delisted 2006)"),
        ("SZ000866", "扬子石化 (delisted 2006)"),
        ("SZ000956", "中原油气 (delisted 2006)"),
        ("SZ002450", "康得新 (delisted 2021)"),
        ("SZ002604", "龙力生物 (delisted 2021)"),
        ("SZ300216", "千山药机 (delisted 2021)"),
        ("SH600086", "东方金钰 (delisted 2021)"),
        ("SH600485", "*ST信威 (delisted 2021)"),
        ("SZ000939", "凯迪退 (delisted 2020)"),
        ("SH600891", "秋林集团 (delisted 2021)"),
    ]
    codes_lower = {c.lower() for c in allrows.code}
    featset = set(feats)
    found, missing = [], []
    for code, desc in known_delisted:
        hit = code.lower() in codes_lower or code.lower() in featset
        (found if hit else missing).append((code, desc))
    say(f"    checked {len(known_delisted)} well-known delisted/merged names")
    say(f"    PRESENT: {len(found)}    MISSING: {len(missing)}")
    if missing:
        say("    missing names:")
        for c, d in missing:
            say(f"       {c}  {d}")
    say("")
    say("    end dates of the found delisted names:")
    for c, d in found[:14]:
        row = allrows[allrows.code.str.lower() == c.lower()]
        if not row.empty:
            r = row.iloc[0]
            say(f"       {c}  {r['start'].date()} .. {r['end'].date()}   {d}")
    json.dump({"known_checked": len(known_delisted), "present": len(found),
               "missing": [c for c, _ in missing]},
              open(OUT / "data_audit_1_known_delisted.json", "w", encoding="utf-8"), indent=2)

    # ------------------------------------------------------------------
    # 4. field identities
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[4] FIELD IDENTITIES  (close*volume ?= amount ; adjclose ?= close ; factor>0)")
    say("=" * 120)
    id_rows = []
    for code in sample[:120]:
        c = load_field(code, "close", C)
        v = load_field(code, "volume", C)
        a = load_field(code, "amount", C)
        ac = load_field(code, "adjclose", C)
        f = load_field(code, "factor", C)
        if any(x is None for x in (c, v, a, f)):
            continue
        m = c.notna() & v.notna() & a.notna()
        if m.sum() < 50:
            continue
        lhs = (c[m] * v[m]).to_numpy()
        rhs = a[m].to_numpy()
        rel = np.abs(lhs - rhs) / np.maximum(np.abs(rhs), 1e-9)
        fac_ok = bool((f.dropna() > 0).all())
        adj_eq = None
        if ac is not None:
            mm = c.notna() & ac.notna()
            adj_eq = float((c[mm] - ac[mm]).abs().max()) if mm.sum() else None
        id_rows.append((code, float(np.median(rel)), float(rel.max()), fac_ok, adj_eq))
    dfi = pd.DataFrame(id_rows, columns=["code", "med_rel", "max_rel", "factor_pos", "max_abs_close_minus_adjclose"])
    say(f"    instruments checked: {len(dfi)}")
    say(f"    median relative error of close*volume vs amount : "
        f"median={dfi.med_rel.median():.3e}  p95={dfi.med_rel.quantile(0.95):.3e}  "
        f"max={dfi.med_rel.max():.3e}")
    say(f"    instruments whose MEDIAN rel err > 1e-3        : "
        f"{int((dfi.med_rel > 1e-3).sum())}")
    say(f"    factor > 0 everywhere                          : {int(dfi.factor_pos.sum())}/{len(dfi)}")
    if dfi.max_abs_close_minus_adjclose.notna().any():
        say(f"    max |close - adjclose| (median over names)     : "
            f"{dfi.max_abs_close_minus_adjclose.median():.3e}")

    # ------------------------------------------------------------------
    # 5. factor behaviour
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[5] FACTOR BEHAVIOUR  (jump frequency, direction, NaN)")
    say("=" * 120)
    stats = []
    for code in sample[:300]:
        f = load_field(code, "factor", C)
        c = load_field(code, "close", C)
        if f is None or c is None:
            continue
        f = f.reindex(C)
        m = f.notna() & c.notna()
        if m.sum() < 100:
            continue
        fs = f[m]
        ratio = fs / fs.shift(1)
        jumps = ratio[(ratio - 1).abs() > 1e-6]
        n_obs = len(fs)
        yrs = (fs.index[-1] - fs.index[0]).days / 365.25
        stats.append({
            "code": code, "n": n_obs, "years": yrs,
            "n_jumps": int(len(jumps)),
            "jumps_per_year": len(jumps) / max(yrs, 0.1),
            "n_down": int((jumps < 1).sum()), "n_up": int((jumps > 1).sum()),
            "min_ratio": float(jumps.min()) if len(jumps) else np.nan,
            "max_ratio": float(jumps.max()) if len(jumps) else np.nan,
            "factor_nan": int(f.isna().sum()),
            "factor_first": float(fs.iloc[0]), "factor_last": float(fs.iloc[-1]),
        })
    F = pd.DataFrame(stats)
    say(f"    instruments analysed: {len(F)}")
    say(f"    factor jumps per year : median={F.jumps_per_year.median():.2f}  "
        f"p10={F.jumps_per_year.quantile(.1):.2f}  p90={F.jumps_per_year.quantile(.9):.2f}  "
        f"max={F.jumps_per_year.max():.2f}")
    say(f"    instruments with ZERO factor jumps over their life: "
        f"{int((F.n_jumps == 0).sum())} ({(F.n_jumps==0).mean():.2%})")
    say(f"    jump direction: down={int(F.n_down.sum())}  up={int(F.n_up.sum())}  "
        f"(cash dividends & splits lower the factor, reverse splits raise it)")
    say(f"    factor NaN cells (over the analysed names): {int(F.factor_nan.sum())}")
    F.to_csv(OUT / "data_audit_factor_stats.csv", index=False)

    # factor direction sanity on an ex-dividend example
    ex = F.sort_values("n_jumps", ascending=False).head(3)
    say("")
    say("    example: the 3 names with the most factor jumps")
    for code in ex.code:
        f = load_field(code, "factor", C)
        c = load_field(code, "close", C)
        m = f.notna() & c.notna()
        fs = f[m]
        ratio = fs / fs.shift(1)
        j = ratio[(ratio - 1).abs() > 1e-6]
        say(f"      {code}: {len(j)} jumps, e.g. " +
            ", ".join(f"{d.date()}:{v:.6f}" for d, v in list(j.items())[:4]))

    # ------------------------------------------------------------------
    # 6. change field: raw or adjusted?
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[6] `change` FIELD SEMANTICS  (raw pct-change or adjusted?)")
    say("=" * 120)
    res = []
    for code in sample[:200]:
        c = load_field(code, "close", C)
        ch = load_field(code, "change", C)
        f = load_field(code, "factor", C)
        if c is None or ch is None or f is None:
            continue
        m = c.notna() & ch.notna() & f.notna()
        if m.sum() < 200:
            continue
        c, ch, f = c[m], ch[m], f[m]
        adj_ret = c / c.shift(1) - 1
        raw = c / f
        raw_ret = raw / raw.shift(1) - 1
        d_adj = (ch - adj_ret).abs().max()
        d_raw = (ch - raw_ret).abs().max()
        res.append((code, float(d_adj), float(d_raw)))
    R = pd.DataFrame(res, columns=["code", "max_err_vs_adj", "max_err_vs_raw"])
    say(f"    instruments: {len(R)}")
    say(f"    max|change - ADJUSTED return| : median={R.max_err_vs_adj.median():.3e}  "
        f"p95={R.max_err_vs_adj.quantile(.95):.3e}")
    say(f"    max|change - RAW return|      : median={R.max_err_vs_raw.median():.3e}  "
        f"p95={R.max_err_vs_raw.quantile(.95):.3e}")
    verdict = ("ADJUSTED (total-return) series" if R.max_err_vs_adj.median() < R.max_err_vs_raw.median()
               else "RAW price series")
    say(f"    => `change` tracks the {verdict}")
    say("    NOTE: A-share price limits apply to the RAW price.  If `change` is the")
    say("    adjusted return, a limit-down that coincides with an ex-dividend day can be")
    say("    missed.  This is quantified in section 7.")

    # ------------------------------------------------------------------
    # 7. limit-up / limit-down detection + ex-div interaction
    # ------------------------------------------------------------------
    say("")
    say("=" * 120)
    say("[7] LIMIT DETECTION (and ex-dividend interaction)")
    say("=" * 120)
    lim_rows = []
    for code in sample[:200]:
        c = load_field(code, "close", C)
        ch = load_field(code, "change", C)
        f = load_field(code, "factor", C)
        if c is None or ch is None or f is None:
            continue
        m = c.notna() & ch.notna() & f.notna()
        if m.sum() < 200:
            continue
        c2, ch2, f2 = c[m], ch[m], f[m]
        raw = c2 / f2
        raw_ret = (raw / raw.shift(1) - 1)
        fac_chg = (f2 / f2.shift(1) - 1).abs() > 1e-6
        up_adj = ch2 >= 0.095
        dn_adj = ch2 <= -0.095
        up_raw = raw_ret >= 0.095
        dn_raw = raw_ret <= -0.095
        lim_rows.append({
            "code": code,
            "up_adj": int(up_adj.sum()), "dn_adj": int(dn_adj.sum()),
            "up_raw": int(up_raw.sum()), "dn_raw": int(dn_raw.sum()),
            "missed_up": int((up_raw & ~up_adj).sum()),
            "missed_dn": int((dn_raw & ~dn_adj).sum()),
            "missed_on_exdiv": int(((up_raw & ~up_adj) | (dn_raw & ~dn_adj))[fac_chg.reindex(ch2.index, fill_value=False)].sum()),
        })
    L = pd.DataFrame(lim_rows)
    say(f"    instruments: {len(L)}")
    say(f"    limit-UP days  : adjusted-rule={int(L.up_adj.sum())}   raw-rule={int(L.up_raw.sum())}")
    say(f"    limit-DOWN days: adjusted-rule={int(L.dn_adj.sum())}   raw-rule={int(L.dn_raw.sum())}")
    say(f"    days a RAW-based limit is MISSED by an adjusted `change` rule: "
        f"up={int(L.missed_up.sum())}  dn={int(L.missed_dn.sum())}  "
        f"(of which on factor-change days: {int(L.missed_on_exdiv.sum())})")
    say(f"    per-instrument rate: {L.missed_up.sum()+L.missed_dn.sum()} / "
        f"{int(L.up_raw.sum()+L.dn_raw.sum())} = "
        f"{(L.missed_up.sum()+L.missed_dn.sum())/max(1,int(L.up_raw.sum()+L.dn_raw.sum())):.4%}")

    (OUT / "data_audit_1_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    json.dump({
        "n_rows_all": int(len(allrows)),
        "n_ended_before_last": int(len(ended)),
        "pct_ended": float(len(ended) / len(allrows)),
        "end_year_counts": {int(k): int(v) for k, v in yc.items()},
        "n_exactly_2025_09_30": int(len(c2025)),
    }, open(OUT / "data_audit_1_survivorship.json", "w", encoding="utf-8"), indent=2)
    say("")
    say("wrote data_audit_1_console.txt / data_audit_1_survivorship.json / data_audit_factor_stats.csv")


if __name__ == "__main__":
    main()
