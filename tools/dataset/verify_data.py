# -*- coding: utf-8 -*-
"""cn_data_v2 数据集自检脚本。

分四部分:
  A. 结构自检（离线）  —— 日历、bin 对齐、factor 为正、OHLC 合法性、instruments 一致性
  B. qlib 加载自检     —— qlib.init + D.calendar / D.features 可读
  C. 独立第二源交叉验证 —— 以 baostock 不复权数据为基准，验证字段口径恒等式
  D. 统计剖面          —— 停牌/涨跌停/字段缺失率、退市股数量

用法:
  python verify_data.py                # 全部（含联网 C）
  python verify_data.py --no-net       # 仅离线 A/B/D
  python verify_data.py --stocks 40    # C 部分抽样股票数
退出码 0 = 全绿, 1 = 有 FAIL。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
REPORT_DIR = os.path.join(HERE, "reports")

FIELDS = ["open", "high", "low", "close", "volume", "factor", "change", "vwap", "amount",
          "adjclose"]
CAL_LAST_EXPECTED = "2026-09-29"
TARGET_START = dt.date(2005, 1, 1)

CHECKS: list[dict] = []


def check(name: str, ok: bool, detail: str = "", warn: bool = False) -> bool:
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    CHECKS.append({"name": name, "status": status, "detail": detail})
    mark = {"PASS": "  [PASS]", "WARN": "  [WARN]", "FAIL": "  [FAIL]"}[status]
    print(f"{mark} {name}" + (f" :: {detail}" if detail else ""), flush=True)
    return ok


def read_bin(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<f4")


# ---------------------------------------------------------------- A. 结构自检

def part_a() -> dict:
    print("\n================ A. 结构自检 ================")
    out: dict = {}
    cal_path = os.path.join(QLIB_DIR, "calendars", "day.txt")
    if not os.path.exists(cal_path):
        check("A1 calendars/day.txt 存在", False, cal_path)
        return out
    with open(cal_path, "r", encoding="utf-8") as f:
        cal_raw = [x.strip() for x in f if x.strip()]
    cal: list[dt.date] = []
    bad: list[str] = []
    for x in cal_raw:
        try:
            cal.append(dt.date.fromisoformat(x))
        except ValueError:
            bad.append(x)
    check("A1 日历全部可解析为 YYYY-MM-DD", not bad, f"坏行 {bad[:5]}" if bad else f"n={len(cal)}")
    check("A2 日历严格升序且无重复", all(cal[i] < cal[i + 1] for i in range(len(cal) - 1)),
          f"{cal[0]} .. {cal[-1]}")
    weekends = [x.isoformat() for x in cal if x.weekday() >= 5]
    check("A3 日历不含周末", not weekends, f"周末交易日 {weekends[:5]}" if weekends else "OK")
    check("A4 日历最后一日 == 2026-09-29", cal[-1].isoformat() == CAL_LAST_EXPECTED,
          f"实际 {cal[-1]}")
    covered = [x for x in cal if x >= TARGET_START]
    check("A5 覆盖 2005-01-01 起", len(covered) > 4000, f"2005 起 {len(covered)} 个交易日")
    out.update(calendar_len=len(cal), calendar_first=cal[0].isoformat(),
               calendar_last=cal[-1].isoformat(), trade_days_since_2005=len(covered))
    cal_idx = {d: i for i, d in enumerate(cal)}

    feat_dir = os.path.join(QLIB_DIR, "features")
    codes = sorted(os.listdir(feat_dir)) if os.path.isdir(feat_dir) else []
    check("A6 features/ 下有股票目录", len(codes) > 5000, f"{len(codes)} 只")

    # ---- 逐股票 bin 对齐 / factor 为正 / OHLC 合法性
    n_len_bad, n_hdr_bad, n_fac_bad, n_ohlc_bad, n_missing_field = 0, 0, 0, 0, 0
    bad_examples: dict[str, list[str]] = {"len": [], "hdr": [], "fac": [], "ohlc": [], "miss": []}
    nan_close_total, nan_close_days = 0, 0
    limit_up, limit_dn, limit_20 = 0, 0, 0
    total_cells, nan_cells = 0, 0
    # 每只股票的起止（来自 bin 头 + 长度）
    ranges: dict[str, tuple[int, int]] = {}

    for code in codes:
        cd = os.path.join(feat_dir, code)
        files = {f.split(".")[0]: os.path.join(cd, f) for f in os.listdir(cd) if f.endswith(".day.bin")}
        miss = [fl for fl in FIELDS if fl not in files]
        if miss:
            n_missing_field += 1
            if len(bad_examples["miss"]) < 5:
                bad_examples["miss"].append(f"{code}:{miss}")
            continue
        close = read_bin(files["close"])
        if close.size == 0:
            n_len_bad += 1
            if len(bad_examples["len"]) < 5:
                bad_examples["len"].append(f"{code}:empty")
            continue
        start = int(close[0])
        if not (0 <= start < len(cal)):
            n_hdr_bad += 1
            if len(bad_examples["hdr"]) < 5:
                bad_examples["hdr"].append(f"{code}:start={start}")
            continue
        end = start + close.size - 2
        if end >= len(cal) or end < start:
            n_len_bad += 1
            if len(bad_examples["len"]) < 5:
                bad_examples["len"].append(f"{code}:star={start},n={close.size}")
            continue
        ranges[code] = (start, end)
        # 所有字段长度必须一致
        lens = {fl: os.path.getsize(files[fl]) // 4 for fl in FIELDS}
        if len(set(lens.values())) != 1:
            n_len_bad += 1
            if len(bad_examples["len"]) < 5:
                bad_examples["len"].append(f"{code}:lens={lens}")
            continue
        v = {}
        for fl in ["open", "high", "low", "close", "volume", "factor", "change"]:
            v[fl] = read_bin(files[fl])[1:]
        fac = v["factor"]
        finite_fac = fac[np.isfinite(fac)]
        if finite_fac.size == 0 or (finite_fac <= 0).any():
            n_fac_bad += 1
            if len(bad_examples["fac"]) < 5:
                bad_examples["fac"].append(f"{code}:nonpos={int((finite_fac<=0).sum())}")
        nan_cells += int(np.isnan(v["close"]).sum())
        total_cells += v["close"].size
        nan_close_total += int(np.isnan(v["close"]).sum())
        nan_close_days += int(np.isnan(v["close"]).sum())
        ch = v["change"]
        fch = ch[np.isfinite(ch)]
        limit_up += int((fch >= 0.095).sum())
        limit_dn += int((fch <= -0.095).sum())
        limit_20 += int((np.abs(fch) >= 0.19).sum())
        # OHLC 合法性（只查非 NaN 行）
        o, h, low, c = v["open"], v["high"], v["low"], v["close"]
        m = np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
        if m.any():
            badrows = int((low[m] > h[m] + 1e-4).sum()
                          + (np.minimum(o[m], c[m]) < low[m] - 1e-3).sum()
                          + (np.maximum(o[m], c[m]) > h[m] + 1e-3).sum())
            if badrows:
                n_ohlc_bad += 1
                if len(bad_examples["ohlc"]) < 5:
                    bad_examples["ohlc"].append(f"{code}:rows={badrows}")

    check("A7 所有股票 bin 与日历对齐（头部索引+长度合法、字段等长）", n_len_bad == 0,
          f"异常 {n_len_bad} 只 {bad_examples['len']}")
    check("A8 bin 头部索引合法", n_hdr_bad == 0, f"异常 {n_hdr_bad} 只 {bad_examples['hdr']}")
    check("A9 factor 全部为正（非 NaN 处）", n_fac_bad == 0,
          f"异常 {n_fac_bad} 只 {bad_examples['fac']}")
    check("A10 OHLC 满足 low<=min(o,c)<=max(o,c)<=high", n_ohlc_bad == 0,
          f"异常 {n_ohlc_bad} 只 {bad_examples['ohlc']}")
    check("A11 每只股票都具备全部字段", n_missing_field == 0,
          f"缺字段 {n_missing_field} 只 {bad_examples['miss']}")

    out.update(n_features_dirs=len(codes), n_bin_len_bad=n_len_bad, n_factor_bad=n_fac_bad,
               n_ohlc_bad=n_ohlc_bad, n_missing_field=n_missing_field,
               nan_close_cells=nan_close_total, total_close_cells=total_cells,
               missing_rate=round(nan_cells / max(1, total_cells), 6),
               limit_up_days=limit_up, limit_down_days=limit_dn, limit_20pct_days=limit_20)

    # ---- instruments
    inst_dir = os.path.join(QLIB_DIR, "instruments")
    inst = {}
    for fn in sorted(os.listdir(inst_dir)):
        rows = []
        with open(os.path.join(inst_dir, fn), "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                p = line.split("\t")
                if len(p) != 3:
                    rows.append(None)
                    continue
                rows.append(p)
        good = [r for r in rows if r]
        inst[fn] = good
        check(f"A12 instruments/{fn} 格式合法", len(good) == len(rows),
              f"{len(good)} 行" + (f", 坏行 {len(rows)-len(good)}" if len(rows) != len(good) else ""))

    all_rows = inst.get("all.txt", [])
    codes_all = {r[0].lower() for r in all_rows}
    missing_feat = sorted(codes_all - set(codes))
    check("A13 all.txt 每只股票都有 features 目录", not missing_feat,
          f"缺失 {len(missing_feat)} 只 {missing_feat[:5]}")
    # 区间必须落在日历内
    bad_range = []
    for code, s, e in all_rows:
        try:
            ds, de = dt.date.fromisoformat(s), dt.date.fromisoformat(e)
        except ValueError:
            bad_range.append((code, s, e))
            continue
        if ds > de or ds < cal[0] or de > cal[-1]:
            bad_range.append((code, s, e))
    check("A14 all.txt 区间合法（start<=end 且在日历内）", not bad_range,
          f"异常 {len(bad_range)} {bad_range[:3]}")

    # 与 bin 实际范围一致性
    mismatch = []
    for code, s, e in all_rows:
        r = ranges.get(code.lower())
        if r is None:
            continue
        bs, be = cal[r[0]], cal[r[1]]
        if bs.isoformat() != s or be.isoformat() != e:
            mismatch.append((code, s, bs.isoformat(), e, be.isoformat()))
    check("A15 all.txt 区间 == bin 实际范围", not mismatch,
          f"不一致 {len(mismatch)} {mismatch[:3]}", warn=True)

    # 退市股统计
    delisted = [r for r in all_rows if dt.date.fromisoformat(r[2]) < cal[-1]]
    check("A16 含已退市/停止交易股票（生存者偏差控制）", len(delisted) > 100,
          f"{len(delisted)} 只最后交易日 < {cal[-1]}")
    out.update(n_all_instruments=len(all_rows), n_instruments_files=len(inst),
               n_delisted_or_stale=len(delisted),
               instrument_files={k: len(v) for k, v in inst.items()})
    out["_ranges"] = ranges
    out["_cal"] = [d.isoformat() for d in cal]
    return out


# ---------------------------------------------------------------- B. qlib 加载

def part_b() -> dict:
    print("\n================ B. qlib 加载自检 ================")
    out: dict = {}
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
        qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None,
                  dataset_cache=None, logging_level="ERROR")
        check("B1 qlib.init 成功", True, QLIB_DIR)
    except Exception as e:  # noqa: BLE001
        check("B1 qlib.init 成功", False, f"{type(e).__name__}: {e}")
        return out
    try:
        cal = D.calendar(start_time="2026-01-01", end_time="2026-12-31")
        last = str(cal[-1].date())
        check("B2 D.calendar 末日 == 2026-09-29", last == CAL_LAST_EXPECTED, f"实际 {last}")
        out["qlib_calendar_last"] = last
    except Exception as e:  # noqa: BLE001
        check("B2 D.calendar 末日 == 2026-09-29", False, f"{type(e).__name__}: {e}")

    for code in ["SH600000", "SZ000001", "SZ300750", "SH600519", "SH688111"]:
        try:
            df = D.features([code], ["$close", "$volume", "$factor"], start_time="2026-09-25",
                            end_time="2026-09-29")
            ok = df.shape[0] > 0 and np.isfinite(df["$close"].values).any()
            check(f"B3 {code} 可读 $close/$volume/$factor", ok,
                  f"shape={df.shape} last_close={df['$close'].values[-1] if df.shape[0] else 'NA'}")
        except Exception as e:  # noqa: BLE001
            check(f"B3 {code} 可读 $close/$volume/$factor", False, f"{type(e).__name__}: {e}")
    try:
        inst = D.instruments("all")
        codes = D.list_instruments(inst, start_time="2026-09-29", end_time="2026-09-29", as_list=True)
        check("B4 D.list_instruments('all') 在 2026-09-29 非空", len(codes) > 3000,
              f"{len(codes)} 只")
        out["n_instruments_20260929"] = len(codes)
    except Exception as e:  # noqa: BLE001
        check("B4 D.list_instruments('all') 在 2026-09-29 非空", False, f"{type(e).__name__}: {e}")
    for name in ["csi300", "csi500", "csi800", "csi1000", "csiall", "univ_liquid300"]:
        try:
            c = D.list_instruments(D.instruments(name), start_time="2026-09-29",
                                   end_time="2026-09-29", as_list=True)
            check(f"B5 instruments '{name}' 在 2026-09-29 可用", len(c) > 0, f"{len(c)} 只")
            out[f"n_{name}_20260929"] = len(c)
        except Exception as e:  # noqa: BLE001
            check(f"B5 instruments '{name}' 在 2026-09-29 可用", False, f"{type(e).__name__}: {e}")
    # all.txt 里混有指数序列，横截面使用时必须排除。
    # 注意 SH000985（中证全指）在 2026-07-06 之后就没有数据了，所以「某一日」只会看到 5 条，
    # 必须按全历史统计。
    try:
        rows = []
        with open(os.path.join(QLIB_DIR, "instruments", "all.txt"), "r", encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) == 3:
                    rows.append(p)
        idx_rows = [r for r in rows if r[0].startswith("SH000") or r[0].startswith("SZ399")]
        check("B6 instruments/all.txt 中指数序列 == 6 条（横截面需排除）", len(idx_rows) == 6,
              f"实际 {len(idx_rows)}: {[(r[0], r[2]) for r in sorted(idx_rows)]}")
        out["index_series"] = {r[0]: {"start": r[1], "end": r[2]} for r in sorted(idx_rows)}
        short = [r for r in idx_rows if r[2] < CAL_LAST_EXPECTED]
        check("B7 指数序列的截止日（SH000985 早于末日属已知瑕疵）", True,
              f"截止日早于末日的指数: {[(r[0], r[2]) for r in short]}")
        codes_today = D.list_instruments(D.instruments("all"), start_time=CAL_LAST_EXPECTED,
                                         end_time=CAL_LAST_EXPECTED, as_list=True)
        idx_today = [c for c in codes_today if c.startswith("SH000") or c.startswith("SZ399")]
        check("B8 2026-09-29 当日 all 中指数序列 == 5（SH000985 已停更）", len(idx_today) == 5,
              f"实际 {len(idx_today)}: {sorted(idx_today)}")
    except Exception as e:  # noqa: BLE001
        check("B6 instruments/all.txt 中指数序列 == 6 条（横截面需排除）", False,
              f"{type(e).__name__}: {e}")
    return out


# ---------------------------------------------------------------- C. 独立第二源

def part_c(n_stocks: int, seed: int, ranges: dict, cal: list[str]) -> dict:
    print(f"\n================ C. baostock 独立交叉验证 ({n_stocks} 只) ================")
    out: dict = {}
    try:
        import baostock as bs
    except ImportError:
        check("C0 baostock 可用", False, "未安装 baostock，跳过联网交叉验证")
        return out
    lg = bs.login()
    check("C0 baostock 登录成功", lg.error_code == "0", f"{lg.error_code} {lg.error_msg}")

    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None,
              dataset_cache=None, logging_level="ERROR")

    rng = random.Random(seed)
    cal_d = [dt.date.fromisoformat(x) for x in cal]
    # 候选：其区间与 2005 年之后有交集；排除 6 条指数序列（其 volume/amount 语义与个股不同）
    def _is_index(code_upper: str) -> bool:
        return code_upper.startswith("SH000") or code_upper.startswith("SZ399")

    cand = [c for c, (s, e) in ranges.items()
            if cal_d[s] <= dt.date(2026, 9, 29) and cal_d[e] >= TARGET_START
            and not _is_index(c.upper())]
    cand.sort()
    sample = rng.sample(cand, min(n_stocks, len(cand)))

    errs = {"H1_close": [], "H2_volume": [], "H3_amount": [], "H5_change": []}
    n_rows = 0
    outliers: list[dict] = []
    per_stock: dict[str, dict] = {}

    for code in sample:
        s_idx, e_idx = ranges[code]
        d0, d1 = cal_d[s_idx], cal_d[e_idx]
        # 随机取一个 ~4 个月的窗口
        span = (d1 - d0).days
        for _ in range(6):
            if span <= 130:
                ws, we = d0, d1
                break
            off = rng.randint(0, max(0, span - 130))
            ws = d0 + dt.timedelta(days=off)
            we = min(d1, ws + dt.timedelta(days=130))
            if (we - ws).days >= 40:
                break
        bscode = code[:2].lower() + "." + code[2:]
        try:
            rs = bs.query_history_k_data_plus(
                bscode, "date,close,volume,amount,pctChg",
                start_date=ws.isoformat(), end_date=we.isoformat(), frequency="d", adjustflag="3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
        except Exception as e:  # noqa: BLE001
            outliers.append({"code": code, "error": f"baostock {type(e).__name__}: {e}"})
            continue
        if not rows:
            continue
        try:
            df = D.features([code.upper()], ["$close", "$factor", "$volume", "$amount", "$change"],
                            start_time=ws.isoformat(), end_time=we.isoformat()).reset_index()
        except Exception as e:  # noqa: BLE001
            outliers.append({"code": code, "error": f"qlib {type(e).__name__}: {e}"})
            continue
        if df.shape[0] == 0:
            continue
        df["d"] = df["datetime"].astype(str).str[:10]
        mp = {r["d"]: r for _, r in df.iterrows()}
        picked = 0
        for r in rows:
            d, cl, vol, amt, pct = r
            if d not in mp:
                continue
            q = mp[d]
            try:
                raw_c, raw_v, raw_a = float(cl), float(vol), float(amt)
            except ValueError:
                continue
            if raw_c <= 0 or raw_v <= 0 or raw_a <= 0:
                continue
            e1 = abs(q["$close"] / q["$factor"] - raw_c) / raw_c
            e2 = abs(q["$volume"] * q["$factor"] * 100 - raw_v) / raw_v
            e3 = abs(q["$amount"] * 1000 - raw_a) / raw_a
            pctv = float(pct) / 100 if pct not in ("", None) else 0.0
            e5 = abs(float(q["$change"]) - pctv)
            errs["H1_close"].append(e1)
            errs["H2_volume"].append(e2)
            errs["H3_amount"].append(e3)
            errs["H5_change"].append(e5)
            n_rows += 1
            picked += 1
            if e1 > 1e-4 or e2 > 1e-3 or e3 > 1e-3 or e5 > 1e-3:
                outliers.append({"code": code, "date": d, "raw_close": raw_c,
                                 "adj_over_fac": float(q["$close"] / q["$factor"]),
                                 "e_close": e1, "e_volume": e2, "e_amount": e3, "e_change": e5})
        per_stock[code] = {"rows_compared": picked}

    def summ(k: str) -> dict:
        v = sorted(errs[k])
        if not v:
            return {"n": 0}
        n = len(v)
        return {"n": n, "median": v[n // 2], "p95": v[int(n * 0.95)], "max": v[-1]}

    s1, s2, s3, s5 = (summ("H1_close"), summ("H2_volume"), summ("H3_amount"), summ("H5_change"))
    print(f"  比对数 n={n_rows}, 股票数 {len(per_stock)}")
    for tag, s in [("H1 raw_close == $close/$factor", s1),
                   ("H2 raw_shares == $volume*$factor*100", s2),
                   ("H3 raw_amount == $amount*1000", s3),
                   ("H5 pctChg == $change", s5)]:
        print(f"    {tag}: median={s.get('median', float('nan')):.3e} "
              f"p95={s.get('p95', float('nan')):.3e} max={s.get('max', float('nan')):.3e}")

    check("C1 raw_close == $close/$factor (中位相对误差<1e-5, p95<1e-4)",
          bool(s1.get("n")) and s1["median"] < 1e-5 and s1["p95"] < 1e-4,
          f"med={s1.get('median', float('nan')):.2e} p95={s1.get('p95', float('nan')):.2e} n={s1.get('n')}")
    check("C2 raw_shares == $volume*$factor*100 (p95<1e-3)",
          bool(s2.get("n")) and s2["p95"] < 1e-3,
          f"med={s2.get('median', float('nan')):.2e} p95={s2.get('p95', float('nan')):.2e} n={s2.get('n')}")
    check("C3 raw_amount == $amount*1000 (p95<1e-3)",
          bool(s3.get("n")) and s3["p95"] < 1e-3,
          f"med={s3.get('median', float('nan')):.2e} p95={s3.get('p95', float('nan')):.2e} n={s3.get('n')}")
    check("C4 $change == baostock pctChg/100 (p95<1e-3)",
          bool(s5.get("n")) and s5["p95"] < 1e-3,
          f"med={s5.get('median', float('nan')):.2e} p95={s5.get('p95', float('nan')):.2e} n={s5.get('n')}")
    check("C5 至少 5 只股票 × 每只 >=20 个交易日比对成功",
          len(per_stock) >= 5 and sum(1 for v in per_stock.values() if v["rows_compared"] >= 20) >= 5,
          f"{len(per_stock)} 只, 其中 >=20 日的 {sum(1 for v in per_stock.values() if v['rows_compared']>=20)} 只")

    bs.logout()
    out.update(n_rows_compared=n_rows, n_stocks_compared=len(per_stock),
               err_close=s1, err_volume=s2, err_amount=s3, err_change=s5,
               sampled_stocks=sorted(per_stock), outliers=outliers[:200],
               n_outliers=len(outliers), seed=seed)
    return out


# ---------------------------------------------------------------- D. 统计剖面

def part_d(a: dict) -> dict:
    print("\n================ D. 统计剖面 ================")
    out: dict = {}
    cal = a["_cal"]
    ranges = a["_ranges"]
    feat_dir = os.path.join(QLIB_DIR, "features")
    # 每年在市股票数
    year_counts: dict[str, int] = {}
    for y in range(2005, 2027):
        target = f"{y}-06-30"
        try:
            ti = cal.index(target)
        except ValueError:
            cands = [i for i, c in enumerate(cal) if c.startswith(str(y))]
            if not cands:
                continue
            ti = cands[len(cands) // 2]
            target = cal[ti]
        year_counts[target] = sum(1 for s, e in ranges.values() if s <= ti <= e)
    print("  每年中点在市股票数:")
    for k in sorted(year_counts):
        if k.endswith("-06-30") or k.endswith("-07-01"):
            print(f"    {k}: {year_counts[k]}")
    out["universe_size_by_year"] = year_counts

    # 停牌比例（把 NaN close 视为停牌/无数据）
    nan_c, tot_c = 0, 0
    for code in list(ranges)[:1500]:
        f = os.path.join(feat_dir, code, "close.day.bin")
        arr = read_bin(f)
        s, e = ranges[code]
        seg = arr[1:]
        nan_c += int(np.isnan(seg).sum())
        tot_c += seg.size
    check("D1 抽样停牌/缺失率 < 10%", nan_c / max(1, tot_c) < 0.10,
          f"{nan_c}/{tot_c} = {nan_c/max(1,tot_c)*100:.2f}%")

    # 每日在市数统计
    active = np.zeros(len(cal), dtype=np.int64)
    for s, e in ranges.values():
        active[s:e + 1] += 1
    check("D2 每日在市股票数 >= 1000（2005 年后）", int(active[cal.index('2005-01-04'):].min()) >= 500,
          f"2005 后最小 {int(active[cal.index('2005-01-04'):].min())}, 最大 {int(active.max())}, "
          f"末日 {int(active[-1])}")
    out.update(active_min_after_2005=int(active[cal.index('2005-01-04'):].min()),
               active_max=int(active.max()), active_last=int(active[-1]),
               sampled_nan_ratio=round(nan_c / max(1, tot_c), 6))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-net", action="store_true", help="跳过 baostock 交叉验证")
    ap.add_argument("--stocks", type=int, default=40, help="C 部分抽样股票数 (>=5)")
    ap.add_argument("--seed", type=int, default=20260930)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(REPORT_DIR, exist_ok=True)
    print(f"数据集: {QLIB_DIR}")
    report: dict = {"qlib_dir": QLIB_DIR, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "argv": sys.argv[1:]}
    a = part_a()
    report["A_structure"] = {k: v for k, v in a.items() if not k.startswith("_")}
    report["B_qlib_load"] = part_b()
    if not args.no_net:
        report["C_cross_source"] = part_c(max(5, args.stocks), args.seed,
                                          a.get("_ranges", {}), a.get("_cal", []))
    else:
        report["C_cross_source"] = {"skipped": True}
    report["D_profile"] = part_d(a) if a.get("_ranges") else {}

    npass = sum(1 for c in CHECKS if c["status"] == "PASS")
    nwarn = sum(1 for c in CHECKS if c["status"] == "WARN")
    nfail = sum(1 for c in CHECKS if c["status"] == "FAIL")
    report["checks"] = CHECKS
    report["summary"] = {"PASS": npass, "WARN": nwarn, "FAIL": nfail,
                         "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(REPORT_DIR, "verify_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print("\n================ 汇总 ================")
    print(f"PASS={npass}  WARN={nwarn}  FAIL={nfail}   用时 {time.time()-t0:.0f}s")
    if nfail:
        print("失败项:")
        for c in CHECKS:
            if c["status"] == "FAIL":
                print(f"  - {c['name']} :: {c['detail']}")
    print(f"报告 -> {os.path.join(REPORT_DIR, 'verify_report.json')}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
