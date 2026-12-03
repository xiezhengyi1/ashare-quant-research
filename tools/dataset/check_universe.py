# -*- coding: utf-8 -*-
"""验收 univ_liquid300.txt：qlib 可加载 + 每个「交易日」恰好 300 只 + 指数序列已排除。

注意 qlib 的 list_instruments 语义：区间 [s,e] 与 [t,t] 相交即算在场，
因此非交易日（周末/长假）也会返回「跨过该日」的区间，结果在 300 附近波动，
这是 qlib 的正常行为，不是数据错误。真实约束是「每个交易日恰好 300 只」。
"""
from __future__ import annotations


def main() -> int:
    import datetime as dt
    import os
    import random

    HERE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.dirname(os.path.dirname(HERE))
    QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")

    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None,
              dataset_cache=None, logging_level="ERROR")

    print("=== 1. 各 instruments 在 2026-09-29 的可用性 ===")
    # 注：不生成 csi300_pit / csi500_pit —— 自带的 csi300.txt / csi500.txt 本身就是分段式 PIT，
    # 直接以它们为准，避免产生两个近似副本造成歧义。
    for name in ["all", "csi300", "csi500", "csi800", "csi1000", "csiall", "univ_liquid300"]:
        try:
            c = D.list_instruments(D.instruments(name), start_time="2026-09-29",
                                   end_time="2026-09-29", as_list=True)
            print(f"  {name:16s} -> {len(c):5d} 只  e.g. {c[:3]}")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:16s} -> FAIL {type(e).__name__}: {e}")

    print("\n=== 2. 交易日历 ===")
    cal = [str(x.date()) for x in D.calendar(start_time="2000-01-01", end_time="2026-12-31")]
    print(f"  日历 {len(cal)} 天: {cal[0]} .. {cal[-1]}")
    cal_d = [dt.date.fromisoformat(x) for x in cal]
    pool = [x for x in cal_d if dt.date(2005, 1, 4) <= x <= dt.date(2026, 9, 29)]
    print(f"  股票池区间内交易日: {len(pool)} 天")

    print("\n=== 3. 逐交易日抽查（只取交易日）===")
    rng = random.Random(7)
    sample = sorted(set(rng.sample(pool, 60)) | {dt.date(2005, 1, 4), dt.date(2026, 9, 29)})
    bad = []
    for d in sample:
        c = D.list_instruments(D.instruments("univ_liquid300"), start_time=d.isoformat(),
                               end_time=d.isoformat(), as_list=True)
        if len(c) != 300:
            bad.append((d.isoformat(), len(c)))
    print(f"  抽查 {len(sample)} 个交易日, 非 300 只的 {len(bad)} 天 {bad[:5]}")

    print("\n=== 4. 全区间逐交易日精确校验（直接解析文件，不依赖 qlib 区间语义）===")
    path = os.path.join(QLIB_DIR, "instruments", "univ_liquid300.txt")
    per_day: dict[str, int] = {}
    codes_all = set()
    lines = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3:
                continue
            lines += 1
            codes_all.add(p[0])
            s, e = dt.date.fromisoformat(p[1]), dt.date.fromisoformat(p[2])
            for x in cal_d:
                if s <= x <= e:
                    per_day[x.isoformat()] = per_day.get(x.isoformat(), 0) + 1
    print(f"  文件: {lines} 行, {len(codes_all)} 只不同股票")
    missing = [x for x in pool if x.isoformat() not in per_day]
    wrong = {k: v for k, v in per_day.items() if v != 300}
    print(f"  区间内 {len(pool)} 个交易日: 无成分的 {len(missing)} 天, 成分数 != 300 的 {len(wrong)} 天")
    if wrong:
        print(f"    例: {list(wrong.items())[:5]}")
    idx_in_univ = sorted(c for c in codes_all if c.startswith("SH000") or c.startswith("SZ399"))
    print(f"  含指数序列 {len(idx_in_univ)} 只: {idx_in_univ}")

    print("\n=== 5. 样本日完整读取价格/流动性字段 ===")
    d = "2026-09-29"
    codes = D.list_instruments(D.instruments("univ_liquid300"), start_time=d, end_time=d, as_list=True)
    df = D.features(codes[:8], ["$close", "$factor", "$volume", "$amount", "$vwap"],
                    start_time=d, end_time=d).reset_index()
    df["raw_close"] = df["$close"] / df["$factor"]
    df["raw_amount_wan"] = df["$amount"] * 1000 / 1e4     # 千元 -> 万元
    df["raw_lots"] = df["$volume"] * df["$factor"]        # 复权手 -> 原始手
    print(df[["instrument", "$close", "$factor", "raw_close", "$volume", "raw_lots",
              "raw_amount_wan"]].to_string(index=False))

    ok = (not missing) and (not wrong) and (not bad) and (not idx_in_univ)
    print(f"\n结论: {'PASS' if ok else 'FAIL'} "
          f"(交易日缺成分={len(missing)}, 非300的天数={len(wrong)}, 抽查异常={len(bad)}, 指数序列={len(idx_in_univ)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
