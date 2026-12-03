# -*- coding: utf-8 -*-
"""汇总 verify_report.json / index_pit_validation.json / univ_liquid300_stats.json 的关键数字。"""
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
vr = json.load(open(os.path.join(R, "verify_report.json"), encoding="utf-8"))
c = vr["C_cross_source"]
print("=== C 交叉验证 ===")
print("  比对行数", c["n_rows_compared"], " 股票数", c["n_stocks_compared"], " 异常数", c["n_outliers"])
for k in ["err_close", "err_volume", "err_amount", "err_change"]:
    s = c[k]
    print(f"  {k}: n={s.get('n')} med={s.get('median'):.3e} p95={s.get('p95'):.3e} max={s.get('max'):.3e}")

outs = [o for o in c["outliers"] if "e_change" in o]
print("\n-- e_change 最大的 10 条 --")
for o in sorted(outs, key=lambda x: -x["e_change"])[:10]:
    print(f"  {o['code']} {o['date']} e_chg={o['e_change']:.4f} e_close={o['e_close']:.2e} raw_close={o['raw_close']}")
print("\n-- e_volume 最大的 5 条 --")
for o in sorted(outs, key=lambda x: -x["e_volume"])[:5]:
    print(f"  {o['code']} {o['date']} e_vol={o['e_volume']:.3e} e_close={o['e_close']:.2e}")
print("\n-- e_amount 最大的 5 条 --")
for o in sorted(outs, key=lambda x: -x["e_amount"])[:5]:
    print(f"  {o['code']} {o['date']} e_amt={o['e_amount']:.3e} e_close={o['e_close']:.2e}")
print("\n-- 错误条目 --")
for o in c["outliers"]:
    if "error" in o:
        print("  ", o)

a = vr["A_structure"]
print("\n=== A 结构 ===")
for k in ["calendar_len", "calendar_first", "calendar_last", "trade_days_since_2005",
          "n_features_dirs", "n_all_instruments", "n_delisted_or_stale", "missing_rate",
          "limit_up_days", "limit_down_days", "limit_20pct_days"]:
    print(f"  {k} = {a.get(k)}")

b = vr["B_qlib_load"]
print("\n=== B qlib ===")
for k, v in b.items():
    print(f"  {k} = {v}")

d = vr["D_profile"]
print("\n=== D 剖面 ===")
print("  active_min_after_2005", d.get("active_min_after_2005"), " max", d.get("active_max"),
      " last", d.get("active_last"), " nan_ratio", d.get("sampled_nan_ratio"))
print("\n=== 每年中点在市股票数 ===")
for k in sorted(d.get("universe_size_by_year", {})):
    print(f"  {k}: {d['universe_size_by_year'][k]}")

print("\n=== 校验项汇总 ===")
print(" ", vr["summary"])
for ch in vr["checks"]:
    if ch["status"] != "PASS":
        print("  非PASS:", ch)

# index pit
pv = json.load(open(os.path.join(R, "index_pit_validation.json"), encoding="utf-8"))
print("\n=== 指数成分 PIT 验证 ===")
print("  baostock relogins:", pv.get("baostock_relogins"), " name_map:", pv.get("name_map_size"))
for name, x in pv["indexes"].items():
    off, on = x["offline"], x["online"]
    print(f"\n  [{name}] 离线: symbols={off['n_symbols']} intervals={off['n_intervals']} "
          f"first={off['first']} last={off['last']}")
    print(f"          交易日 {off['days_with_members']}, 恰好N只 {off['days_exact_n']}, "
          f"非N只 {off['days_off_n']} {off['off_n_size_hist']}")
    print(f"          端点非交易日 {off['endpoints_not_trading_day']}, 倒序 {off['reversed_intervals']}")
    print(f"          联网: vs baostock 比对 {on['compared_dates']} 日, 完全一致 {on['exact_match_dates']}, "
          f"Jaccard={on['mean_jaccard_vs_baostock']}, 不一致 {on['mismatch_dates_vs_baostock']}")
    print(f"                vs unliftedq 比对 {on['compared_dates_vs_unliftedq']} 日, "
          f"Jaccard={on['mean_jaccard_vs_unliftedq']}, 不一致 {on['mismatch_dates_vs_unliftedq']}")

u = json.load(open(os.path.join(R, "univ_liquid300_stats.json"), encoding="utf-8"))
print("\n=== univ_liquid300 ===")
for k in ["n_stocks_total", "n_stocks_ever_selected", "n_interval_lines", "daily_size",
          "candidates_per_day", "board_distribution_of_selected", "period"]:
    print(f"  {k} = {u[k]}")
