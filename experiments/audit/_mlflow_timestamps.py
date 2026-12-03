import sqlite3, sys, datetime
sys.stdout.reconfigure(encoding="utf-8")
db = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\csi300_alpha158_lightgbm\mlflow.db"
c = sqlite3.connect(db)


def ts(ms):
    if ms is None:
        return "None"
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


print("cols(metrics):", [r[1] for r in c.execute("PRAGMA table_info(metrics)")])
print("cols(runs):", [r[1] for r in c.execute("PRAGMA table_info(runs)")])
print()
print("=== selected metric rows (with timestamps) ===")
q = ("select run_uuid,key,value,timestamp,step,is_nan from metrics "
     "where key in ('IC','ICIR','Rank IC','Rank ICIR',"
     "'1day.excess_return_with_cost.annualized_return','1day.excess_return_with_cost.information_ratio') "
     "order by timestamp")
for r in c.execute(q):
    print(f"  {ts(r[3])}  step={r[4]}  {r[1]:55s} {r[2]}")
print()
print("=== first/last metric timestamps per run ===")
for ru, in c.execute("select distinct run_uuid from metrics"):
    a, b, n = c.execute("select min(timestamp),max(timestamp),count(*) from metrics where run_uuid=?", (ru,)).fetchone()
    print(f"  {ru}  first={ts(a)}  last={ts(b)}  n={n}")
print()
print("=== l2.train / l2.valid timestamps (first 3, last 3) ===")
for key in ("l2.train", "l2.valid"):
    rows = list(c.execute("select value,timestamp from metrics where key=? order by timestamp", (key,)))
    print(f"  {key}: n={len(rows)}")
    if rows:
        print("    first:", ts(rows[0][1]), rows[0][0])
        print("    last :", ts(rows[-1][1]), rows[-1][0])
print()
print("=== runs row detail ===")
cols = [r[1] for r in c.execute("PRAGMA table_info(runs)")]
for r in c.execute("select * from runs"):
    d = dict(zip(cols, r))
    for k in ("run_uuid", "name", "status", "start_time", "end_time", "artifact_uri", "experiment_id", "lifecycle_stage"):
        print(f"   {k:16s} = {d.get(k)}")
    print()
print("=== latest_metrics IC ===")
for r in c.execute("select run_uuid,key,value,timestamp,step from latest_metrics where key in ('IC','ICIR','Rank IC','Rank ICIR')"):
    print("  ", r[0][:8], r[1], r[2], ts(r[3]), r[4])
