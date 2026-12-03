import sqlite3, sys
sys.stdout.reconfigure(encoding="utf-8")
db = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\csi300_alpha158_lightgbm\mlflow.db"
c = sqlite3.connect(db)
tables = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
print("TABLES", tables)
print()
print("=== EXPERIMENTS ===")
for r in c.execute("select experiment_id, name, lifecycle_stage from experiments"):
    print(" ", r)
print()
print("=== RUNS ===")
for r in c.execute("select run_uuid, experiment_id, name, status, start_time, end_time, lifecycle_stage from runs"):
    print(" ", r)
print()
rows = list(c.execute("select run_uuid,key,value from metrics order by run_uuid,key"))
print("N metrics", len(rows))
cur = None
for ru, k, v in rows:
    if ru != cur:
        cur = ru
        print("\n--- run", ru, "---")
    print(f"  {k:55s} {v}")
print()
print("=== PARAMS (final run) ===")
for r in c.execute("select key,value from params where run_uuid='37e3f6fe7cf24ba0b9de813b0b4727d8' order by key"):
    print("  ", r[0], "=", r[1])
print()
print("=== TAGS ===")
for r in c.execute("select run_uuid,key,value from tags order by run_uuid"):
    print("  ", r)
