import os, sys, time, datetime, hashlib
sys.stdout.reconfigure(encoding="utf-8")

WS = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化"
RUN = os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8")


def ts(ms):
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


print("RUN WINDOW: %s  ->  %s   (dur %.1fs)" % (ts(1788536968552), ts(1788537107303), (1788537107303 - 1788536968552) / 1000))
print("FAILED RUN: %s  ->  %s" % (ts(1788536768989), ts(1788536773770)))
print()

targets = [
    os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\mlflow.db"),
    os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\RESULTS.md"),
    os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\workflow.yaml"),
]
for root, dirs, files in os.walk(RUN):
    for fn in files:
        targets.append(os.path.join(root, fn))

rows = []
for p in targets:
    st = os.stat(p)
    rows.append((st.st_mtime, p, st.st_size))
rows.sort()
for m, p, s in rows:
    rel = p.replace(WS + "\\", "")
    md5 = hashlib.md5(open(p, "rb").read()).hexdigest()[:12] if s < 20_000_000 else "skip"
    print(f"{datetime.datetime.fromtimestamp(m):%Y-%m-%d %H:%M:%S}  {s:>10d}  {md5}  {rel}")

print()
print("=== any other candidate artifact copies in workspace? ===")
hits = []
for root, dirs, files in os.walk(WS):
    dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "__pycache__", ".venv")]
    for fn in files:
        if fn in ("pred.pkl", "label.pkl", "ic.pkl", "ric.pkl", "report_normal_1day.pkl", "params.pkl"):
            hits.append(os.path.join(root, fn))
for h in hits:
    print("  ", h.replace(WS + "\\", ""), os.path.getsize(h))
