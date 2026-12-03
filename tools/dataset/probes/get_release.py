# -*- coding: utf-8 -*-
"""获取 chenditc/investment_data 的 release 信息（GitHub API）。"""
import json
import requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
     "Accept": "application/vnd.github+json"}

for tag in ["2026-09-29"]:
    url = f"https://api.github.com/repos/chenditc/investment_data/releases/tags/{tag}"
    try:
        r = requests.get(url, headers=H, timeout=30)
        print(f"GET {url}\n  status={r.status_code}")
        if r.status_code == 200:
            j = r.json()
            print("  tag_name:", j.get("tag_name"))
            print("  published:", j.get("published_at"))
            print("  name:", j.get("name"))
            for a in j.get("assets", []):
                print(f"    asset: {a['name']:28s} size={a['size']:>12,} bytes  dl={a['browser_download_url']}")
        else:
            print("  body:", r.text[:500])
    except Exception as e:
        print("  EXC", type(e).__name__, e)

print("\n=== latest releases ===")
try:
    r = requests.get("https://api.github.com/repos/chenditc/investment_data/releases?per_page=5", headers=H, timeout=30)
    print("status", r.status_code)
    if r.status_code == 200:
        for rel in r.json():
            print(f"  {rel.get('tag_name'):14s} published={rel.get('published_at')} assets={[a['name'] for a in rel.get('assets',[])]}")
    else:
        print(r.text[:500])
except Exception as e:
    print("EXC", type(e).__name__, e)
