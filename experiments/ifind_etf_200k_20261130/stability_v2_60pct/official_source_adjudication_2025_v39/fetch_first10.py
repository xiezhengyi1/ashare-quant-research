"""Preserve selected official PDFs for the first ten fixed company-days."""

import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


OUT = Path(__file__).resolve().parent
CATALOGUE = OUT.parent/"official_catalogue_2025_v39/official_documents"
IDS = ("1222206660", "1222332971", "1222363254", "1222387748", "1222962729",
       "1222970619", "1223023089", "1223027473", "1223027472", "1223027176", "1223032569")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(item):
    ident, row = item
    pdf = OUT/"official_documents"/f"{ident}.pdf"
    cached = CATALOGUE/f"{ident}.pdf"
    if cached.exists():
        shutil.copyfile(cached, pdf)
    else:
        subprocess.run(["curl.exe", "-fsSL", "--max-time", "60", "-A", "Mozilla/5.0", "-e",
                        "https://www.cninfo.com.cn/", row["url"], "-o", str(pdf)], check=True)
    with pdf.open("rb") as handle:
        assert handle.read(5) == b"%PDF-"
    text = pdf.with_suffix(".txt")
    subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), str(text)], check=True)
    return dict(**row, announcement_id=ident, pdf_sha256=sha(pdf), text_sha256=sha(text), bytes=pdf.stat().st_size)


def main():
    selected = {}
    for path in (OUT/"query_pages").glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))["response"]
        for notice in payload["announcements"] or []:
            ident = notice["announcementId"]
            if ident in IDS:
                selected[ident] = dict(code=notice["secCode"], title=notice["announcementTitle"],
                                       url="https://static.cninfo.com.cn/"+notice["adjunctUrl"], query_page=path.name)
    assert set(selected) == set(IDS)
    (OUT/"official_documents").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(fetch, selected.items()))
    (OUT/"first10_pdf_sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in result:
        print(row["code"], row["announcement_id"], row["bytes"], row["pdf_sha256"], flush=True)


if __name__ == "__main__":
    main()
