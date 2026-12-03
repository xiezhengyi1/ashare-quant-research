"""Archive a fixed nine-document sample from the collected metadata."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from pypdf import PdfReader


HERE = Path(__file__).resolve().parent
CHOSEN = (
    ("SH600022", "2024-07-12"), ("SH600392", "2024-07-12"), ("SZ000423", "2024-07-12"),
    ("SH600129", "2025-01-24"), ("SH600129", "2025-03-27"), ("SZ000728", "2025-01-11"),
    ("SZ000729", "2025-07-08"), ("SH600022", "2025-07-09"), ("SH600378", "2025-07-09"),
)


def save(item):
    url = item["source_url"]
    assert f"/finalpage/{item['disclosure_date']}/" in url
    request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"})
    with urlopen(request, timeout=30) as response:
        content = response.read()
    assert content.startswith(b"%PDF-")
    stem = item["code"] + "_" + item["disclosure_date"].replace("-", "") + "_" + item["announcement_id"]
    pdf = HERE / "pdf_samples" / f"{stem}.pdf"
    pdf.write_bytes(content)
    reader = PdfReader(pdf)
    text = "\n\n".join(page.extract_text(extraction_mode="layout") for page in reader.pages)
    txt = pdf.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    return dict(**item, pdf=pdf.name, pages=len(reader.pages), text_characters=len(text),
                pdf_sha256=hashlib.sha256(content).hexdigest(),
                text_sha256=hashlib.sha256(txt.read_bytes()).hexdigest())


def main():
    (HERE / "pdf_samples").mkdir(exist_ok=True)
    with (HERE / "announcement_metadata.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    items = []
    for code, day in CHOSEN:
        matches = [row for row in rows if row["code"] == code and row["disclosure_date"] == day]
        assert len(matches) == 1
        items.append(matches[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(save, items))
    (HERE / "pdf_sample_sources.json").write_text(json.dumps(found, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in found:
        print(row["signal_fold"], row["code"], row["disclosure_date"], row["version"],
              "pages", row["pages"], "characters", row["text_characters"], flush=True)


if __name__ == "__main__":
    main()
