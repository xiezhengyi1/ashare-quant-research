"""Extract only frozen-sample official PDFs and hash their source texts."""

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent/"earliest_official_v38/official_documents"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sample = pd.read_csv(OUT/"blind_sample.csv", dtype=str)
    folder = OUT/"source_text"
    folder.mkdir(exist_ok=True)
    records = []
    for row in sample.itertuples():
        pdf = SOURCE/f"{row.announcement_id}.pdf"
        target = folder/f"{row.announcement_id}.txt"
        with pdf.open("rb") as handle:
            assert handle.read(5) == b"%PDF-"
        subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), str(target)], check=True)
        lines = target.read_text(encoding="utf-8").splitlines()
        records.append(dict(announcement_id=row.announcement_id, code=row.code, pdf_sha256=sha(pdf),
                            text_sha256=sha(target), lines=len(lines), characters=sum(map(len, lines))))
    assert len(records) == len(sample) == 23
    (OUT/"source_hashes.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2), flush=True)


if __name__ == "__main__":
    main()
