"""Archive original 2025 catalogue candidates without scoring or loading returns."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd

from .pm_collect_2025_official_v39 import OUT as CATALOGUE
from .stability import digest


OUT = CATALOGUE / "official_documents"


def archive(row):
    source = urlparse(row.source_url)
    assert source.scheme == "https" and source.hostname == "static.cninfo.com.cn"
    assert source.path.startswith(f"/finalpage/{row.publication_date}/")
    result = dict(announcement_id=row.announcement_id, code=row.code, publication_date=row.publication_date,
                  source_url=row.source_url)
    pdf = OUT / f"{row.announcement_id}.pdf"
    if not pdf.exists():
        try:
            with urlopen(Request(row.source_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as response:
                body = response.read()
        except (URLError, TimeoutError) as error:
            return dict(**result, state="download_missing", detail=str(error))
        if not body.startswith(b"%PDF-"):
            return dict(**result, state="not_pdf")
        partial = pdf.with_suffix(".tmp")
        partial.write_bytes(body)
        partial.replace(pdf)
    result["pdf_sha256"] = digest(pdf)
    text = pdf.with_suffix(".txt")
    if not text.exists():
        converted = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"], capture_output=True)
        if converted.returncode:
            return dict(**result, state="text_missing", detail=converted.stderr.decode("utf-8", errors="replace"))
        if not converted.stdout.strip():
            return dict(**result, state="no_embedded_text")
        partial = text.with_suffix(".txt.tmp")
        partial.write_bytes(converted.stdout)
        partial.replace(text)
    return dict(**result, state="text_saved", text_sha256=digest(text))


def main():
    candidates = CATALOGUE / "held_candidate_documents.csv"
    proof = json.loads((CATALOGUE / "manifest.json").read_text(encoding="utf-8"))
    assert digest(candidates) == proof["outputs"][candidates.name]
    rows = pd.read_csv(candidates, dtype={"announcement_id": str, "code": str})
    assert rows.announcement_id.is_unique and rows.publication_date.between("2025-01-01", "2025-12-31").all()
    OUT.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=6) as workers:
        jobs = [workers.submit(archive, row) for row in rows.itertuples(index=False)]
        for number, job in enumerate(as_completed(jobs), 1):
            results.append(job.result())
            if number % 100 == 0 or number == len(rows):
                print(f"{number}/{len(rows)}", flush=True)
    index = OUT / "archive_results.csv"
    table = pd.DataFrame(results).sort_values(["publication_date", "announcement_id"])
    table.to_csv(index, index=False)
    states = {key: int(value) for key, value in table.state.value_counts().items()}
    manifest = dict(candidates=len(rows), states=states, catalogue_sha256=digest(candidates),
                    archive_results_sha256=digest(index), script_sha256=digest(Path(__file__)))
    (OUT / "archive_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(states, flush=True)


if __name__ == "__main__":
    main()
