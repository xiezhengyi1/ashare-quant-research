"""Save first-fold official earnings documents before any direction is scored."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd

from .pm_collect_earliest_official_v38 import OUT as CATALOGUE
from .pm_earnings_panel_readiness_v38 import OUT as PANEL
from .stability import digest


OUT = CATALOGUE/"official_documents"


def archive(row):
    result = dict(code=row.code, publication_date=row.publication_date, signal_date=row.signal_date,
                  announcement_id=row.announcement_id, source_url=row.source_url)
    host = urlparse(row.source_url)
    assert host.scheme == "https" and host.hostname == "static.cninfo.com.cn"
    assert host.path.startswith(f"/finalpage/{row.publication_date}/")
    pdf = OUT/f"{row.announcement_id}.pdf"
    body = OUT/f"{row.announcement_id}.txt"
    if not pdf.exists():
        try:
            with urlopen(Request(row.source_url,headers={"User-Agent":"Mozilla/5.0"}),timeout=18) as response:
                data = response.read()
        except (URLError, TimeoutError) as error:
            return dict(**result, state="download_missing", detail=str(error))
        if not data.startswith(b"%PDF-"):
            return dict(**result,state="not_pdf")
        temp = pdf.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(pdf)
    if not body.exists():
        try:
            data = subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",str(pdf),"-"],timeout=20)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            return dict(**result,state="text_missing",pdf_sha256=digest(pdf),detail=str(error))
        text = data.decode("utf-8")
        if not text.strip():
            return dict(**result,state="no_embedded_text",pdf_sha256=digest(pdf))
        body.write_text(text,encoding="utf-8")
    return dict(**result,state="text_saved",pdf_sha256=digest(pdf),text_sha256=digest(body))


def main():
    candidates = PANEL/"earliest_fold_official_documents.csv"
    df = pd.read_csv(candidates,dtype={"code":str,"announcement_id":str})
    assert df.announcement_id.is_unique and df.publication_date.between("2024-07-12","2024-12-31").all()
    assert df.signal_date.between("2024-07-15","2024-12-31").all()
    OUT.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs = [workers.submit(archive,row) for row in df.itertuples(index=False)]
        for i, item in enumerate(as_completed(jobs),1):
            results.append(item.result())
            if i%25 == 0 or i == len(df):
                print(f"official document attempts: {i}/{len(df)}",flush=True)
    status = OUT/"archive_results.csv"
    result = pd.DataFrame(results)
    result.sort_values(["publication_date","announcement_id"]).to_csv(status,index=False)
    stats = {name:int(count) for name,count in result.state.value_counts().items()}
    proof = dict(candidates=len(df), states=stats, candidate_list_sha256=digest(candidates),
                 results_sha256=digest(status), code_sha256=digest(Path(__file__)),
                 scope="Original PDFs and embedded text; no extraction of event direction or return labels.")
    (OUT/"archive_manifest.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(stats,flush=True)


if __name__ == "__main__":
    main()
