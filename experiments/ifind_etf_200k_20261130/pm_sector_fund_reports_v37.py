"""Archive distinct-sector ETF reports disclosed within the training window."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .stability import digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs
from .stability_notice_train import dated_notices


OUT = ARCHIVE.parent / "sector_holdings_v37"
FUNDS = ("588000.SH", "512480.SH", "515070.SH", "512800.SH", "516820.SH",
         "515790.SH", "512660.SH", "512400.SH")
VINTAGES = (
    ("2023A", "2023-12-31", "2024-03-01", "2024-04-05", "2023年年度报告"),
    ("2024H1", "2024-06-30", "2024-08-01", "2024-09-05", "2024年中期报告"),
    ("2024A", "2024-12-31", "2025-03-01", "2025-04-05", "2024年年度报告"),
    ("2025H1", "2025-06-30", "2025-08-01", "2025-09-05", "2025年中期报告"),
)


def collect(job):
    fund, (vintage, as_of, left, right, title) = job
    archive = OUT/"official_notices"/vintage
    matches = dated_notices(fund, left, right, archive=archive, title=title, size=30)
    entries = [e for e in matches if "".join(e["TITLE"].split()).endswith(title)]
    assert len(entries) <= 1, (fund, vintage, entries)
    if not entries:
        return dict(fund=fund, vintage=vintage, holdings_as_of=as_of, status="no_exact_report")
    event = entries[0]
    assert event["SECURITY_CODE"] == fund.split(".")[0]
    source = "https://www.sse.com.cn" + event["URL"]
    file = OUT/"official_pdfs"/f"{fund}_{vintage}.pdf"
    if not file.exists():
        data = subprocess.check_output(["curl.exe", "-fsSL", "--max-time", "25", source])
        assert data.startswith(b"%PDF-")
        file.write_bytes(data)
    return dict(fund=fund, vintage=vintage, holdings_as_of=as_of, status="archived", title=event["TITLE"],
                disclosed_on=event["SSEDATE"], source=source, file=file.relative_to(OUT).as_posix(), sha256=digest(file))


def main():
    bars, _, _ = inputs("train")
    assert set(FUNDS).issubset(bars["close"].columns)
    for vintage, *_ in VINTAGES:
        (OUT/"official_notices"/vintage).mkdir(parents=True, exist_ok=True)
    (OUT/"official_pdfs").mkdir(exist_ok=True)
    jobs = [(fund, vintage) for vintage in reversed(VINTAGES) for fund in FUNDS]
    rows = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for row in workers.map(collect, jobs):
            if row["status"] == "archived":
                start = bars.index.searchsorted(row["disclosed_on"], side="right")
                row["first_signal"], row["first_possible_open"] = bars.index[start:start+2].strftime("%Y-%m-%d")
            rows.append(row)
            print(row["fund"], row["vintage"], row["status"], row.get("disclosed_on", ""), flush=True)
    fields = ("fund", "vintage", "holdings_as_of", "status", "title", "disclosed_on", "first_signal",
              "first_possible_open", "source", "file", "sha256")
    with (OUT/"reports.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
