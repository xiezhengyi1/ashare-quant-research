"""Extract three documented examples; this is not a general announcement parser."""

import csv
import hashlib
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
FILES = (
    ("603398_20250124_initial", "603398", "2025-01-24", "2024-01-01", "2024-12-31", "initial", "2025-005"),
    ("603398_20250430_correction", "603398", "2025-04-30", "2024-01-01", "2024-12-31", "correction", "2025-044"),
    ("600983_20250705_initial", "600983", "2025-07-05", "2025-01-01", "2025-06-30", "initial", "2025-023"),
)


def number(value):
    return float(value.replace(",", ""))


def main():
    metadata = json.loads((HERE / "cninfo_metadata.json").read_text(encoding="utf-8"))
    records = {x["secCode"] + x["adjunctUrl"].split("/")[1].replace("-", ""): x
               for x in metadata["records"]}
    bars = HERE.parent / "listed_2024_2025_v12" / "train_bars.csv"
    with bars.open(encoding="utf-8", newline="") as file:
        calendar = [row[0] for row in csv.reader(file) if row and row[0].startswith(("2024-", "2025-"))]
    samples = []
    for stem, code, publish, start, end, version, announcement_no in FILES:
        record = records[code + publish.replace("-", "")]
        assert record["secCode"] == code and publish in record["adjunctUrl"]
        text = re.sub(r"\s+", "", (HERE / f"{stem}.txt").read_text(encoding="utf-8"))
        signal_date = next(day for day in calendar if day > publish)
        execution_date = next(day for day in calendar if day > signal_date)
        sample = dict(code=code, period_start=start, period_end=end, version=version,
                      original_first_seen_date="2025-01-24" if code == "603398" else "2025-07-05",
                      disclosure_date=publish, disclosure_time=None,
                      first_allowed_close_signal=signal_date, earliest_simulated_open=execution_date,
                      announcement_number=announcement_no, announcement_id=record["announcementId"],
                      source_url="https://static.cninfo.com.cn/" + record["adjunctUrl"],
                      pdf_sha256=hashlib.sha256((HERE / f"{stem}.pdf").read_bytes()).hexdigest())
        if code == "603398":
            pairs = re.findall(r"归属于母公司所有者的净利润(-?[\d,]+(?:\.\d+)?)万元到(-?[\d,]+(?:\.\d+)?)万元", text)
            prior_text = text.split("上年同期业绩情况")[1]
            prior = number(re.search(r"归属于母公司所有者的净利润[:：]([\d,]+(?:\.\d+)?)万元", prior_text).group(1))
            lo, hi = map(number, pairs[0])
            assert prior == 2828.83 and ((lo, hi) == (-52000., -42000.) if version == "initial"
                                          else (lo, hi) == (-120000., -110000.))
            sample.update(profit_unit="万元", parent_profit_range=[lo, hi], parent_profit_prior=prior,
                          reported_yoy_type="not_disclosed", reported_yoy_percent=None,
                          derived_yoy_percent_range=[(lo/prior-1)*100, (hi/prior-1)*100],
                          derived_yoy_formula="100 * (forecast / positive prior-period parent profit - 1)",
                          amount_range_occurrences=[list(map(number, pair)) for pair in pairs])
        else:
            match = re.search(r"归属于母公司所有者的净利润([\d,]+)万元左右.*?同比增加([\d.]+)%左右", text)
            assert match and match.groups() == ("20,500", "559")
            sample.update(profit_unit="万元", parent_profit_approx=number(match.group(1)),
                          parent_profit_range=None, reported_yoy_type="approx_point",
                          reported_yoy_percent=number(match.group(2)), derived_yoy_percent_range=None)
        samples.append(sample)
    result = dict(samples=samples,
                  scope="Three manually selected official documents. Only initial/correction linkage within this probe is established.",
                  point_in_time="With no reliable intraday time, first allow a close signal on the next market day and execute at the following market open.",
                  limitations=["The earlier version must remain available between initial and correction disclosure dates.",
                               "A correction repeats previous and new amounts; occurrence order is not a safe general parser.",
                               "Reported change intervals can be absent and approximate point values are not precise intervals.",
                               "Three readable PDFs cannot establish cross-market extraction coverage or stable historical ETF holdings."])
    (HERE / "extracted_samples.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
