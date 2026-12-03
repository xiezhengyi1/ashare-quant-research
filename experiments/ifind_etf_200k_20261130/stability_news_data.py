"""Archive actual CPI, payroll, and FOMC publication dates."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import unescape
from urllib.request import Request, urlopen

import pandas as pd

from .stability import TRAIN_END, VALIDATION
from .stability_overseas_data import fetch, load as overseas
from .stability_v2_data import ROOT


OUT = ROOT / "macro_news_v22"
BLS = "https://blsmon1.bls.gov"
FED = "https://www.federalreserve.gov"
CALENDAR = f"{FED}/monetarypolicy/fomccalendars.htm"
REVISIONS = "https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm"
BLS_TYPES = {"Consumer Price Index": "cpi", "Employment Situation": "payroll"}


def fetch_text(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=22) as response:
        return response.read().decode("utf-8")


def cached_html(url, path):
    if not path.exists():
        path.write_text(fetch_text(url), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def text(fragment):
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", fragment)).split())


def cells(page):
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", page, re.S | re.I):
        yield [text(value) for value in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S | re.I)]


def occurrence(name, ref, published_date, clock, source):
    stamp = datetime.strptime(published_date, "%A, %B %d, %Y").date().isoformat()
    return dict(kind=BLS_TYPES[name], reference=ref, us_date=stamp, us_time=clock, source=source)


def bls_records(years, directory):
    records = {}
    for year in years:
        url = f"{BLS}/schedule/{year}/home.htm"
        page = cached_html(url, directory / f"bls_{year}.html")
        for row in cells(page):
            if len(row) == 3 and " for " in row[2]:
                title, period = row[2].split(" for ", 1)
                if title in BLS_TYPES:
                    stamp = datetime.strptime(row[1], "%I:%M %p").strftime("%H:%M")
                    entry = occurrence(title, period, row[0], stamp, url)
                    records[(title, period)] = entry
    if 2025 in years:
        page = cached_html(f"{BLS}/bls/2025-lapse-revised-release-dates.htm", directory / "bls_revisions.html")
        for row in cells(page):
            if len(row) != 5 or row[0] not in BLS_TYPES:
                continue
            title, ref, _, revised, clock = row
            if revised.startswith("Canceled"):
                records.pop((title, ref), None)
            elif revised != "NO CHANGE":
                clock = datetime.strptime(clock.removesuffix(" ET"), "%I:%M %p").strftime("%H:%M")
                records[(title, ref)] = occurrence(title, ref, revised, clock, REVISIONS)
    return list(records.values())


def statement(code, directory):
    url = f"{FED}/newsevents/pressreleases/monetary{code}a.htm"
    page = cached_html(url, directory / f"fed_{code}.html")
    title = text(re.search(r"<title>(.*?)</title>", page, re.S)[1])
    if not title.endswith("Federal Reserve issues FOMC statement"):
        return None
    display = text(re.search(r'<p class="releaseTime">(.*?)</p>', page, re.S)[1])
    found = re.search(r"(\d{1,2}:\d{2})\s*(a\.m\.|p\.m\.)", display)
    clock = datetime.strptime(f"{found[1]} {found[2].replace('.', '')}", "%I:%M %p").strftime("%H:%M")
    stamp = datetime.strptime(code, "%Y%m%d").date().isoformat()
    return dict(kind="fomc", reference=stamp, us_date=stamp, us_time=clock, source=url)


def fed_links(span):
    page = fetch_text(CALENDAR)
    links = set(re.findall(r"/newsevents/pressreleases/monetary(\d{8})a\.htm", page))
    return sorted(code for code in links if span[0].replace("-", "") <= code <= span[1].replace("-", ""))


def collect(stage):
    if stage == "validation":
        from .stability_news_v22 import read_lock
        read_lock()
    span = ("2024-01-01", TRAIN_END) if stage == "train" else VALIDATION
    years = range(int(span[0][:4]), int(span[1][:4])+1)
    directory = OUT / f"raw_{stage}"
    directory.mkdir(exist_ok=True, parents=True)
    linked = directory / "fed_index_selected.txt"
    if not linked.exists():
        linked.write_text("\n".join(fed_links(span)) + "\n", encoding="utf-8")
    codes = linked.read_text(encoding="utf-8").split()
    with ThreadPoolExecutor(max_workers=4) as pool:
        calls = [pool.submit(statement, code, directory) for code in codes]
        releases = [x for job in calls if (x := job.result()) is not None]
    releases.extend(bls_records(years, directory))
    data = pd.DataFrame(releases).sort_values(["us_date", "us_time"])
    data = data.loc[data.us_date.between(*span)]
    assert not data.duplicated(["kind", "us_date"]).any()
    if stage == "train":
        assert data.kind.value_counts().to_dict() == {"cpi": 23, "payroll": 23, "fomc": 16}
    else:
        prices = [fetch(name, span, directory) for name in ("SP500", "VIXCLS")]
        pd.concat(prices, axis=1, join="inner").to_csv(OUT / "validation_us_close.csv")
    data.to_csv(OUT / f"{stage}_release_calendar.csv", index=False)
    print(data.kind.value_counts().to_string(), "dates:", data.us_date.nunique(), flush=True)


def load(stage):
    return pd.read_csv(OUT/f"{stage}_release_calendar.csv", parse_dates=["us_date"], dtype={"us_time": str})


def us_closes(stage):
    if stage == "train":
        return overseas("train")[["SP500", "VIXCLS"]]
    return pd.read_csv(OUT/"validation_us_close.csv", parse_dates=["observation_date"], index_col="observation_date")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validation"))
    collect(parser.parse_args().stage)
