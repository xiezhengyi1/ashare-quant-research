"""Resolve a signal and its next opening only from a published exchange calendar."""
import json
from datetime import date, timedelta
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent / "calendar"


def month_path(day):
    return DIRECTORY / f"{day:%Y-%m}.json"


def is_session(day):
    value = date.fromisoformat(day)
    month = json.loads(month_path(value).read_text(encoding="utf-8"))
    assert month["month"] == value.strftime("%Y-%m") and month["source"]
    return value.day in month["sessions"]


def next_session(day):
    if not is_session(day):
        raise ValueError(f"{day} is not an exchange session")
    after = date.fromisoformat(day) + timedelta(days=1)
    while not is_session(after.isoformat()):
        after += timedelta(days=1)
    return after.isoformat()
