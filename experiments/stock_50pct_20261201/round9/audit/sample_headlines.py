"""Select training headlines by score and deterministic SHA-256 rank."""
import hashlib

import pandas as pd

from ..media.media_replay import TRAIN_NEWS, headline_score


def select():
    rows = pd.read_csv(TRAIN_NEWS, encoding="utf-8-sig", dtype=str)
    dates = pd.to_datetime(rows.published, format="mixed")
    assert dates.dt.year.isin([2024, 2025]).all()
    distinct = rows.sort_values(["published", "source"]).drop_duplicates("headline").copy()
    distinct["score"] = distinct.headline.map(lambda title: headline_score(title)[1])
    signed = distinct.loc[distinct.score.ne(0)].copy()
    signed["sha256"] = signed.headline.map(lambda title: hashlib.sha256(title.encode("utf-8")).hexdigest())
    sample = signed.sort_values(["score", "sha256"]).groupby("score", sort=True).head(8)
    return signed.groupby("score").size(), sample.reset_index(drop=True)


if __name__ == "__main__":
    counts, rows = select()
    print(counts.to_string())
    print(rows.to_string(index=False))
