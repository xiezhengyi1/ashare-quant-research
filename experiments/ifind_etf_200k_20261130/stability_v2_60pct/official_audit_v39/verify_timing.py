"""Independently verify disclosure timing and fold-safe open-to-open horizons."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.ifind_etf_200k_20261130.stability import FOLDS
from experiments.ifind_etf_200k_20261130.stability_new_listings_v12 import inputs


OUT = Path(__file__).resolve().parent
INDEX = OUT.parent/"earnings_panel_v38/earliest_fold_official_documents.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sessions = inputs("train")[0].index
    notices = pd.read_csv(INDEX, dtype=str)
    assert len(notices) == 204
    fold_name = "2024H2"
    dates = sessions[(sessions >= FOLDS[fold_name][0]) & (sessions <= FOLDS[fold_name][1])]
    daily = set(sessions.strftime("%Y-%m-%d"))
    safe, withheld_same_day = 0, 0
    excluded = []
    for row in notices.itertuples():
        pos = sessions.searchsorted(pd.Timestamp(row.publication_date), side="right")
        signal, first_open = sessions[pos:pos+2].strftime("%Y-%m-%d")
        assert (row.signal_date, row.first_open) == (signal, first_open)
        assert signal > row.publication_date and first_open > signal
        withheld_same_day += int(row.publication_date in daily)
        idx = dates.get_loc(pd.Timestamp(signal))
        if idx+6 < len(dates):
            safe += 1
        else:
            excluded.append(dict(announcement_id=row.announcement_id, code=row.code, signal=signal,
                                 first_open=first_open))
    boundaries = {}
    for fold, (start, end) in FOLDS.items():
        period = sessions[(sessions >= start) & (sessions <= end)]
        last = len(period)-7
        assert period[last+1] == period[-6] and period[last+6] == period[-1]
        boundaries[fold] = dict(last_safe_signal=period[last].strftime("%Y-%m-%d"),
                                entry_open=period[last+1].strftime("%Y-%m-%d"),
                                exit_open=period[last+6].strftime("%Y-%m-%d"),
                                unsafe_last_six_signals=period[-6:].strftime("%Y-%m-%d").tolist(),
                                fold_last_day=period[-1].strftime("%Y-%m-%d"))
    result = dict(index_sha256=sha(INDEX), timing_definition="publication day < signal close; enter t+1 open and exit t+6 open",
                  documents=len(notices), same_day_trading_publications=withheld_same_day,
                  t_plus_6_inside_earliest_fold=safe, excluded_from_earliest_fold=excluded,
                  boundaries=boundaries, verifier_sha256=sha(Path(__file__)))
    (OUT/"timing_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
