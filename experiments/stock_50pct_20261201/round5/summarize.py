"""Compare all starts, including those that missed the target."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    benchmark = pd.read_csv(HERE / "window_benchmarks.csv")
    summaries = []
    for family, folder in (("peers", HERE), ("boosting", HERE / "model")):
        for file in sorted(folder.glob("cash_starts_*.csv")):
            data = pd.read_csv(file).merge(benchmark, on=["start", "end"], validate="one_to_one")
            assert len(data) == 150 and data.start.is_unique and data.model.nunique() == 1
            np.testing.assert_allclose(data.terminal_nav / 200_000 - 1, data.net, atol=1e-10)
            best = data.loc[data.net.idxmax()]
            summaries.append(dict(family=family, model=best.model, starts=len(data),
                                  minimum=data.net.min(), median=data.net.median(), maximum=best.net,
                                  above_50=int(data.net.ge(.50).sum()),
                                  inherited_above_50=int(data.continuous.ge(.50).sum()),
                                  median_drawdown=data.drawdown.median(), worst_drawdown=data.drawdown.min(),
                                  beat_etf=int((data.net > data.etf_net).sum()),
                                  median_excess_etf=(data.net-data.etf_net).median(),
                                  beat_pool=int((data.net > data.pool_gross).sum()),
                                  median_excess_pool=(data.net-data.pool_gross).median(),
                                  best_start=best.start, best_end=best.end,
                                  best_window_etf=best.etf_net, best_window_pool=best.pool_gross))
    result = pd.DataFrame(summaries)
    assert len(result) == 4
    result.to_csv(HERE / "cash_start_summary.csv", index=False)
    print(result.round(4).to_string(index=False))
