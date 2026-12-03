"""Summarize the matched single, staggered large, and staggered small accounts."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def summary(frame):
    ret = frame.net
    return dict(starts=len(ret), minimum=ret.min(), median=ret.median(), maximum=ret.max(),
                p90_p10=ret.quantile(.9)-ret.quantile(.1), hits=int(ret.ge(.5).sum()),
                worst_drawdown=frame.drawdown.min(), median_drawdown=frame.drawdown.median(),
                median_fees=frame.fees.median())


if __name__ == "__main__":
    small = pd.read_csv(HERE / "sleeves/paired_windows.csv").set_index(["start", "end"])
    big = pd.read_csv(HERE / "scale_control.csv").set_index(["start", "end"])
    single = pd.read_csv(HERE.parent / "round5/cash_starts_peer_diffusion.csv").set_index(["start", "end"])
    assert len(single) == 150 and small.index.equals(big.index) and big.index.equals(single.index)
    curves = {"single_200k": single, "staggered_200k_scaled": big, "staggered_40k": small}
    pd.DataFrame({key: summary(value) for key, value in curves.items()}).T.to_csv(HERE / "comparison.csv",
                                                                                  index_label="structure")
    drops = pd.DataFrame(index=single.index)
    drops["stagger_effect"] = big.net-single.net
    drops["capital_size_effect"] = small.net-big.net
    drops["additional_fee_fraction"] = (small.fees-big.fees)/200_000
    drops["size_effect_before_booked_fees"] = drops.capital_size_effect + drops.additional_fee_fraction
    drops["total_change"] = small.net-single.net
    drops["exposure_change"] = small.mean_exposure-big.mean_exposure
    np.testing.assert_allclose(drops.stagger_effect + drops.capital_size_effect, drops.total_change)
    drops.to_csv(HERE / "matched_effects.csv")
    print(pd.read_csv(HERE / "comparison.csv").round(5).to_string(index=False))
    print("Median paired effects:", drops.median().round(5).to_dict())
    print("Average market exposure, medians:", small.mean_exposure.median(), big.mean_exposure.median())
