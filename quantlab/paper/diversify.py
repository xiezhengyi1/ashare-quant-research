"""Greedy positive-correlation cap, using only trailing observed returns."""
import numpy as np


def select_uncorrelated(candidates,correlation,limit=.65,top_k=12):
    selected=[]
    for candidate in candidates:
        if selected:
            correlations=correlation[candidate,selected]
            if not np.isfinite(correlations).all() or np.any(correlations>limit):
                continue
        selected.append(int(candidate))
        if len(selected)==top_k:
            break
    return selected
