"""Date groups, ordinal relevance, and one shared validation metric."""
import numpy as np
from scipy.stats import rankdata


def relevance(percentile):
    return np.minimum(np.floor(percentile * 10), 9).astype(np.int32)


def date_groups(positions):
    return np.unique(positions, return_counts=True)[1].astype(np.int32)


class DateRankIC:
    def __init__(self, targets, groups):
        self.row = np.repeat(np.arange(len(groups)), groups)
        starts = np.repeat(np.r_[0, np.cumsum(groups)[:-1]], groups)
        self.col = np.arange(len(targets)) - starts
        self.shape = (len(groups), int(groups.max()))
        truth = np.full(self.shape, np.nan)
        truth[self.row, self.col] = targets
        self.truth = rankdata(truth, axis=1, nan_policy="omit")
        self.truth -= np.nanmean(self.truth, axis=1, keepdims=True)

    def __call__(self, predictions, dataset):
        pred = np.full(self.shape, np.nan)
        pred[self.row, self.col] = predictions
        ranked = rankdata(pred, axis=1, nan_policy="omit")
        ranked -= np.nanmean(ranked, axis=1, keepdims=True)
        denominator = np.sqrt(np.nansum(ranked**2, axis=1) * np.nansum(self.truth**2, axis=1))
        correlations = np.nansum(ranked*self.truth, axis=1)[denominator > 0]/denominator[denominator > 0]
        return "date_rank_ic", float(correlations.mean()), True
