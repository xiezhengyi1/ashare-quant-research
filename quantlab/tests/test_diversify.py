import numpy as np
from quantlab.paper.diversify import select_uncorrelated


def test_correlated_top_ranked_name_is_replaced_without_lookahead():
    correlation=np.array([[1,.9,.2],[.9,1,.1],[.2,.1,1]])
    assert select_uncorrelated([0,1,2],correlation,top_k=2)==[0,2]


def test_unmeasurable_pair_not_treated_as_diversified():
    correlation=np.array([[1,np.nan,-.7],[np.nan,1,.1],[-.7,.1,1]])
    assert select_uncorrelated([0,1,2],correlation,top_k=3)==[0,2]
