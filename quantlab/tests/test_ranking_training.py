import numpy as np
from experiments.research_restart.ranking_training import relevance, date_groups, DateRankIC


def test_relevance_and_variable_date_groups():
    np.testing.assert_array_equal(relevance(np.array([.01,.15,.55,.99,1.])), [0,1,5,9,9])
    np.testing.assert_array_equal(date_groups(np.array([2,2,2,4,4,8,8,8,8])), [3,2,4])


def test_shared_rank_ic_is_equal_date_weighted_and_ignores_grade_scale():
    target = np.array([.1,.2,.3,.4,.5])
    metric = DateRankIC(target, np.array([3,2]))
    assert metric(np.array([1.,2.,3.,9.,8.]), None) == ("date_rank_ic",0.,True)
    assert metric(target, None) == ("date_rank_ic",1.,True)


def test_constant_score_date_is_excluded_like_existing_ic():
    metric = DateRankIC(np.array([1.,2.,3.,4.]), np.array([2,2]))
    assert metric(np.array([5.,5.,8.,9.]), None)[1] == 1.
