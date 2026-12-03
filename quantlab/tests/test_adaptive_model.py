import numpy as np
from quantlab.core.cv import Fold
from quantlab.paper.adaptive_model import fit_candidate,predict


def test_unknown_prediction_labels_do_not_remove_predictions_or_change_fit():
    rng=np.random.default_rng(24)
    x=rng.normal(size=(100,3)); y=x@np.array([.1,.2,.3]); t=np.arange(100)
    fold=Fold(0,slice(0,40),slice(50,65),slice(80,100),'rolling',10)
    coefficients,loss,test,_,_=fit_candidate(x,y,t,fold)
    changed=y.copy();changed[80:]=np.nan
    other,other_loss,other_test,_,_=fit_candidate(x,changed,t,fold)
    np.testing.assert_array_equal(test,other_test)
    np.testing.assert_array_equal(coefficients,other)
    assert loss==other_loss and test.sum()==20


def test_future_features_do_not_change_past_model():
    rng=np.random.default_rng(25)
    x=rng.normal(size=(100,3)); y=rng.normal(size=100);t=np.arange(100)
    fold=Fold(0,slice(0,40),slice(50,65),slice(80,100),'rolling',10)
    coefficients,loss,*_=fit_candidate(x,y,t,fold)
    changed=x.copy(); changed[80:]*=100
    other,other_loss,*_=fit_candidate(changed,y,t,fold)
    np.testing.assert_array_equal(coefficients,other)
    assert loss==other_loss
