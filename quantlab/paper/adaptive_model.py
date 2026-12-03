"""Small auditable ridge model; adaptation uses matured validation labels only."""
import numpy as np


def fit_ridge(x, y, penalty=10.0):
    design=np.column_stack([np.ones(len(x)),x]).astype(np.float64)
    regularizer=np.eye(design.shape[1])*penalty
    regularizer[0,0]=0
    return np.linalg.solve(design.T@design+regularizer,design.T@y)


def predict(x, coefficients):
    return coefficients[0]+x@coefficients[1:]


def fit_candidate(x,y,t,fold):
    complete=np.isfinite(x).all(axis=1)
    labeled=complete & np.isfinite(y)
    train=labeled & (t>=fold.train.start) & (t<fold.train.stop)
    valid=labeled & (t>=fold.valid.start) & (t<fold.valid.stop)
    # Prediction eligibility depends solely on observed features, never future returns.
    test=complete & (t>=fold.test.start) & (t<fold.test.stop)
    coefficients=fit_ridge(x[train],y[train])
    loss=float(np.mean((predict(x[valid],coefficients)-y[valid])**2))
    return coefficients,loss,test,int(train.sum()),int(valid.sum())
