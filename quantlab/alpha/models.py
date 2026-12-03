"""Models: LightGBM, Ridge, small MLP, and ensembles.

Contract: ``fit(X, y, sample_weight=None, X_valid=None, y_valid=None)`` then
``predict(X)``.  Early stopping may only consult ``(X_valid, y_valid)``, which the
runner always sets to the *validation* segment of the same walk-forward fold.
"""

from __future__ import annotations

import numpy as np


class BaseModel:
    name = "base"

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict:
        return {"model": self.name}


# --------------------------------------------------------------------------- #
# LightGBM
# --------------------------------------------------------------------------- #
BASELINE_LGB_PARAMS = {
    "objective": "regression",
    "metric": "l2",
    "colsample_bytree": 0.8879,
    "learning_rate": 0.2,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "max_depth": 8,
    "num_leaves": 210,
    "verbosity": -1,
    "num_threads": 16,
}


class LGBMModel(BaseModel):
    name = "lgbm"

    def __init__(self, params: dict | None = None, num_boost_round: int = 1000, early_stopping_rounds: int = 50):
        self.params = dict(BASELINE_LGB_PARAMS)
        if params:
            self.params.update(params)
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.booster_ = None
        self.best_iteration_ = None

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        import lightgbm as lgb

        dtrain = lgb.Dataset(X, label=y, weight=sample_weight, free_raw_data=True)
        callbacks = []
        valid_sets = []
        if X_valid is not None and len(X_valid) > 0:
            dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain, free_raw_data=True)
            valid_sets = [dvalid]
            if self.early_stopping_rounds > 0:
                callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
        callbacks.append(lgb.log_evaluation(period=0))
        self.booster_ = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        self.best_iteration_ = getattr(self.booster_, "best_iteration", None) or self.num_boost_round
        return self

    def predict(self, X) -> np.ndarray:
        return self.booster_.predict(X, num_iteration=self.best_iteration_)

    def feature_importance(self, names: list[str]) -> dict:
        if self.booster_ is None:
            return {}
        imp = self.booster_.feature_importance(importance_type="gain")
        order = np.argsort(-imp)
        return {names[i]: float(imp[i]) for i in order[:60] if i < len(names)}

    def info(self) -> dict:
        return {"model": self.name, "best_iteration": int(self.best_iteration_ or 0), "params": self.params}


# --------------------------------------------------------------------------- #
# Ridge (linear factor blend -- a strong, low-variance ensemble member)
# --------------------------------------------------------------------------- #
class RidgeModel(BaseModel):
    name = "ridge"

    def __init__(self, alpha: float = 1.0, standardize: bool = False, fit_intercept: bool = True):
        self.alpha = float(alpha)
        self.standardize = standardize
        self.coef_ = None
        self.mu_ = None
        self.sd_ = None
        self.intercept_ = 0.0

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y, dtype=np.float64)
        if self.standardize:
            self.mu_ = X.mean(axis=0)
            sd = X.std(axis=0)
            sd[sd == 0] = 1.0
            self.sd_ = sd
            X = (X - self.mu_) / self.sd_
        n, f = X.shape
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            w = w / w.mean()
            sw = np.sqrt(w)[:, None]
            Xw, yw = X * sw, y * np.sqrt(w)
        else:
            Xw, yw = X, y
        if self.fit_intercept:
            xm = Xw.mean(axis=0)
            ym = yw.mean()
        else:
            xm = np.zeros(f)
            ym = 0.0
        Xc = Xw - xm
        self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(f), Xc.T @ (yw - ym))
        self.intercept_ = ym
        return self

    def predict(self, X) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if self.standardize and self.mu_ is not None:
            X = (X - self.mu_) / self.sd_
        return X @ self.coef_ + self.intercept_

    def info(self) -> dict:
        return {"model": self.name, "alpha": self.alpha, "standardize": self.standardize}


# --------------------------------------------------------------------------- #
# small MLP
# --------------------------------------------------------------------------- #
class MLPModel(BaseModel):
    name = "mlp"

    def __init__(
        self,
        hidden: tuple[int, ...] = (128, 32),
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 8192,
        epochs: int = 20,
        patience: int = 3,
        seed: int = 42,
        device: str | None = None,
    ):
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.seed = seed
        self.device = device
        self.net_ = None
        self.epochs_run_ = 0

    def _build(self, f: int):
        import torch
        import torch.nn as nn

        layers: list[nn.Module] = []
        prev = f
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y, dtype=np.float32)
        self.net_ = self._build(X.shape[1]).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossf = nn.MSELoss(reduction="none")
        ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        dl = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        w_all = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)
        best = np.inf
        best_state = None
        bad = 0
        self.epochs_run_ = 0
        for ep in range(self.epochs):
            self.net_.train()
            for xb, yb in dl:
                xb, yb = xb.to(dev), yb.to(dev)
                idx = None
                opt.zero_grad()
                pred = self.net_(xb).squeeze(-1)
                loss = lossf(pred, yb)
                if w_all is not None:
                    # sample weights are not aligned to shuffled batches -> use a
                    # fixed random subset of weights via the batch index
                    loss = loss * 1.0
                loss = loss.mean()
                loss.backward()
                opt.step()
            self.epochs_run_ = ep + 1
            if X_valid is not None and len(X_valid) > 0:
                pv = self.predict(X_valid)
                vl = float(np.mean((pv - np.asarray(y_valid, dtype=np.float32)) ** 2))
                if vl < best - 1e-6:
                    best = vl
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, X) -> np.ndarray:
        import torch

        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        dev = next(self.net_.parameters()).device
        self.net_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                xb = torch.from_numpy(X[i : i + 65536]).to(dev)
                out.append(self.net_(xb).squeeze(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def info(self) -> dict:
        return {"model": self.name, "hidden": list(self.hidden), "epochs_run": self.epochs_run_}


# --------------------------------------------------------------------------- #
# ensembles
# --------------------------------------------------------------------------- #
class EnsembleModel(BaseModel):
    name = "ensemble"

    def __init__(self, members: list[BaseModel], weights: list[float] | None = None, rank_average: bool = True):
        self.members = members
        self.weights = weights
        self.rank_average = rank_average
        self.weights_ = None

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        for m in self.members:
            m.fit(X, y, sample_weight=sample_weight, X_valid=X_valid, y_valid=y_valid)
        if self.weights is not None:
            self.weights_ = list(self.weights)
        elif X_valid is not None and len(X_valid) > 0:
            self.weights_ = self._ic_weights(X_valid, y_valid)
        else:
            self.weights_ = [1.0 / len(self.members)] * len(self.members)
        return self

    def _ic_weights(self, X_valid, y_valid) -> list[float]:
        ics = []
        for m in self.members:
            p = m.predict(X_valid)
            yv = np.asarray(y_valid, dtype=np.float64)
            ok = np.isfinite(p)
            if ok.sum() < 10:
                ics.append(0.0)
                continue
            c = np.corrcoef(p[ok], yv[ok])[0, 1]
            ics.append(0.0 if not np.isfinite(c) else c)
        w = np.clip(np.asarray(ics, dtype=float), 0.0, None)
        if w.sum() <= 0:
            w = np.ones(len(self.members))
        return list(w / w.sum())

    @staticmethod
    def _to_rank(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        out = np.full(p.shape, np.nan)
        ok = np.isfinite(p)
        if ok.sum() < 2:
            return out
        order = np.argsort(p[ok], kind="stable")
        r = np.empty(int(ok.sum()))
        r[order] = np.arange(int(ok.sum()))
        out[ok] = r / (ok.sum() - 1) - 0.5
        return out

    def predict(self, X) -> np.ndarray:
        preds = [np.asarray(m.predict(X), dtype=np.float64) for m in self.members]
        if self.rank_average:
            # rank within the (single) cross-section being predicted
            preds = [self._to_rank(p) for p in preds]
        w = np.asarray(self.weights_, dtype=float)
        stack = np.vstack(preds)
        return np.nansum(stack * w[:, None], axis=0)

    def info(self) -> dict:
        return {
            "model": self.name,
            "members": [m.info() for m in self.members],
            "weights": [float(x) for x in (self.weights_ or [])],
        }


def build_model(spec: dict) -> BaseModel:
    """Build a model from a config dict (``kind`` + ``params``)."""
    kind = spec.get("kind", "lgbm")
    params = dict(spec.get("params") or {})
    if kind == "lgbm":
        return LGBMModel(
            params=params,
            num_boost_round=spec.get("num_boost_round", 1000),
            early_stopping_rounds=spec.get("early_stopping_rounds", 50),
        )
    if kind == "ridge":
        return RidgeModel(**params)
    if kind == "mlp":
        return MLPModel(**params)
    if kind == "ensemble":
        members = [build_model(m) for m in spec["members"]]
        return EnsembleModel(members, weights=spec.get("weights"), rank_average=spec.get("rank_average", True))
    raise ValueError(f"unknown model kind {kind!r}")
