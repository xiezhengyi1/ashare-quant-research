"""Fit the three preregistered candidates on the physically truncated Qlib provider."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.contrib.model.gbdt import LGBModel
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.weight import Reweighter
from qlib.workflow import R
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PROVIDER = ROOT / "data_audit/train_csi800_2023_2025"
FACTORS = """KMID KLEN KSFT KSFT2 OPEN0 ROC5 ROC20 ROC60 MA5 MA20 MA60
 BETA20 BETA60 RSQR20 RSQR60 RSV20 RSV60 STD5 STD20 STD60 WVMA20 WVMA60
 VMA5 VMA20 VSTD20 CORR20 CORD20 CNTD5 CNTD20 SUMD20""".split()
FOLDS = [("A", "2024-08-31", "2024-09-01", "2024-12-31"),
         ("B", "2025-04-30", "2025-05-01", "2025-08-31"),
         ("C", "2025-08-31", "2025-09-01", "2025-12-31")]


class EqualDate(Reweighter):
    def __init__(self):
        pass

    def reweight(self, df):
        count = df.iloc[:, 0].groupby(level="datetime").transform("size")
        return len(df) / (count * count.index.get_level_values("datetime").nunique())


def ranked(values):
    return (values.groupby(level="datetime").rank(pct=True) - 0.5).astype("float32")


def load_features(provider, begin, end):
    intervals = pd.read_csv(provider / "instruments/csi800_pit.txt", sep="\t",
                            names=["code", "start", "end"], parse_dates=["start", "end"])
    intervals = intervals[(intervals.start <= pd.Timestamp(end)) & (intervals.end >= pd.Timestamp(begin))]
    codes = sorted(intervals.code.unique())
    calendar = pd.DatetimeIndex(D.calendar(end_time=end), name="datetime")
    cal = calendar[calendar >= begin]
    membership = pd.DataFrame(False, index=cal, columns=codes)
    for row in intervals.itertuples():
        membership.loc[row.start:row.end, row.code] = True
    expr, names = Alpha158DL.get_feature_config()
    formula = dict(zip(names, expr))
    inputs = [formula[name] for name in FACTORS] + ["$open", "$close", "$volume", "$amount"]
    pieces, op = [], []
    for i in range(0, len(codes), 60):
        raw = D.features(codes[i:i + 60], inputs, start_time=begin, end_time=end)
        raw.columns = FACTORS + ["open", "close", "volume", "amount"]
        raw = raw.swaplevel().sort_index()
        opens = raw.open.unstack().reindex(cal)
        op.append(opens)
        close = raw.close.unstack().reindex(cal)
        volume = raw.volume.unstack().reindex(cal)
        volume_ok = volume.gt(0)
        amount = raw.amount.unstack().reindex(cal)
        liquid = amount.rolling(20, min_periods=20).median().ge(50_000)
        eligible = (close.gt(0) & volume_ok & (close.gt(0) & volume_ok).cumsum().ge(120)
                    & liquid & membership[close.columns])
        candidates = eligible.stack()
        pieces.append(raw[FACTORS].reindex(candidates[candidates].index))
        print(f"Feature batch {min(i+60,len(codes))}/{len(codes)}", flush=True)
    features = pd.concat(pieces).replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    opens = pd.concat(op, axis=1)
    return ranked(features), -features.ROC60, opens


def make_supervised(features, opens):
    forward = opens.shift(-6).div(opens.shift(-1)).sub(1).stack().reindex(features.index)
    label = ranked(forward).rename("rank")
    return pd.concat({"feature": features, "label": label.to_frame()}, axis=1).dropna(), forward


def fit_models(frame, last_label_date, iteration):
    segment = ("2024-01-01", last_label_date)
    fit = frame.loc[segment[0]:segment[1]]
    dataset = DatasetH(handler=DataHandlerLP.from_df(fit), segments={"train": segment})
    model = LGBModel(loss="mse", num_boost_round=96, early_stopping_rounds=0,
                     learning_rate=.03, max_depth=4, num_leaves=15, min_data_in_leaf=500,
                     feature_fraction=.8, bagging_fraction=.8, bagging_freq=1,
                     lambda_l1=1., lambda_l2=20., max_bin=63, num_threads=4,
                     deterministic=True, force_col_wise=True, seed=20261201)
    weighting = EqualDate()
    with R.start(experiment_name="stock50_train", recorder_name=iteration):
        model.fit(dataset, verbose_eval=0, reweighter=weighting)
    ridge = Ridge(alpha=1000).fit(fit["feature"].values, fit["label"]["rank"].values,
                                  sample_weight=weighting.reweight(fit).values)
    return model.model, ridge, len(fit)


def train():
    OUT.mkdir(exist_ok=True)
    os.chdir(OUT)
    qlib.init(provider_uri=str(PROVIDER), region="cn", kernels=1, logging_level=30,
              exp_manager={"class":"MLflowExpManager","module_path":"qlib.workflow.expm",
                           "kwargs":{"uri":"sqlite:///training_runs.db","default_exp_name":"stock50"}})
    cal = pd.DatetimeIndex(D.calendar())
    assert cal.max() == pd.Timestamp("2025-12-31")
    features, momentum, opens = load_features(PROVIDER, "2023-01-03", "2025-12-31")
    frame, forward = make_supervised(features, opens)
    preds, metrics, sample_sizes = [], [], {}
    for fold, boundary, start, end in FOLDS + [("FINAL","2025-12-31",None,None)]:
        last_signal = cal[cal <= boundary][-7]
        lgb, ridge, count = fit_models(frame, last_signal, fold)
        sample_sizes[fold] = {"train_rows": count, "last_signal": str(last_signal.date()),
                              "latest_label_open": str(cal[cal.get_loc(last_signal)+6].date())}
        if fold == "FINAL":
            (OUT / "lgb.txt").write_text(lgb.model_to_string(), encoding="utf-8")
            np.savez(OUT / "ridge.npz", coef=ridge.coef_, intercept=ridge.intercept_,
                     features=np.array(FACTORS))
            break
        x = features.loc[start:end]
        scores = pd.DataFrame({"lgb":lgb.predict(x.values), "ridge":ridge.predict(x.values),
                               "momentum":momentum.reindex(x.index),"fold":fold},index=x.index)
        preds.append(scores)
        for model in ("lgb","ridge","momentum"):
            real = forward.reindex(x.index)
            signal_cut = cal[cal<=end][-7]
            aligned = pd.concat([scores[model],real.rename("return")], axis=1).loc[:signal_cut].dropna()
            ranks = aligned.groupby(level="datetime").rank()
            daily_ic = ranks.groupby(level="datetime").corr().xs(model,level=-1)["return"].dropna()
            metrics.append(dict(fold=fold, model=model, scored_days=len(daily_ic),
                                mean_daily_rank_ic=daily_ic.mean(), positive_fraction=(daily_ic>0).mean()))
        print(f"Completed {fold}: {count} training rows",flush=True)
    pd.concat(preds).to_pickle(OUT / "oof.inprogress")
    (OUT / "oof.inprogress").replace(OUT / "oof.pkl")
    pd.DataFrame(metrics).to_csv(OUT / "fold_ic.csv",index=False)
    (OUT / "fit.json").write_text(json.dumps(sample_sizes,indent=2),encoding="utf-8")


if __name__ == "__main__":
    train()
