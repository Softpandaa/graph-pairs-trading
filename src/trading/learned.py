"""Learned entry filter: the rule opens a position only where a classifier predicts convergence."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import baskets, data
from config import (LEARN_P, LEARN_START, LOGIT_ITER, MLP_ALPHA, MLP_HIDDEN, MLP_ITER, MLP_SEED, MOVE_DAYS,
                    OPEN_Z, VOL_DAYS, VOL_MIN)
from trading import backtest

FEATURES = ["absz", "back5", "vol20", "left", "logk"]
METHODS = ("distance", "edges", "network")


def models():
    """The classifiers compared: logistic regression and a small MLP on the same inputs."""
    pre = [SimpleImputer(strategy="median"), StandardScaler()]
    return {"logit": make_pipeline(*pre, LogisticRegression(max_iter=LOGIT_ITER)),
            "mlp": make_pipeline(*pre, MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, alpha=MLP_ALPHA,
                                                     early_stopping=True, max_iter=MLP_ITER,
                                                     random_state=MLP_SEED))}


def candidates(method, ret):
    """Every close with |z| > OPEN_Z of every portfolio of a method, with its inputs and label.
    absz: |z|; back5: change of z over MOVE_DAYS toward the mean; vol20: standard deviation of the
    daily change of z over VOL_DAYS; left: share of the trading period left; logk: log number of
    stocks; y: 1 if z crosses 0 before the end of the period and before a missing return."""
    B, Wt = baskets.load(method)
    out = []
    for date, b in B.groupby("date"):
        w = Wt[Wt.date == date]
        R = data.ahead(ret, date)
        W = w.pivot(index="basket", columns="id", values="w").fillna(0.0)
        s = baskets.spread(R[W.columns].to_numpy(), W.to_numpy())
        b = b.set_index("basket").loc[W.index]
        z = (s - b.c.to_numpy()) / b.sd.to_numpy()          # row 0 the formation date
        T = len(z) - 1
        day = np.r_[np.datetime64(date), R.index.to_numpy()]
        dz = pd.DataFrame(np.diff(z, axis=0, prepend=np.nan))
        vol = dz.rolling(VOL_DAYS, min_periods=VOL_MIN).std().to_numpy()
        k = (W != 0).sum(axis=1).to_numpy()
        for j, name in enumerate(W.index):
            x = z[:, j]
            for t in np.flatnonzero(np.abs(np.nan_to_num(x[:T])) > OPEN_Z):
                sgn, fut = np.sign(x[t]), x[t + 1:]
                stop = np.flatnonzero(~np.isfinite(fut))
                fut = fut[:stop[0]] if len(stop) else fut
                out.append((method, date, name, t, day[t], day[-1], abs(x[t]),
                            sgn * (x[t - MOVE_DAYS] - x[t]) if t >= MOVE_DAYS else np.nan,
                            vol[t, j], (T - t) / T, np.log(k[j]),
                            float((sgn * fut <= 0).any())))
    return pd.DataFrame(out, columns=["method", "date", "basket", "t", "day", "end", *FEATURES, "y"])


def walk_forward(tab, model):
    """Out-of-sample probability of convergence for every candidate from LEARN_START on."""
    p = pd.Series(np.nan, index=tab.index)
    for year in range(LEARN_START, tab.day.dt.year.max() + 1):
        fit = tab[tab.end < pd.Timestamp(year, 1, 1)]
        test = tab.day.dt.year == year
        if test.any():
            model.fit(fit[FEATURES], fit.y)
            p[test] = model.predict_proba(tab.loc[test, FEATURES])[:, 1]
    return p


def masks(tab, p, T):
    """Boolean per close for each portfolio: True where a candidate may open."""
    allow = {}
    ok = tab[p.reindex(tab.index).ge(LEARN_P)]
    for (date, name), g in ok.groupby(["date", "basket"]):
        a = np.zeros(T + 1, bool)
        a[g.t.to_numpy()] = True
        allow[(date, name)] = a
    return allow


def run(methods=METHODS):
    """Fit both classifiers on the candidates of all methods and backtest the filtered rule on the network
    portfolios."""
    ret, _ = data.load()
    tab = pd.concat([candidates(m, ret) for m in methods], ignore_index=True)
    tab["day"], tab["end"] = pd.to_datetime(tab.day), pd.to_datetime(tab.end)
    T = int(tab.t.max()) + 1
    for name, model in models().items():
        p = walk_forward(tab, model)
        backtest.run("network", allow=masks(tab[tab.method == "network"], p, T), name=name)
