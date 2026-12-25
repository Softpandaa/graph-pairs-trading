"""Portfolio tables and spread paths."""

import numpy as np
import pandas as pd

from common.measures import within
from config import RESULTS

KEYS = ["method", "date", "T", "basket"]


def spread(ret, W):
    """Log spread paths W P, one column per portfolio, P = 0 on the formation date; a path is
    missing from the first day one of its members lacks a return."""
    P = np.vstack([np.zeros(ret.shape[1]), np.cumsum(ret, axis=0)])
    s = np.nan_to_num(P) @ W.T
    s[np.isnan(P).astype(float) @ (W.T != 0) > 0] = np.nan
    return s


def table(ret, legs, stat):
    """Portfolio and weight tables of portfolios given as rows of `legs` (weights on the columns of
    ret): formation mean relative to the formation date (c), standard deviation (sd), statistic."""
    s = ret.to_numpy().cumsum(0) @ legs.T
    n = np.arange(len(legs))
    baskets = pd.DataFrame({"basket": n, "k": (legs != 0).sum(1), "c": s.mean(0) - s[-1],
                            "sd": s.std(0, ddof=1), "stat": stat})
    b, j = np.nonzero(legs)
    weights = pd.DataFrame({"basket": b, "id": ret.columns[j], "w": legs[b, j]})
    return baskets, weights


def rows(ret, W, top):
    """Each stock against its graph neighbors, omega_i = (e_i - sum_j pi_ij e_j) / 2 with
    pi_ij = W_ij / d_i, for every stock with an edge; the `top` portfolios with the smallest
    formation-period first-order autocorrelation around the formation mean."""
    d = W.sum(1)
    i = np.flatnonzero(d > 0)
    legs = -W[i] / d[i, None] / 2
    legs[np.arange(len(i)), i] = 0.5
    stat = within(ret.to_numpy().cumsum(0) @ legs.T)
    keep = np.argsort(stat)[:top]
    return table(ret, legs[keep], stat[keep])


def save(method, **tables):
    """Write the tables of one method: baskets and weights, and any further tables (info, graph)."""
    out = RESULTS / "formation" / method
    out.mkdir(parents=True, exist_ok=True)
    for name, x in tables.items():
        keys = KEYS if name in ("baskets", "weights") else KEYS[:-1]
        x.set_index(keys).reset_index().to_parquet(out / f"{name}.parquet", index=False)


def load(method, name=None):
    """Portfolios and weights of one method, or one of its further tables by name."""
    out = RESULTS / "formation" / method
    if name:
        return pd.read_parquet(out / f"{name}.parquet")
    return pd.read_parquet(out / "baskets.parquet"), pd.read_parquet(out / "weights.parquet")
