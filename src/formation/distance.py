"""Distance pairs of Gatev et al. (2006)."""

import numpy as np
import pandas as pd

from config import TOP


def pairs(ret, i, j):
    """Log spreads (y_i - y_j) / 2: formation mean relative to the formation date (c), standard
    deviation, and the sum of squared deviations of prices scaled to 1 at the start (stat)."""
    y = ret.to_numpy().cumsum(0)
    s = (y[:, i] - y[:, j]) / 2
    p = np.exp(y)
    n = np.arange(len(i))
    baskets = pd.DataFrame({"basket": n, "k": 2, "c": s.mean(0) - s[-1], "sd": s.std(0, ddof=1),
                            "stat": ((p[:, i] - p[:, j]) ** 2).sum(0)})
    weights = pd.DataFrame({"basket": np.r_[n, n], "id": ret.columns[np.r_[i, j]],
                            "w": np.repeat([0.5, -0.5], len(i))})
    return baskets, weights


def form(ret):
    """The pairs with the smallest sum of squared deviations of prices scaled to 1 at the start."""
    p = np.exp(ret.to_numpy().cumsum(0))
    g = p.T @ p
    d = np.diag(g)
    i, j = np.triu_indices(len(d), 1)
    top = np.argsort(d[i] + d[j] - 2 * g[i, j])[:TOP]
    return pairs(ret, i[top], j[top])
