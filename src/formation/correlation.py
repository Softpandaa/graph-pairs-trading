"""Correlation portfolios: each stock against its most return-correlated stocks (Chen et al. 2019)."""

import numpy as np

from common import baskets
from config import TOP


def form(ret, k):
    """Each stock against the k stocks with the highest formation-period correlation of daily returns,
    with equal weights; the TOP portfolios with the smallest formation-period autocorrelation."""
    n = ret.shape[1]
    C = np.corrcoef(ret.to_numpy(), rowvar=False)
    np.fill_diagonal(C, -np.inf)
    W = np.zeros((n, n))
    W[np.arange(n)[:, None], np.argsort(-C, axis=1)[:, :k]] = 1.0
    return baskets.rows(ret, W, TOP)
