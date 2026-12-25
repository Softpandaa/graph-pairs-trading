"""First-order autocorrelation of spreads around their formation mean, and Newey-West inference."""

import numpy as np


def lag1(u):
    """Slope of u_t on u_{t-1} without an intercept, u the spread minus its formation mean.
    Row 0 is the formation date d; the products start at d+2 (one-day wait); a column ends at its
    first missing value (last available price, Gatev et al. 2006)."""
    v = np.isfinite(u).cumprod(0).astype(bool)
    m = v[1:-1] & v[2:]
    x, y = np.where(m, u[1:-1], 0.0), np.where(m, u[2:], 0.0)
    return (x * y).sum(0) / (x * x).sum(0)


def within(s):
    """Formation-period first-order autocorrelation of each column of s around its formation mean:
    the ranking statistic of the network and edge portfolios."""
    u = s - s.mean(0)
    return (u[1:] * u[:-1]).sum(0) / (u[:-1] ** 2).sum(0)


def nw(x, lags):
    """Mean of a series with its standard error of Newey and West (1987) (Bartlett weights) and t-statistic;
    missing values dropped."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(var / n)
    return {"mean": x.mean(), "se": se, "t": x.mean() / se, "n": n}
