"""Null panels: returns with a window's volatility and short-run reversal."""

import numpy as np
from scipy.signal import lfilter


def reversal(R):
    """Common first-order autocorrelation of returns net of the cross-sectional mean."""
    x = R - R.mean(0)
    x = x - x.mean(1, keepdims=True)                              # L 1 = 0: only this part
    return np.median((x[1:] * x[:-1]).sum(0) / (x[:-1] ** 2).sum(0))   # enters a spread


def shocks(form, rng, days):
    """Mean, reversal d and sign-flipped AR(1) residuals of the window, burn-in first."""
    R = form.to_numpy()
    T, d = len(R), reversal(R)
    u = R - R.mean(0)
    e = np.r_[u[:1], u[1:] - d * u[:-1]]                          # AR(1) residuals
    pick = np.r_[rng.integers(T, size=days - T), np.arange(T)]   # burn-in, then the window
    sign = rng.choice([-1.0, 1.0], size=(days, 1))                # one sign for all stocks keeps
    return R.mean(0), d, sign * e[pick]                           # the cross-section


def panel(form, rng, days):
    """Returns with the window's volatility and reversal, burn-in first: c + v_t, v_t = d v_{t-1} + eta_t."""
    c, d, eta = shocks(form, rng, days)
    return c + lfilter([1.0], [1.0, -d], eta, axis=0)
