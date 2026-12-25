"""Summary of the backtests, computed from the daily portfolio returns in results/trading/."""

import numpy as np
import pandas as pd

from config import DAYS_YEAR, RESULTS, TRADE_LAGS
from trading import backtest


def tstat(x, lags=TRADE_LAGS):
    """Newey-West t-statistic of the mean of a daily series (Bartlett weights)."""
    x = np.asarray(x, dtype=float)
    u, n = x - x.mean(), len(x)
    v = u @ u / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    return x.mean() / np.sqrt(v / n)


def row(method, rule="gatev", start=None):
    """One line of the table for a method; start: first day kept (trades opened from it on)."""
    out = RESULTS / "trading" / method / rule
    daily, trades = pd.read_parquet(out / "daily.parquet"), pd.read_parquet(out / "trades.parquet")
    if start is not None:
        daily, trades = daily[daily.day >= start], trades[trades.open >= start]
    s = backtest.strategy(daily)
    return pd.Series({
        "converged": (trades.exit == "converged").mean(),
        "gross": s.gross.mean() * DAYS_YEAR, "t_gross": tstat(s.gross),
        "net": s.net.mean() * DAYS_YEAR, "t_net": tstat(s.net),
        "breakeven_bps": (s.gross.mean() - s.borrow.mean()) / s.traded.mean() * 1e4}, name=method)


def gap(method, rule, start=None, base="network"):
    """Annualized mean difference in the return after costs, base minus method, and its t-statistic."""
    net = [backtest.strategy(pd.read_parquet(RESULTS / "trading" / m / rule / "daily.parquet")).net
           for m in (base, method)]
    d = (net[0] - net[1]).loc[start:].dropna()
    return pd.Series({"gap": d.mean() * DAYS_YEAR, "t_gap": tstat(d) if method != base else np.nan}, name=method)


def table(methods, rule="gatev", start=None):
    """Summary of each method under one rule."""
    return pd.DataFrame([pd.concat([row(m, rule, start), gap(m, rule, start)]).rename(m) for m in methods])
