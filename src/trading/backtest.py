"""Backtest of one trading rule on the portfolios of a method."""

import numpy as np
import pandas as pd

from common import baskets, cost, data
from config import DATA, FEE, RESULTS
from trading.rules import RULES


def one(w, z, r, o, rule, allow=None):
    """One portfolio over one trading period. w: weights (legs); z: z-scores, row 0 the formation
    date; r, o: trading-period returns and open-to-close log gaps of the legs (days x legs).
    allow: optional boolean per close for the learned filter.
    Returns daily gross P&L, dollars traded, borrow fee, and the list of trades."""
    T = len(r)
    want = RULES[rule](z, allow=allow)                      # position wanted after each close
    gross, traded, fee = np.zeros(T), np.zeros(T), np.zeros(T)
    trades, pos, start = [], 0.0, None
    for t in range(T):
        if np.isnan(r[t]).any() or np.isnan(o[t]).any():    # failed trade: out at the last close
            if pos:
                traded[t - 1] += cost.trade(pos, w)
                trades.append((start, t - 1, pos, "missing"))
            return gross, traded, fee, trades
        new = want[t] if np.isfinite(z[t]) else 0.0         # wanted after close t-1, row t of z
        night, day = np.exp(r[t] + o[t]) - 1, np.exp(-o[t]) - 1
        gross[t] = pos * (w @ night) + new * (w @ day)
        traded[t] = cost.trade(new - pos, w)
        if new != pos:                                      # bookkeeping of trades
            if pos:
                trades.append((start, t, pos, "converged"))
            start = t if new else None
        if new:
            drift = np.exp(r[t]) - 1 if new == pos else day
            traded[t] += cost.rebalance(new, w, drift)
            fee[t] = cost.borrow(new, w)
        pos = new
    if pos:                                                 # end of the trading period
        traded[T - 1] += cost.trade(pos, w)
        trades.append((start, T - 1, pos, "end"))
    return gross, traded, fee, trades


def cohort(ret, oc, date, b, w, rule, allow=None):
    """All portfolios formed on one date: daily P&L per portfolio and their trades."""
    R, O = data.ahead(ret, date), data.ahead(oc, date)
    W = w.pivot(index="basket", columns="id", values="w").fillna(0.0)
    r, o = R[W.columns].to_numpy(), O[W.columns].to_numpy()
    s = baskets.spread(r, W.to_numpy())
    b = b.set_index("basket").loc[W.index]
    z = (s - b.c.to_numpy()) / b.sd.to_numpy()
    days, out, log = R.index, [], []
    for k, name in enumerate(W.index):
        legs = W.iloc[k].to_numpy() != 0
        a = None if allow is None else allow.get((date, name), np.zeros(len(z), bool))
        g, x, f, tr = one(W.iloc[k].to_numpy()[legs], z[:, k], r[:, legs], o[:, legs], rule, a)
        out.append(pd.DataFrame({"date": date, "basket": name, "day": days,
                                 "gross": g, "traded": x, "borrow": f}))
        log += [(date, name, days[a], days[e], e - a + 1, q, why) for a, e, q, why in tr]
    trades = pd.DataFrame(log, columns=["date", "basket", "open", "close", "days", "q", "exit"])
    return pd.concat(out, ignore_index=True), trades


def run(method, rule="gatev", allow=None, name=None):
    """Every formation date of a method; writes daily P&L per portfolio and the trades to
    results/trading/<method>/<name>, name defaulting to the rule. allow: optional dict
    (formation date, basket) -> boolean per close, for the learned filter."""
    ret, _ = data.load()
    oc = pd.read_parquet(DATA / "open_close.parquet")
    B, Wt = baskets.load(method)
    daily, trades = [], []
    for date, b in B.groupby("date"):
        d, t = cohort(ret, oc, date, b, Wt[Wt.date == date], rule, allow)
        daily.append(d)
        trades.append(t)
    daily, trades = pd.concat(daily, ignore_index=True), pd.concat(trades, ignore_index=True)
    out = RESULTS / "trading" / method / (name or rule)
    out.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out / "daily.parquet", index=False)
    trades.to_parquet(out / "trades.parquet", index=False)
    return daily, trades


def strategy(daily, fee=FEE):
    """Daily strategy return: each cohort's P&L over its portfolios (committed capital, Gatev et
    al. 2006), averaged over the cohorts trading that day; gross, net and dollars traded."""
    n = daily.groupby("date").basket.transform("nunique")
    daily = daily.assign(net=daily.gross - fee * daily.traded - daily.borrow)
    per = daily[["gross", "net", "traded", "borrow"]].div(n, axis=0)
    per[["date", "day"]] = daily[["date", "day"]]
    return per.groupby(["day", "date"]).sum().groupby("day").mean()
