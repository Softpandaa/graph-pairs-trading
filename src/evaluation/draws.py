"""Random portfolios for the formed portfolios of one method and date: same universe and weights;
formed and random portfolios hold only stocks with a return on every trading-period day; kept only
in the formed portfolio's decile of the starting deviation z, with deciles over the first DRAW_BATCH
candidates of every formed portfolio of the method at d."""

import numpy as np
import pandas as pd

from common import baskets
from common.measures import lag1
from config import DRAW_BATCH, DRAW_ROUNDS, DRAWS, T_TEST, Z_BINS


def start(Y, W):
    """Formation mean relative to the formation date (c) and starting deviation z = |u_d| /
    (sd of the daily changes * sqrt(T_TEST)) of portfolios W (rows) on formation log prices Y
    (rows days, cumulated from the first return)."""
    s = Y @ W.T
    c = s.mean(0) - s[-1]
    ds = np.diff(np.vstack([np.zeros(s.shape[1]), s]), axis=0)
    return c, np.abs(c) / (ds.std(0, ddof=1) * np.sqrt(T_TEST))


def keep(legs, f, size, rng, full):
    """`size` random portfolios that keep stock f and its weight and put the other weights of
    `legs` on distinct random stocks other than f, drawn from the stocks with full returns."""
    n = len(legs)
    others = np.flatnonzero(legs != 0)
    others = others[others != f]
    pool = np.flatnonzero(full)
    pool = pool[pool != f]
    pick = np.argsort(rng.random((size, len(pool))), axis=1)[:, :len(others)]
    W = np.zeros((size, n))
    W[:, f] = legs[f]
    W[np.arange(size)[:, None], pool[pick]] = legs[others]
    return W


def replace(legs, decile, size, rng, full):
    """`size` random portfolios that put each weight of `legs` on a distinct random stock with full
    returns from the same prior-month return decile as the stock it replaces (Gatev et al. 2006)."""
    n = len(legs)
    W = np.zeros((size, n))
    for g in np.unique(decile[legs != 0]):
        mine = np.flatnonzero((legs != 0) & (decile == g))
        pool = np.flatnonzero((decile == g) & full)
        pick = np.argsort(rng.random((size, len(pool))), axis=1)[:, :len(mine)]
        W[np.arange(size)[:, None], pool[pick]] = legs[mine]
    return W


def candidates(legs, kind, bench, decile, rng, full):
    """One round of candidates for one formed portfolio, with the quota group of each: rows keep
    their focal stock (main), pairs keep each stock in half of the draws (main), and every stock is
    replaced in the robustness benchmark."""
    if bench == "robust":
        return replace(legs, decile, DRAW_BATCH, rng, full), np.zeros(DRAW_BATCH, int)
    if kind == "row":
        return keep(legs, int(np.argmax(legs)), DRAW_BATCH, rng, full), np.zeros(DRAW_BATCH, int)
    i, j = np.flatnonzero(legs)
    half = DRAW_BATCH // 2
    W = np.vstack([keep(legs, i, half, rng, full), keep(legs, j, half, rng, full)])
    return W, np.repeat([0, 1], half)


def benchmark(Y, R, legs, kind, bench, decile, rng):
    """First-order autocorrelation of each formed portfolio (a), the mean over its random portfolios
    (a_random) and the share of them with a larger one (slower).
    Y: formation log prices of the universe (rows days); R: trading-period returns (rows days);
    legs: formed portfolios (rows) on the universe; kind 'row' or 'pair'; bench 'main' or 'robust';
    decile: prior-month return decile of each stock (robustness only). A formed portfolio with a stock
    lacking a return on any trading-period day is not evaluated (a = NaN, complete False)."""
    c0, z0 = start(Y, legs)
    full = np.isfinite(R).all(0)
    complete = [bool(full[legs[p] != 0].all()) for p in range(len(legs))]
    quota = {0: DRAWS} if (kind == "row" or bench == "robust") else {0: DRAWS // 2, 1: DRAWS // 2}
    first = {p: candidates(legs[p], kind, bench, decile, rng, full) for p in range(len(legs)) if complete[p]}
    zs = {p: start(Y, W)[1] for p, (W, _) in first.items()}
    if not zs:
        return pd.DataFrame({"a": np.nan, "a_random": np.nan, "slower": np.nan, "draws": 0, "z": z0, "bin": -1,
                             "complete": False})
    edges = np.quantile(np.concatenate(list(zs.values())), np.linspace(0, 1, Z_BINS + 1)[1:-1])
    out = []
    for p in range(len(legs)):
        if not complete[p]:
            out.append({"a": np.nan, "a_random": np.nan, "slower": np.nan, "draws": 0, "z": z0[p], "bin": -1,
                        "complete": False})
            continue
        b0 = np.digitize(z0[p], edges)
        (W, grp), z = first[p], zs[p]
        kept = {g: [] for g in quota}
        for r in range(DRAW_ROUNDS):
            if r:
                W, grp = candidates(legs[p], kind, bench, decile, rng, full)
                z = start(Y, W)[1]
            ok = np.digitize(z, edges) == b0
            for g in quota:
                need = quota[g] - sum(len(x) for x in kept[g])
                if need > 0:
                    kept[g].append(W[ok & (grp == g)][:need])
            if all(sum(len(x) for x in kept[g]) >= quota[g] for g in quota):
                break
        Wr = np.vstack([x for g in quota for x in kept[g]] + [np.zeros((0, len(legs[p])))])
        a = lag1(baskets.spread(R, legs[p:p + 1]) - c0[p])[0]
        ar = lag1(baskets.spread(R, Wr) - start(Y, Wr)[0]) if len(Wr) else np.array([np.nan])
        out.append({"a": a, "a_random": np.nanmean(ar), "slower": np.mean(ar > a) if len(Wr) else np.nan,
                    "draws": len(Wr), "z": z0[p], "bin": int(b0), "complete": True})
    return pd.DataFrame(out)
