"""The test of the formed portfolios against random portfolios: M_d by date, m with Newey-West
standard errors, and the per-date difference of M_d between the network and each comparison, tested
against zero or, where it differs from zero, against the mean over the panels without relations."""

import numpy as np
import pandas as pd

from common import baskets, data
from common.measures import nw
from config import NULL_T, NW_LAGS, RESULTS, TEST_SEED, Z_BINS
from evaluation import draws

PAIRS = ("distance", "edges", "edges_weight")    # methods whose portfolios are pairs (no focal stock)
BENCHES = ("main", "robust")


def legs(weights, ids):
    """Formed portfolios of one date as rows on the universe `ids`, in basket order."""
    W = weights.pivot_table(index="basket", columns="id", values="w", fill_value=0.0)
    return W.reindex(columns=ids, fill_value=0.0).to_numpy(), W.index.to_numpy()


def evaluate(method, bench):
    """Formed and random first-order autocorrelation of every portfolio of a method at every date."""
    ret, member = data.load()
    B, Wt = baskets.load(method)
    kind = "pair" if method in PAIRS else "row"
    out = []
    for date, b in B.groupby("date"):
        win = data.window(ret, member, date, int(b["T"].iloc[0]))
        ids = win.columns
        L, names = legs(Wt[Wt.date == date], ids)
        decile = None
        if bench == "robust":
            decile = pd.qcut(data.month(ret, date)[ids], Z_BINS, labels=False).to_numpy()
        rng = np.random.default_rng([TEST_SEED, BENCHES.index(bench), date.toordinal()])
        R = data.ahead(ret, date)[ids].to_numpy()
        res = draws.benchmark(win.to_numpy().cumsum(0), R, L, kind, bench, decile, rng)
        out.append(res.assign(date=date, basket=names))
    port = pd.concat(out, ignore_index=True)
    dates = port.dropna(subset=["a", "a_random"]).groupby("date").agg(   # same portfolios
        formed=("a", "mean"), random=("a_random", "mean"), slower=("slower", "mean"), matched=("a", "size"))
    dates["M"] = dates["random"] - dates["formed"]
    path = RESULTS / "evaluation" / method / bench
    path.mkdir(parents=True, exist_ok=True)
    port.to_parquet(path / "portfolios.parquet", index=False)
    dates.reset_index().to_parquet(path / "dates.parquet", index=False)
    return dates


def null(method, bench, col="M"):
    """`col` of a method over the panels without relations, by seed; None if the method was not simulated."""
    if (method, bench, col) == ("network", "main", "M"):                # every panel
        return pd.read_parquet(RESULTS / "simulation" / "size.parquet").set_index("seed").M
    x = pd.read_parquet(RESULTS / "simulation" / "methods.parquet")
    x = x[(x.method == method) & (x.bench == bench)].set_index("seed")[col]
    return x if len(x) else None


def against(x, x0):
    """Mean of x over the formation dates, tested against zero (t_zero), against its mean M0 over the
    panels x0 (t_null), and by the rule of the report (t): against M0 only where M0 differs from zero,
    with the standard error of M0 across the independent panels."""
    r = nw(x, NW_LAGS)
    r["t_zero"] = r["t"]
    if x0 is None:
        return r
    m0, se0 = x0.mean(), x0.std(ddof=1) / np.sqrt(len(x0))
    r |= {"panels": len(x0), "M0": m0, "M0_t": m0 / se0,
          "t_null": (r["mean"] - m0) / np.hypot(r["se"], se0)}
    if abs(r["M0_t"]) > NULL_T:
        r["t"] = r["t_null"]
    return r


def tables(methods, base="network"):
    """m of each evaluated method and benchmark, and D = mean of D_d = M_d(base) - M_d(other), each with its
    test."""
    rows, comp = [], []
    for bench in BENCHES:
        files = {m: RESULTS / "evaluation" / m / bench / "dates.parquet" for m in methods}
        D = {m: pd.read_parquet(f).set_index("date") for m, f in files.items() if f.exists()}
        N = {m: null(m, bench) for m in D}
        for m in D:
            rows.append({"method": m, "bench": bench, "formed": D[m].formed.mean(), "random": D[m].random.mean(),
                         **against(D[m].M, N[m])})
            if m != base:
                gap = (N[base] - N[m]).dropna() if N[m] is not None else None
                comp.append({"base": base, "other": m, "bench": bench, **against((D[base].M - D[m].M).dropna(), gap)})
    out = RESULTS / "evaluation" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "m.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "comparisons.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(comp)
