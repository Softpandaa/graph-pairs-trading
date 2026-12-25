"""The formation methods on panels without relations, one formation date per panel."""

import numpy as np
import pandas as pd

from common import data, null
from config import (BURN_IN, DISTANCE_T, MONTH, NEIGHBORS, RESULTS, SIM_ALL, SIM_N, SIM_REPS, SIZE_SEED,
                    STREAM, T_LONG, T_TEST, Z_BINS)
from evaluation import draws, test
from formation import correlation, distance, edges, network

OUT = RESULTS / "simulation"
NO_GRAPH = (("distance", "main"), ("correlation20", "main"))    # on all panels: they need no graph


def panel(ret, member, seed):
    """Formation and trading returns of one panel without relations (T_LONG + T_TEST days): SIM_N
    stocks of a source window drawn at random, with the window's volatility and reversal."""
    rng = np.random.default_rng(seed)
    T = T_LONG + T_TEST
    dates = data.dates(ret.index)
    dates = dates[ret.index.get_indexer(dates) + 1 >= T]     # source windows with T days of history
    form = data.window(ret, member, dates[rng.integers(len(dates))], T)
    form = form.iloc[:, np.sort(rng.choice(form.shape[1], SIM_N, replace=False))]
    r = pd.DataFrame(null.panel(form, rng, BURN_IN + T)[BURN_IN:], columns=range(SIM_N))
    return r.iloc[:T_LONG], r.iloc[T_LONG:].to_numpy()


def store(x, f):
    """Write one table; a stopped run never leaves a partial file."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    x.to_parquet(tmp, index=False)
    tmp.replace(f)


def measure(win, R, weights, k, method, bench):
    """M of the portfolios of one method on panel k against their random portfolios."""
    L, _ = test.legs(weights, win.columns)
    decile = None
    if bench == "robust":
        decile = pd.qcut(win.iloc[-MONTH:].sum(), Z_BINS, labels=False).to_numpy()
    res = draws.benchmark(win.to_numpy().cumsum(0), R, L, "pair" if method in test.PAIRS else "row", bench,
                          decile, np.random.default_rng([SIZE_SEED + k, STREAM[method, bench]]))
    res = res.dropna(subset=["a", "a_random"])          # formed and random over the same portfolios
    return {"seed": k, "method": method, "bench": bench, "formed": res.a.mean(), "random": res.a_random.mean(),
            "M": res.a_random.mean() - res.a.mean(), "slower": res.slower.mean(), "matched": len(res)}


def size(win, R, fit, k):
    """M of the network portfolios on panel k and the diagnostics of the fit."""
    res = measure(win, R, fit[1], k, "network", "main")
    return pd.DataFrame({c: [res[c]] for c in ("seed", "formed", "random", "M", "matched")}
                        | fit[2].to_dict("list"))


def methods(win, R, fit, k):
    """M of every method and benchmark in STREAM on the first SIM_ALL panels, and of those in NO_GRAPH on
    the others."""
    short = win.iloc[-DISTANCE_T:].reset_index(drop=True)
    formed = {"distance": (short, distance.form(short)[1])}
    for n in NEIGHBORS if k < SIM_ALL else (20,):
        formed[f"correlation{n}"] = win, correlation.form(win, n)[1]
    if k < SIM_ALL:
        formed |= {"network": (win, fit[1]), "edges": (win, edges.form(win, fit[3])[1]),
                   "edges_weight": (win, edges.heaviest(win, fit[3])[1])}
    x = pd.DataFrame([measure(formed[m][0], R, formed[m][1], k, m, b)
                      for m, b in (STREAM if k < SIM_ALL else NO_GRAPH)])
    return x[["seed", "method", "bench", "M", "slower", "matched"]]


def run(reps=SIM_REPS, first=0, step=1):
    """Panels first, first + step, ... below reps, one file each in results/simulation/size/ (network) and
    results/simulation/methods/ (all methods); finished panels are skipped. Then every finished panel in
    size.parquet and methods.parquet."""
    ret, member = data.load()
    parts = {"size": size, "methods": methods}
    for k in range(first, reps, step):
        todo = [name for name in parts if not (OUT / name / f"{k:04d}.parquet").exists()]
        if not todo:
            continue
        win, R = panel(ret, member, SIZE_SEED + k)
        fit = network.form(win) if "size" in todo or k < SIM_ALL else None
        for name in todo:
            store(parts[name](win, R, fit, k), OUT / name / f"{k:04d}.parquet")
        print(k, flush=True)
    for name in parts:
        x = [pd.read_parquet(f) for f in sorted((OUT / name).glob("[0-9]*.parquet"))]
        store(pd.concat(x, ignore_index=True), OUT / f"{name}.parquet")
