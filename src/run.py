"""Stages of the analysis: python src/run.py <stage> [names].

The outputs of the first four stages are stored in results/, and report reproduces the tables, figures and
quoted numbers of the report from them. The first four stages need the stock returns and opening prices,
data/ret.parquet and data/open_close.parquet.

formation [methods]        portfolios of each method at every formation date
simulation [reps first step]   every method on panels without relations, resumed when rerun (before the evaluation)
evaluation [methods]       formed against random portfolios, both benchmarks
trading                    the rule of Gatev et al. (2006) on the portfolios of each method, and the learned filter
report                     tests, table rows, quoted numbers and figures (latex/graph.pdf, latex/results.pdf),
                           from the results
"""

import sys
from functools import partial

import pandas as pd

from common import baskets, data
from config import DISTANCE_T, NEIGHBORS, RESULTS, SIM_ALL, SIM_REPS, T_LONG, TOPS
from formation import correlation, distance, edges, network

METHODS = {                                                                   # form, formation period
    "distance": (distance.form, DISTANCE_T), "network": (network.form, T_LONG),
    **{f"network{n}": (partial(network.regroup, top=n), T_LONG) for n in TOPS},
    "edges": (edges.form, T_LONG), "edges_weight": (edges.heaviest, T_LONG),
    **{f"correlation{k}": (partial(correlation.form, k=k), T_LONG) for k in NEIGHBORS}}
STORED = ("edges", "edges_weight", *(f"network{n}" for n in TOPS))            # formed from the network's graph
TRADED = ("network", "edges", "distance", *(f"correlation{k}" for k in NEIGHBORS))
TABLES = ("baskets", "weights", "info", "graph")


def formation(*names):
    """Portfolios of every method at every formation date; the STORED methods reuse the network's fit."""
    ret, member = data.load()
    for name in names or METHODS:
        form, T = METHODS[name]
        graph = baskets.load("network", "graph").groupby("date") if name in STORED else None
        parts = []
        for date in data.dates(ret.index):
            tag = {"method": name, "date": date, "T": T}
            win = data.window(ret, member, date, T)
            out = form(win, graph.get_group(date)) if name in STORED else form(win)
            parts.append([x.assign(**tag) for x in out])
            print(name, date.date(), flush=True)
        baskets.save(name, **{k: pd.concat(x, ignore_index=True) for k, x in zip(TABLES, zip(*parts))})


def simulation(reps=SIM_REPS, first=0, step=1):
    """Panels without relations; panels already done are skipped, and first/step split them across terminals."""
    from simulation import study
    study.run(int(reps), int(first), int(step))


def evaluation(*names):
    """Both benchmarks for each method; only after the simulation."""
    from evaluation import test
    for name, n in (("size", SIM_REPS), ("methods", SIM_ALL)):
        f = RESULTS / "simulation" / f"{name}.parquet"
        if not f.exists() or pd.read_parquet(f).seed.nunique() < n:
            raise SystemExit("Run all panels first: python src/run.py simulation")
    for name in names or METHODS:
        for bench in test.BENCHES:
            test.evaluate(name, bench)
            print(name, bench, flush=True)


def trading():
    """Daily portfolio returns and trades to results/trading/: every method under the rule, then the network
    portfolios under the rule with the learned filter."""
    from trading import backtest, learned
    for name in TRADED:
        backtest.run(name)
        print(name, flush=True)
    learned.run()


def report():
    """Test every method, print the table rows and the quoted numbers of the report, and draw its
    figures, from the results of the stages above."""
    from evaluation import test
    from report import figures, tables
    test.tables(METHODS)
    tables.build()
    figures.graph()
    figures.results()


if __name__ == "__main__":
    {"formation": formation, "simulation": simulation, "evaluation": evaluation,
     "trading": trading, "report": report}[sys.argv[1]](*sys.argv[2:])
