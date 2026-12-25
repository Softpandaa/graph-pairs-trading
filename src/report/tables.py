"""The numbers of the report, printed from the result files (no fit is rerun): the rows of its tables,
which are typed in it, and the numbers quoted in its text.

The half-life of mean reversion of a mean first-order autocorrelation a is ln 0.5 / ln a days.
"""

import numpy as np
import pandas as pd

from common.measures import nw
from config import LEARN_START, NW_LAGS, RESULTS
from evaluation import test
from trading import summary

METHODS = {"network": "Network portfolios", "edges": "Graph edges", "distance": "Distance pairs",
           "correlation10": "Correlation portfolios, 10 stocks", "correlation20": "Correlation portfolios, 20 stocks",
           "correlation50": "Correlation portfolios, 50 stocks"}


def half_life(a):
    return np.log(0.5) / np.log(a)


def stars(t):
    """Significance at the 1%, 5% and 10% levels (two-sided, normal critical values)."""
    s = "***" if abs(t) >= 2.576 else "**" if abs(t) >= 1.960 else "*" if abs(t) >= 1.645 else ""
    return rf"\rlap{{$^{{{s}}}$}}" if s else ""


def num(x, d, t=0.0):
    """A number with d decimals and its stars, minus sign and stars outside the width of the column."""
    return (r"\llap{$-$}" if round(x, d) < 0 else "") + f"{abs(x):.{d}f}" + stars(t)


def row(cells):
    return " & ".join(cells) + r" \\"


def read(method, bench, name):
    return pd.read_parquet(RESULTS / "evaluation" / method / bench / f"{name}.parquet")


def persistence(m):
    """Table 1: half-lives, m and M_0 of each method in the main test, and m in the robustness test."""
    rows = []
    for name, label in METHODS.items():
        a, b = m.loc[(name, "main")], m.loc[(name, "robust")]
        rows.append(row([label, num(half_life(a.formed), 1), num(half_life(a.random), 1),
                         num(1e3 * a["mean"], 1, a.t), num(1e3 * a.M0, 1), num(1e3 * b["mean"], 1, b.t)]))
    return rows


def returns(s):
    """Table 2: trades that converge, returns before and after costs, and the fee per side at which the
    mean return after costs is zero (left out where the return after the borrowing fee is negative)."""
    return [row([label, num(100 * r.converged, 1), num(100 * r.gross, 2, r.t_gross), num(100 * r.net, 2, r.t_net),
                 "--" if name == "network" else num(100 * r.gap, 2, r.t_gap),
                 num(r.breakeven_bps, 1) if r.breakeven_bps > 0 else "--"])
            for name, label in METHODS.items() for r in [s.loc[name]]]


def tests(m, c):
    """m and D of every method and benchmark: mean, t-statistic of the report's rule, and M_0."""
    out = {}
    for tag, table in (("m", m), ("D", c)):
        for (name, bench), r in table.iterrows():
            out[f"{tag}_{name}_{bench}"] = (f"{1e3 * r['mean']:.2f}e-3 (t {r.t:.2f}); t against zero {r.t_zero:.2f}"
                + (f"; M_0 {1e3 * r.M0:.2f}e-3 (t {r.M0_t:.2f}, {r.panels:.0f} panels), t against M_0 {r.t_null:.2f}"
                   if pd.notna(r.M0) else ""))
    return out


def sample():
    """The network portfolios in the main test, by date and against the panels."""
    port, dates = read("network", "main", "portfolios"), read("network", "main", "dates")
    M, slower = dates.M, test.against(dates.slower, test.null("network", "main", "slower"))
    lone = nw((read("edges_weight", "main", "dates").M - read("edges", "main", "dates").M), NW_LAGS)
    lone_robust = nw((read("edges_weight", "robust", "dates").M - read("edges", "robust", "dates").M), NW_LAGS)
    return {"network_formed": len(port), "network_no_return": int((~port.complete).sum()),
            "network_unmatched": int((port.complete & port.a_random.isna()).sum()),
            "network_in_test": int(port.a_random.notna().sum()), "Md_positive_share": (M > 0).mean(),
            "slower_share_dates": slower["mean"], "slower_share_panels": slower["M0"],
            "slower_t": slower["t_null"], "slower_panels": slower["panels"],
            "edges_weight_minus_edges_main_t": lone["t"], "edges_weight_minus_edges_robust_t": lone_robust["t"]}


def graph():
    """The estimated graphs on the data and on the panels without relations."""
    info = pd.read_parquet(RESULTS / "formation" / "network" / "info.parquet")
    size = pd.read_parquet(RESULTS / "simulation" / "size.parquet")
    net = pd.read_parquet(RESULTS / "formation" / "network" / "baskets.parquet")
    share = lambda f: 100 * f.positive / (f.n * (f.n - 1) / 2)
    connected = lambda f: (f.components == 1) & (f.isolated == 0)
    return {"dates": len(info), "dates_connected": int(connected(info).sum()),
            "density_data": share(info).median(), "density_null": share(size).median(),
            "panels": len(size), "panels_connected": int(connected(size).sum()),
            "network_stocks_median": net.k.median(),
            "half_life_panels": half_life(size.formed.mean()),
            "half_life_panels_random": half_life(size["random"].mean())}


def trading():
    """Return of the network portfolios after costs from LEARN_START on, without and with the learned filter."""
    return {f"network_net_{rule}_from_{LEARN_START}": summary.row("network", rule, f"{LEARN_START}-01-01").net
            for rule in ("gatev", "logit", "mlp")}


def build():
    """Print the table rows and the numbers quoted in the text."""
    out = RESULTS / "evaluation" / "tables"
    m = pd.read_csv(out / "m.csv").set_index(["method", "bench"])
    c = pd.read_csv(out / "comparisons.csv").set_index(["other", "bench"])
    s = summary.table(METHODS)
    for name, rows in {"Table 1, mean reversion": persistence(m), "Table 2, trading": returns(s)}.items():
        print(f"\n% {name}")
        print("\n".join(rows))
    w = m.loc[("edges_weight", "main")]
    n = {"half_life_edges_weight": half_life(w.formed), "half_life_edges_weight_random": half_life(w.random)}
    n |= graph() | sample() | tests(m, c) | trading()
    print("\n% Numbers quoted in the text")
    for k, v in n.items():
        print(f"{k}: {v:.6g}" if isinstance(v, float) else f"{k}: {v}")
    return n
