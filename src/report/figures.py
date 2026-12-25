"""Figures of the report, drawn from the result files (no fit is rerun).

Figure 1, latex/graph.pdf: the estimated graph on one formation date and its top network portfolio, where
pi_ij = w_ij / d_i is read back from the stored weights, omega_ij = -pi_ij / 2 for each neighbor j.
Figure 2, latex/results.pdf: M_d of the network portfolios, and its difference D from each method.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from common import baskets
from config import GRAPH_DATE, LAYOUT_SEED, NEIGHBORS, RESULTS, ROOT
from evaluation import test

OUT = ROOT / "latex"
ORANGE, BLUE, GRAY = "#d9711c", "#2f6db5", "#9a9a9a"
BINS = np.arange(-14, 22.1, 3)       # bins of M_d, in units of 0.001
LABELS = {"edges": "Graph edges", "distance": "Distance pairs",
          **{f"correlation{k}": f"Correlation portfolios,\n{k} stocks" for k in NEIGHBORS}}
STYLE = {"font.size": 7, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42}


def whole(ax, G, focal):
    """Panel (a): every stock and edge; node area proportional to the total edge weight d_i, edge
    opacity rising with w_ij, the focal stocks of the top portfolios in orange."""
    pos = nx.spring_layout(G, seed=LAYOUT_SEED, k=0.09, iterations=200)
    xy = np.array(list(pos.values()))
    pos = dict(zip(pos, xy @ np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2].T))   # long axis across
    w = np.array([G[u][v]["w"] for u, v in G.edges()])
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.25,
                           edge_color=[(0.3, 0.3, 0.3, a) for a in 0.04 + 0.5 * w / w.max()])
    d = dict(G.degree(weight="w"))
    scale = 18 / max(d.values())
    for nodes, color, edge in (([n for n in G if n not in focal], GRAY, "none"), (focal, ORANGE, "white")):
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, ax=ax, node_size=[scale * d[n] for n in nodes],
                               node_color=color, edgecolors=edge, linewidths=0.4)
    ax.margins(0.02)
    ax.axis("off")


def star(ax, G, top, pi):
    """Panel (b): stock `top` against its neighbors on a circle, edge width and label pi_ij in
    percent, the edges among the neighbors in gray."""
    angle = np.pi / 2 - np.linspace(0, 2 * np.pi, len(pi), endpoint=False)
    pos = {top: np.zeros(2)} | {n: np.array([np.cos(a), np.sin(a)]) for n, a in zip(pi.index, angle)}
    H = G.subgraph(pos)
    among = [(u, v) for u, v in H.edges() if top not in (u, v)]
    nx.draw_networkx_edges(H, pos, edgelist=among, ax=ax, edge_color=GRAY, alpha=0.5, width=0.4)
    nx.draw_networkx_edges(H, pos, edgelist=[(top, n) for n in pi.index], ax=ax, edge_color=BLUE,
                           width=list(0.4 + 6 * pi))
    nx.draw_networkx_nodes(H, pos, nodelist=list(pi.index), ax=ax, node_size=28, node_color="white",
                           edgecolors=BLUE, linewidths=0.7)
    nx.draw_networkx_nodes(H, pos, nodelist=[top], ax=ax, node_size=480, node_color=ORANGE,
                           edgecolors="white")
    ax.text(0, 0, top, ha="center", va="center", fontsize=6, color="white", weight="bold")
    for n in pi.index:
        ax.text(*1.2 * pos[n], f"{n}\n{100 * pi[n]:.1f}", ha="center", va="center", fontsize=6.5,
                linespacing=0.95)
    ax.set(xlim=(-1.36, 1.36), ylim=(-1.34, 1.34), aspect="equal")
    ax.axis("off")
    return len(among)


def graph(date=pd.Timestamp(GRAPH_DATE)):
    """Draw Figure 1 for `date` to latex/graph.pdf and print the numbers quoted in its caption."""
    edges = baskets.load("network", "graph")
    edges = edges[edges.date == date]
    port, weights = (x[x.date == date] for x in baskets.load("network"))
    G = nx.Graph()
    G.add_weighted_edges_from(zip(edges.i, edges.j, edges.w), weight="w")
    order = port.sort_values("stat").basket                          # fastest formation reversion first
    focal = [weights[(weights.basket == b) & (weights.w > 0)].id.iloc[0] for b in order]
    legs = weights[weights.basket == order.iloc[0]]
    pi = (-2 * legs[legs.w < 0].set_index("id").w).sort_values(ascending=False)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.75), width_ratios=[1.36, 1])
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.02)
        whole(ax[0], G, focal)
        among = star(ax[1], G, focal[0], pi)
        for a, letter in zip(ax, "ab"):
            a.text(0, 0.99, f"({letter})", transform=a.transAxes, fontsize=9, va="top")
        OUT.mkdir(exist_ok=True)
        fig.savefig(OUT / "graph.pdf", bbox_inches="tight")
        plt.close(fig)
    nums = {"figure_date": f"{date:%d %B %Y}", "figure_stocks": G.number_of_nodes(),
            "figure_edges": G.number_of_edges(), "figure_top": focal[0], "figure_neighbors": len(pi),
            "figure_edges_among_neighbors": among}
    print("\n% Figure 1, latex/graph.pdf")
    for k, v in nums.items():
        print(f"{k}: {v}")
    return nums


def distribution(ax):
    """Panel (a): M_d of the network portfolios over the formation dates and over the panels without
    relations, with lines at the means."""
    x = 1e3 * pd.read_parquet(RESULTS / "evaluation" / "network" / "main" / "dates.parquet").M
    x0 = 1e3 * test.null("network", "main")
    share = lambda v: np.full(len(v), 100 / len(v))
    ax.hist(x0, bins=BINS, weights=share(x0), color="#d9d9d9", label="Simulated panels")
    ax.hist(x, bins=BINS, weights=share(x), histtype="step", color=BLUE, lw=1.6, label="Formation dates")
    ax.axvline(x0.mean(), color="#767676", ls=(0, (4, 2)), lw=1.2)
    ax.axvline(x.mean(), color=BLUE, lw=1.2)
    ax.set(xlabel=r"$M_d$ of the network portfolios ($\times 10^{-3}$)", ylabel="Share (%)", ylim=(0, 28),
           xlim=(-15, 23))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, handlelength=1.3, columnspacing=1.2)


def differences(ax):
    """Panel (b): D of each method with 95% confidence intervals in both tests, and its mean over the panels
    in the main test."""
    c = pd.read_csv(RESULTS / "evaluation" / "tables" / "comparisons.csv").set_index(["other", "bench"])
    for k, name in enumerate(LABELS):
        a, b = c.loc[(name, "main")], c.loc[(name, "robust")]
        first = k == 0
        ax.errorbar(1e3 * a["mean"], k - 0.14, xerr=1960 * a.se, fmt="o", ms=5, color=BLUE, lw=1.3, capsize=2,
                    label="Main test" if first else None)
        ax.errorbar(1e3 * b["mean"], k + 0.17, xerr=1960 * b.se, fmt="s", ms=4.5, mfc="white", color=ORANGE,
                    lw=1.1, capsize=2, label="Robustness test" if first else None)
        ax.plot(1e3 * a.M0, k - 0.14, marker="|", ms=11, mew=1.8, color="#333333", ls="none", zorder=5,
                label="Simulated panels" if first else None)
    ax.axvline(0, color="#767676", lw=0.8, zorder=0)
    ax.set(yticks=range(len(LABELS)), yticklabels=list(LABELS.values()), ylim=(4.55, -0.55), xlim=(-4, 6),
           xticks=range(-4, 7, 2), xlabel=r"$D$, network minus method ($\times 10^{-3}$)")
    ax.tick_params(axis="y", length=0)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(v) for v in ("Main test", "Robustness test", "Simulated panels")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(0.28, -0.25),
              ncols=3, handlelength=1.3, columnspacing=1, handletextpad=0.5)


def results():
    """Draw Figure 2 to latex/results.pdf."""
    style = STYLE | {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.45), width_ratios=[1, 1.12])
        fig.subplots_adjust(left=0.075, right=0.99, top=0.98, bottom=0.29, wspace=0.62)
        distribution(ax[0])
        differences(ax[1])
        for a, letter, x in zip(ax, "ab", (-0.175, -0.56)):
            a.text(x, 0.995, f"({letter})", transform=a.transAxes, fontsize=9, va="top")
        fig.savefig(OUT / "results.pdf", bbox_inches="tight")
        plt.close(fig)
