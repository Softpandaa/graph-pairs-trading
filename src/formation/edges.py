"""Graph edges: the positive edges of the network's estimated graph, as pairs, ranked by their
formation-period autocorrelation (form) or by their weight (heaviest)."""

import numpy as np

from common.measures import within
from config import TOP
from formation.distance import pairs

CHUNK = 5_000                       # edges per block when computing the ranking statistic


def form(ret, graph):
    """The TOP positive edges (i, j) of the same estimated graph, as pairs (e_i - e_j) / 2, ranked by
    their formation-period first-order autocorrelation around the formation mean (as the network
    portfolios); `graph` holds the positive weights of the formation date."""
    col = {c: k for k, c in enumerate(ret.columns)}
    i = graph["i"].map(col).to_numpy()
    j = graph["j"].map(col).to_numpy()
    y = ret.to_numpy().cumsum(0)
    stat = np.concatenate([within((y[:, i[a:a + CHUNK]] - y[:, j[a:a + CHUNK]]) / 2)
                           for a in range(0, len(i), CHUNK)])
    top = np.argsort(stat)[:TOP]
    b, w = pairs(ret, i[top], j[top])
    return b.assign(stat=stat[top]), w


def heaviest(ret, graph):
    """The TOP edges with the largest weights, as pairs (e_i - e_j) / 2."""
    col = {c: k for k, c in enumerate(ret.columns)}
    top = graph.nlargest(TOP, "w")
    b, w = pairs(ret, top["i"].map(col).to_numpy(), top["j"].map(col).to_numpy())
    return b.assign(stat=top["w"].to_numpy()), w
