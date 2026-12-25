"""Error-correction graph: nonnegative least squares of a graph-Laplacian matrix in daily log prices."""

import numpy as np
import pandas as pd

from common import baskets
from config import FIT_ITER, FIT_TOL, TOP


def lap(w, n):
    """Laplacian sum_{i<j} w_ij (e_i - e_j)(e_i - e_j)' of weights in upper-triangle order."""
    i, j = np.triu_indices(n, 1)
    L = np.zeros((n, n))
    L[i, j] = L[j, i] = -w
    L[np.diag_indices(n)] = -L.sum(1)
    return L


def adj(G):
    """Adjoint of `lap`: <lap(w), G> = <w, adj(G)>."""
    i, j = np.triu_indices(len(G), 1)
    return G[i, i] + G[j, j] - G[i, j] - G[j, i]


def moments(P):
    """Price changes and lagged prices, demeaned over the formation period to free the intercept."""
    Y, X = np.diff(P, axis=0), P[:-1]
    return Y - Y.mean(0), X - X.mean(0)


def grad(S, C, w):
    """Gradient in w of 1/2 sum_t |Y_t + L(w) X_t|^2, with S = X'X and C = X'Y."""
    return adj(C + S @ lap(w, len(S)))


def fista(S, C):
    """FISTA from zero (Beck and Teboulle 2009) with the stop rule of the R packages
    sparseGraph and fingraph: relative change of the Laplacian below FIT_TOL."""
    n = len(S)
    v, lip = np.ones(n * (n - 1) // 2), 0.0
    for _ in range(500):                                # power iteration, largest eigenvalue
        u = adj(S @ lap(v, n))
        lip, last = u @ v / (v @ v), lip
        v = u / np.linalg.norm(u)
        if abs(lip - last) <= 1e-6 * lip:
            break
    lip *= 1.01                                         # margin: power estimates are from below
    w = zw = np.zeros(len(v))
    t, ok = 1.0, False
    for k in range(FIT_ITER):
        new = np.maximum(zw - grad(S, C, zw) / lip, 0)
        if k and np.linalg.norm(lap(new - w, n)) <= FIT_TOL * np.linalg.norm(lap(w, n)):
            ok, w = True, new
            break
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        zw, w, t = new + (t - 1) / t_new * (new - w), new, t_new
    return w, ok


def fit(P):
    """Weights w >= 0 minimizing 1/2 sum_t |dY_t + L(w) X_{t-1}|^2 over the formation period
    (P: log prices, rows days); returns w, the stop flag and the relative KKT gap."""
    Y, X = moments(P)
    S, C = X.T @ X, X.T @ Y
    g0 = grad(S, C, np.zeros(len(S) * (len(S) - 1) // 2))
    w, ok = fista(S, C)
    g = grad(S, C, w)
    gap = np.r_[np.abs(g[w > 0]), np.maximum(-g[w == 0], 0)]
    top = np.abs(g0).max()
    return w, ok, gap.max() / top if top > 0 else 0.0


def parts(w, n):
    """Component label of each stock in the graph of positive weights."""
    i, j = np.triu_indices(n, 1)
    i, j = i[w > 0], j[w > 0]
    lab = np.arange(n)
    while True:
        new = lab.copy()
        m = np.minimum(lab[i], lab[j])
        np.minimum.at(new, i, m)
        np.minimum.at(new, j, m)
        new = new[new]
        if (new == lab).all():
            return lab
        lab = new


def square(w, n):
    """Symmetric weight matrix of weights in upper-triangle order."""
    i, j = np.triu_indices(n, 1)
    W = np.zeros((n, n))
    W[i, j] = W[j, i] = w
    return W


def matrix(graph, ids):
    """Symmetric weight matrix on the stocks `ids` of a stored graph (columns i, j, w)."""
    k = {c: n for n, c in enumerate(ids)}
    i, j = graph["i"].map(k).to_numpy(), graph["j"].map(k).to_numpy()
    W = np.zeros((len(k), len(k)))
    W[i, j] = W[j, i] = graph["w"].to_numpy()
    return W


def regroup(ret, graph, top=TOP):
    """The `top` network portfolios of a stored graph (no fit is rerun)."""
    return baskets.rows(ret, matrix(graph, ret.columns), top)


def form(ret):
    """The TOP portfolios of one stock against its graph neighbors (baskets.rows), a one-row
    table of fit diagnostics, and the positive edge weights (reused by the graph edges)."""
    n = ret.shape[1]
    P = np.vstack([np.zeros(n), ret.to_numpy().cumsum(0)])
    w, ok, gap = fit(P)
    W = square(w, n)
    b, wt = baskets.rows(ret, W, TOP)
    lab = parts(w, n)
    size = np.bincount(lab, minlength=n)[lab]
    deg = (W > 0).sum(1)
    info = pd.DataFrame({"n": [n], "ok": [ok], "gap": [gap], "positive": [int((w > 0).sum())],
                         "isolated": [int((deg == 0).sum())],
                         "components": [len(np.unique(lab[size > 1]))]})
    i, j = np.triu_indices(n, 1)
    k = w > 0
    graph = pd.DataFrame({"i": ret.columns[i[k]], "j": ret.columns[j[k]], "w": w[k]})
    return b, wt, info, graph
