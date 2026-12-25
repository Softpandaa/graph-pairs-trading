"""Dollars traded and borrowing fees."""

import numpy as np

from config import BORROW, DAYS_YEAR


def trade(dq, w):
    """Dollars traded when the position changes by dq (e.g. 0 -> 1, 1 -> 0, 1 -> -1)."""
    return abs(dq) * np.abs(w).sum()


def rebalance(q, w, R):
    """Dollars traded at the close to restore constant dollar weights after each leg moved by R."""
    return abs(q) * np.abs(w * R).sum()


def borrow(q, w):
    """One day's borrow fee on the short legs of position q."""
    return BORROW / DAYS_YEAR * np.maximum(-q * w, 0).sum()
