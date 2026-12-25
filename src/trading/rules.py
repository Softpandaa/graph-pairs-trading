"""Trading rules: the position wanted after each close."""

import numpy as np

from config import OPEN_Z


def gatev(z, open_z=OPEN_Z, allow=None):
    """Gatev et al. (2006): open against the divergence when |z| > open_z, close when z crosses 0.
    z: z-scores at the formation date and each trading-period close; returns q after each close.
    allow: optional boolean per close; a position opens only where it is True (learned filter)."""
    q = np.zeros(len(z))
    pos = 0.0
    for t, x in enumerate(z):
        if pos and x * pos >= 0:                # crossed the formation mean: converged
            pos = 0.0
        if not pos and abs(x) > open_z and (allow is None or allow[t]):   # diverged: bet on reversion
            pos = -np.sign(x)
        q[t] = pos
    return q


RULES = {"gatev": gatev}
