"""Returns, membership, formation dates and windows."""

import numpy as np
import pandas as pd

from config import DATA, SHARE_CLASSES, T_LONG, T_TEST

SECOND = [b for _, b in SHARE_CLASSES]


def load():
    """Daily log returns and index membership, date by id."""
    return pd.read_parquet(DATA / "ret.parquet"), pd.read_parquet(DATA / "membership.parquet") == 1


def dates(index):
    """Formation dates: the last trading day of each month with T_LONG returns up to it and a full
    trading period after."""
    k = pd.Series(np.arange(len(index)), index=index)
    k = k.groupby(index.to_period("M")).nth(-1)
    return k.index[(k + 1 >= T_LONG) & (k + T_TEST < len(index))]


def window(ret, member, date, T):
    """Formation returns of the members at `date` with a return on each of the T days up to it,
    one share class per company."""
    k = ret.index.get_loc(date)
    form = ret.iloc[k + 1 - T:k + 1]
    keep = member.loc[date] & form.notna().all() & ~form.columns.isin(SECOND)
    return form.loc[:, keep]


def month(ret, date):
    """Log return of each stock over the calendar month ending at `date` (missing if a day lacks
    a return): the prior-month return on which Gatev et al. (2006) match random stocks."""
    k = ret.index.get_loc(date)
    days = ret.index[:k + 1]
    first = days[days.to_period("M") == date.to_period("M")][0]
    return ret.loc[first:date].sum(min_count=1).where(ret.loc[first:date].notna().all())


def ahead(ret, date):
    """Returns over the trading period after `date`."""
    k = ret.index.get_loc(date)
    return ret.iloc[k + 1:k + 1 + T_TEST]
