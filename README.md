# Sparse Error-Correction Graphs for Generalized Pairs Trading

This study investigates whether the relations among stocks, learned jointly as a sparse graph from their log prices, remain mean-reverting in the subsequent period. The graph is estimated in an error-correction model of the daily log prices of the S&P 500 constituents from 2013 to 2026. Each network portfolio holds one stock against its neighbors in the graph.

## Findings

The network portfolios revert faster than portfolios that hold the same stock against random neighbors, with an estimated half-life of 37.3 against 43.7 days. The difference is significant, and it is absent in panels simulated without relations among the stocks. The network portfolios do not differ significantly from distance pairs. The evidence for an advantage over portfolios of correlated stocks depends on the number of stocks held.

Under the 2-standard-deviation rule of Gatev, Goetzmann and Rouwenhorst (2006), the network portfolios earn 0.61% a year after costs. This is the highest return of all methods, but it does not differ significantly from zero.

## Layout

```
data/      point-in-time index membership
results/   stored portfolios, tests, simulation results, trades and daily portfolio returns
src/       analysis modules, every parameter declared once in config.py
report.pdf
```

The report is distributed as a compiled PDF. Its typesetting source is not included.

## Data

Daily returns and opening prices are from Yahoo Finance, Tiingo and Quandl WIKI, from January 2013 to May 2026.

`data/membership.parquet` holds the point-in-time S&P 500 membership from [fja05680](https://github.com/fja05680/sp500) and [hanshof](https://github.com/hanshof/sp500_constituents).

`results/trading/` holds the trades of every portfolio and its daily return before costs, dollars traded and borrowing fee, from which the returns after costs are computed.

## Reproducing

Python 3.13.

```
pip install -r requirements.txt
python src/run.py report
```

This tests every method, prints the tables and the numbers quoted in the report, and draws its two figures, all from the stored `results/`.

The stages `formation`, `simulation`, `evaluation` and `trading` of `src/run.py` rebuild `results/`, in this order. They require two further tables in the layout of `data/membership.parquet`: `data/ret.parquet` with the daily log total returns, and `data/open_close.parquet` with the log opening price minus the log closing price of the same day.
