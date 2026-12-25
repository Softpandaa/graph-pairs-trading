"""Parameters, each declared once."""

from pathlib import Path

# Paths -----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Windows ---------------------------------------------------------------------
T_LONG = 504                        # formation period, days; sets the first formation date
T_TEST = 126                        # trading period, days

# Share classes ---------------------------------------------------------------
SHARE_CLASSES = (("GOOGL", "GOOG"), ("FOXA", "FOX"), ("NWSA", "NWS"), ("UAA", "UA"),
                 ("CMCSA", "CMCSK"), ("WBD", "DISCK"))      # one company each; the first stays in

# Formation -------------------------------------------------------------------
TOP = 20                            # portfolios kept per method and date (Gatev et al. 2006)
TOPS = (10, 50)                     # other numbers of network portfolios
DISTANCE_T = 252                    # distance pairs: formation period as published, days
NEIGHBORS = (10, 20, 50)            # correlated stocks per correlation portfolio (Chen et al. 2019)

# Network formation -----------------------------------------------------------
FIT_TOL = 1e-5                      # solver stop: relative change of the Laplacian
FIT_ITER = 200_000                  # iteration cap

# Random benchmark and test ---------------------------------------------------
DRAWS = 200                         # random portfolios per formed portfolio (Gatev et al. 2006)
DRAW_BATCH = 2_000                  # candidate random portfolios drawn per formed portfolio and round
DRAW_ROUNDS = 10                    # rounds of candidates before a portfolio keeps fewer than DRAWS
Z_BINS = 10                         # deciles of the starting deviation z
NW_LAGS = 6                         # Newey-West lags: six-month periods formed monthly overlap
NULL_T = 1.96                       # M_0 enters a test where it differs from zero at the 5% level
TEST_SEED = 0                       # seed of the random portfolios

# Simulation ------------------------------------------------------------------
SIM_N = 450                         # stocks per panel, drawn from the source window (smallest: 454)
SIM_REPS = 1_000                    # replications
SIM_ALL = 335                       # first panels, on which every method is formed and tested
BURN_IN = 1_200                     # days dropped before a panel
MONTH = 21                          # days of the past-month return in a panel (robustness test)
SIZE_SEED = 1_000_000               # seed of panel k: SIZE_SEED + k
STREAM = {                          # random portfolios of a method on panel k: seed [SIZE_SEED + k, stream]
    ("network", "main"): 0, ("distance", "main"): 1, ("correlation20", "main"): 2, ("edges", "main"): 5,
    ("network", "robust"): 6, ("edges", "robust"): 7, ("correlation20", "robust"): 8,
    ("distance", "robust"): 9, ("correlation10", "main"): 20, ("correlation50", "main"): 21,
    ("edges_weight", "main"): 30, ("edges_weight", "robust"): 31}

# Trading ---------------------------------------------------------------------
OPEN_Z = 2.0                        # open when |z| exceeds this (Gatev et al. 2006); close at z = 0
FEE = 0.0005                        # cost per dollar traded, each side (5 bps)
BORROW = 0.005                      # fee on short legs, per year (50 bps)
DAYS_YEAR = 252                     # trading days per year
TRADE_LAGS = 20                     # Newey-West lags of the daily strategy returns

# Learned entry filter ----------------------------------------------------------
LEARN_START = 2018                  # first test year; each year is fitted on earlier trading periods only
MOVE_DAYS = 5                       # days of the move of z toward zero
VOL_DAYS = 20                       # days of the volatility input
VOL_MIN = 10                        # fewest daily changes of z it is computed from
LEARN_P = 0.5                       # open only if the predicted probability of convergence is at least this
MLP_HIDDEN = (16, 8)                # hidden layers of the MLP
MLP_ALPHA = 1e-3                    # L2 penalty of the MLP
LOGIT_ITER = 1_000                  # iteration cap of the logistic regression
MLP_ITER = 500                      # iteration cap of the MLP
MLP_SEED = 0                        # seed of the MLP

# Figures ---------------------------------------------------------------------
GRAPH_DATE = "2023-12-29"           # formation date drawn in Figure 1
LAYOUT_SEED = 7                     # seed of the spring layout
