"""Project-wide settings: data series, loan terms and experiment design.

Every number used in the manuscript is derived from the settings in this file, so a reader can
change one assumption (for example the loan size or the evaluation horizon) and re-run
`python run_all.py` to see how the results move.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

# --------------------------------------------------------------------------------------------
# Data sources (all free, no registration)
# --------------------------------------------------------------------------------------------
ECB_API = "https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&detail=dataonly"
FRED_API = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={key}"

ECB_SERIES = {
    # Spanish new-business mortgage rates (Annualised agreed rate), ECB MFI interest rate stats
    "es_mortgage_variable": "MIR/M.ES.B.A2C.F.R.A.2250.EUR.N",   # floating / fixed <= 1 year
    "es_mortgage_fixed10": "MIR/M.ES.B.A2C.P.R.A.2250.EUR.N",    # initial fixation > 10 years
    "es_mortgage_fixed1p": "MIR/M.ES.B.A2C.K.R.A.2250.EUR.N",    # initial fixation > 1 year
    # Euro money market and bond yields (monthly averages)
    "eur_euribor12m": "FM/M.U2.EUR.RT.MM.EURIBOR1YD_.HSTA",
    "eur_euribor3m": "FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA",
    "de_10y": "IRS/M.DE.L.L40.CI.0000.EUR.N.Z",
    # Macro
    "eur_hicp_yoy": "HICP/M.U2.N.000000.4D0.ANR",
    "eur_unemployment": "LFSI/M.U2.S.UNEHRT.TOTAL0.15_74.T",
}
# AAA euro area government yield curve (daily, Svensson spot rates). Used for the
# market-implied benchmark only.
YC_KEY = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{m}Y"
YC_MATURITIES = list(range(1, 11))

FRED_SERIES = {
    "us_1y": "GS1",          # 1-year Treasury constant maturity, monthly average
    "us_3m": "TB3MS",        # 3-month T-bill, monthly average
    "us_10y": "GS10",        # 10-year Treasury constant maturity, monthly average
    "us_cpi": "CPIAUCSL",    # CPI index (we compute y/y)
    "us_unemployment": "UNRATE",
}

# Publication lags in months: a value for month m is only usable at the end of month m + lag.
# Market rates are known in real time (lag 0). Inflation and unemployment are published with
# a delay (HICP flash at month end, but final figures and US CPI about two weeks later).
PUB_LAG = {"infl": 1, "unemp": 2}

# --------------------------------------------------------------------------------------------
# The household decision
# --------------------------------------------------------------------------------------------
LOAN_AMOUNT = 200_000.0      # euros
LOAN_TERM_YEARS = 25
HORIZON_YEARS = 5            # main evaluation horizon (robustness: 3 and 10)
ROBUST_HORIZONS = [3, 10]
RATE_FLOOR = 0.0             # Spanish courts do not allow a negative mortgage rate
RESET_LAG = 2                # contracts use the Euribor published about two months before the reset
SPREAD_WINDOW = 12           # reset spread = mean of (variable rate - lagged Euribor) over 12 months
CONSTANT_SPREAD = 1.0        # robustness: a flat contractual spread of 1 percentage point

# --------------------------------------------------------------------------------------------
# Experiment design
# --------------------------------------------------------------------------------------------
FIRST_DECISION = "2005-01"   # first month with a full set of mortgage and yield-curve data
TRAIN_START = "1962-01"      # US history used to learn rate-cycle dynamics
INNER_CV_FOLDS = 3
SEED = 42
BOOTSTRAP_REPS = 2000
MAIN_MODEL = "GradientBoosting"      # declared before looking at test results
