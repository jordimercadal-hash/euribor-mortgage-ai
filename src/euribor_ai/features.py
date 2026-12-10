"""Turn raw series into model features and forecast targets, without look-ahead.

The same feature definitions are built for two regions:
  * EUR: 12-month Euribor (the index of Spanish variable mortgages), 3-month Euribor,
    German 10-year Bund, euro area HICP inflation and unemployment.
  * US:  1-year Treasury, 3-month T-bill, 10-year Treasury, CPI inflation, unemployment.
The US history (from the 1960s) gives the models many complete interest-rate cycles to
learn from; the euro area alone has only about two since 1999.

Timing convention: a row dated month t contains only information available at the end of
month t. Market rates are monthly averages and are known at month end. Inflation and
unemployment are shifted by their publication lag (config.PUB_LAG).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

FEATURES = [
    "r1",            # 1-year rate level
    "slope_1y_3m",   # money-market slope: markets price near-term policy moves here
    "slope_10y_1y",  # term spread
    "d3_r1",         # 3-month change in the 1-year rate (momentum)
    "d12_r1",        # 12-month change
    "d12_y10",       # 12-month change in the 10-year yield
    "r1_vs_5y",      # level relative to its own 5-year average (mean reversion)
    "infl",          # y/y inflation, lagged by publication delay
    "d12_infl",      # change in inflation over a year
    "real_r1",       # 1-year rate minus inflation (policy stance)
    "d12_unemp",     # change in unemployment over a year (business cycle)
]
# Post-hoc diagnostic: drop the two level variables that let a model learn "low rates must
# rise" from US history. Reported as exploratory, not as the main specification.
SCALE_FREE = [f for f in FEATURES if f not in ("r1", "real_r1")]


def region_inputs(raw: dict[str, pd.Series], region: str) -> pd.DataFrame:
    if region == "EUR":
        df = pd.concat({
            "r1": raw["eur_euribor12m"], "r3m": raw["eur_euribor3m"], "y10": raw["de_10y"],
            "infl": raw["eur_hicp_yoy"], "unemp": raw["eur_unemployment"],
        }, axis=1)
    elif region == "US":
        cpi = raw["us_cpi"]
        df = pd.concat({
            "r1": raw["us_1y"], "r3m": raw["us_3m"], "y10": raw["us_10y"],
            "infl": 100 * (cpi / cpi.shift(12) - 1), "unemp": raw["us_unemployment"],
        }, axis=1)
    else:
        raise ValueError(region)
    return df.sort_index()


def make_features(inp: pd.DataFrame) -> pd.DataFrame:
    r1, r3m, y10 = inp["r1"], inp["r3m"], inp["y10"]
    infl = inp["infl"].shift(C.PUB_LAG["infl"])
    unemp = inp["unemp"].shift(C.PUB_LAG["unemp"])
    f = pd.DataFrame(index=inp.index)
    f["r1"] = r1
    f["slope_1y_3m"] = r1 - r3m
    f["slope_10y_1y"] = y10 - r1
    f["d3_r1"] = r1 - r1.shift(3)
    f["d12_r1"] = r1 - r1.shift(12)
    f["d12_y10"] = y10 - y10.shift(12)
    f["r1_vs_5y"] = r1 - r1.rolling(60, min_periods=60).mean()
    f["infl"] = infl
    f["d12_infl"] = infl - infl.shift(12)
    f["real_r1"] = r1 - infl
    f["d12_unemp"] = unemp - unemp.shift(12)
    return f[FEATURES]


def make_target(r1: pd.Series, horizon_years: int) -> pd.Series:
    """Average change of the 1-year rate at the future annual resets.

    A variable mortgage signed in month t pays the initial rate in year 1 and is reset to
    Euribor(t + 12k - L) + spread in years k = 1..H-1, where L = RESET_LAG is the
    publication lag written into Spanish contracts. The target is
        y_t = mean_k [ r1(t + 12k - L) - r1(t) ],  k = 1..H-1
    It is only fully observed in month t + 12(H-1) - L: see `label_available`.
    """
    ks = range(1, horizon_years)
    # shift by a fixed number of rows; the index must be a gap-free monthly PeriodIndex
    full = pd.period_range(r1.index.min(), r1.index.max(), freq="M")
    r = r1.reindex(full)
    y = sum(r.shift(-(12 * k - C.RESET_LAG)) - r for k in ks) / len(ks)
    return y.rename("target")


def label_available(index: pd.PeriodIndex, horizon_years: int) -> pd.PeriodIndex:
    """Month at which the label of each row becomes known (used to purge training data)."""
    return index + (12 * (horizon_years - 1) - C.RESET_LAG)


def build_panel(raw: dict[str, pd.Series], horizon_years: int) -> pd.DataFrame:
    """Stacked EUR + US panel with features, target and label-availability month."""
    frames = []
    for region in ("EUR", "US"):
        inp = region_inputs(raw, region)
        full = pd.period_range(inp.index.min(), inp.index.max(), freq="M")
        inp = inp.reindex(full)
        f = make_features(inp)
        f["target"] = make_target(inp["r1"], horizon_years)
        f["region"] = region
        f["date"] = f.index
        f["label_month"] = label_available(f.index, horizon_years)
        frames.append(f.reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["date"] >= pd.Period(C.TRAIN_START, "M")]
    return panel.dropna(subset=FEATURES).reset_index(drop=True)


def market_implied_change(raw: dict[str, pd.Series], horizon_years: int) -> pd.Series:
    """Market forecast of the target from the AAA euro yield curve (expectations hypothesis).

    One-year forward rate starting in k years (continuous compounding):
        f_k = (k+1) z_{k+1} - k z_k
    Forecast = mean_k (f_k - z_1). Working in changes removes the level gap between AAA
    government yields and Euribor. Forward rates include a term premium, so this
    benchmark is expected to over-predict rate rises on average.
    """
    z = pd.concat({m: raw[f"yc_sr_{m}y"] for m in C.YC_MATURITIES}, axis=1)
    ks = range(1, horizon_years)
    fwd = [(k + 1) * z[k + 1] - k * z[k] for k in ks]
    return (sum(f - z[1] for f in fwd) / len(fwd)).rename("market")
