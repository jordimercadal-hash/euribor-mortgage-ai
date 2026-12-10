"""Turn rate forecasts into mortgage choices and score them in euros.

At each decision month T the household compares
    fixed:     F_T for the whole horizon
    variable:  V_T in year 1, then Euribor(T + 12k - L) + spread_T in years k = 1..H-1
A forecasting model supplies y_hat = predicted average change of Euribor at the resets,
so the predicted average variable rate is
    (V_T + (H - 1) * (E_T + y_hat + spread_T)) / H
and the household goes variable only if that is below F_T (minus an optional safety
margin). The realised cost of each choice is computed by exact payment simulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .mortgage import simulate, variable_path


def decision_frame(raw: dict, horizon: int, spread_mode: str = "rolling",
                   fixed_series: str = "es_mortgage_fixed10") -> pd.DataFrame:
    """One row per feasible decision month with rates, spread and realised costs."""
    E = raw["eur_euribor12m"]
    V = raw["es_mortgage_variable"]
    F = raw[fixed_series]
    L = C.RESET_LAG
    full = pd.period_range(E.index.min(), E.index.max(), freq="M")
    E = E.reindex(full)
    obs_spread = (V - E.shift(L)).reindex(full)
    if spread_mode == "rolling":
        spread = obs_spread.rolling(C.SPREAD_WINDOW, min_periods=C.SPREAD_WINDOW).mean()
    elif spread_mode == "constant":
        spread = pd.Series(C.CONSTANT_SPREAD, index=full)
    else:
        raise ValueError(spread_mode)

    last_needed = 12 * (horizon - 1) - L
    rows = []
    for T in full[full >= pd.Period(C.FIRST_DECISION, "M")]:
        if T + last_needed > E.dropna().index.max() or T not in F.index or T not in V.index:
            continue
        resets = [E[T + 12 * k - L] for k in range(1, horizon)]
        s = spread[T]
        fix = simulate([F[T]] * horizon, horizon)
        var = simulate(variable_path(V[T], s, resets), horizon)
        rows.append({
            "date": T, "euribor": E[T], "fixed_rate": F[T], "variable_rate": V[T], "spread": s,
            "actual_change": np.mean([r - E[T] for r in resets]),
            "cost_fixed": fix["interest"], "cost_variable": var["interest"],
            "pay0_fixed": fix["payments"][0], "pay0_variable": var["payments"][0],
            "paymax_variable": var["payments"].max(),
        })
    d = pd.DataFrame(rows).set_index("date")
    # The variable loan wins if Euribor rises by less than this many points on average:
    d["breakeven"] = (horizon * d["fixed_rate"] - d["variable_rate"]) / (horizon - 1) \
        - (d["euribor"] + d["spread"])
    return d


def choose(dec: pd.DataFrame, y_hat: pd.Series, horizon: int, margin: float = 0.0) -> pd.Series:
    """True = variable. Variable only if its predicted average rate beats fixed by `margin`."""
    pred_var = (dec["variable_rate"] + (horizon - 1) * (dec["euribor"] + y_hat + dec["spread"])) / horizon
    return pred_var + margin < dec["fixed_rate"]


def strategy_choices(dec: pd.DataFrame, forecasts: pd.DataFrame, horizon: int,
                     margin: float = 0.0) -> pd.DataFrame:
    ch = pd.DataFrame(index=dec.index)
    ch["Always fixed"] = False
    ch["Always variable"] = True
    for name in forecasts.columns:
        ch[name] = choose(dec, forecasts[name], horizon, margin)
    ch["Oracle"] = dec["cost_variable"] < dec["cost_fixed"]
    return ch


def realised(dec: pd.DataFrame, choice: pd.Series) -> pd.DataFrame:
    cost = np.where(choice, dec["cost_variable"], dec["cost_fixed"])
    shock = np.where(choice, dec["paymax_variable"] / dec["pay0_variable"] - 1, 0.0)
    pay_extra = np.where(choice, dec["paymax_variable"] - dec["pay0_variable"], 0.0)
    return pd.DataFrame({"cost": cost, "shock": shock, "pay_extra": pay_extra}, index=dec.index)


def summarize(dec: pd.DataFrame, choices: pd.DataFrame) -> pd.DataFrame:
    oracle_cost = np.minimum(dec["cost_variable"], dec["cost_fixed"])
    out = {}
    for name in choices.columns:
        c = choices[name].astype(bool)
        r = realised(dec, c)
        regret = r["cost"] - oracle_cost
        years = len(c) / 12
        out[name] = {
            "Variable chosen (%)": 100 * c.mean(),
            "Hit rate (%)": 100 * (c == choices["Oracle"]).mean(),
            "Mean interest (EUR)": r["cost"].mean(),
            "Saving vs always fixed (EUR)": (dec["cost_fixed"] - r["cost"]).mean(),
            "Mean regret (EUR)": regret.mean(),
            "95th pct regret (EUR)": regret.quantile(0.95),
            "Max regret (EUR)": regret.max(),
            "Mean payment shock (%)": 100 * r["shock"].mean(),
            "Worst payment shock (%)": 100 * r["shock"].max(),
            "Worst monthly increase (EUR)": r["pay_extra"].max(),
            "Switches per year": (c.astype(int).diff().abs().sum()) / years,
        }
    return pd.DataFrame(out).T


def forecast_metrics(actual: pd.Series, forecasts: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """RMSE, MAE, out-of-sample R^2 against the no-change forecast and DM tests."""
    naive_err = actual - 0.0
    lags = 12 * (horizon - 1) - C.RESET_LAG
    out = {}
    for name in forecasts.columns:
        e = actual - forecasts[name]
        row = {"RMSE (pp)": np.sqrt(np.mean(e ** 2)), "MAE (pp)": np.mean(np.abs(e)),
               "OOS R2 vs no-change (%)": 100 * (1 - np.sum(e ** 2) / np.sum(naive_err ** 2)),
               "Bias (pp)": -np.mean(e)}
        if name != "No change":
            row["DM p-value vs no-change"] = dm_test(e, naive_err, lags)
            if "Market" in forecasts.columns and name != "Market":
                row["DM p-value vs market"] = dm_test(e, actual - forecasts["Market"], lags)
        out[name] = row
    return pd.DataFrame(out).T


def dm_test(e1: pd.Series, e2: pd.Series, lags: int) -> float:
    """Diebold-Mariano test (squared loss) with a Newey-West variance; two-sided p-value.

    Uses the Harvey-Leybourne-Newbold small-sample correction. With overlapping
    multi-year targets the effective sample is small, so p-values are indicative.
    """
    d = (np.asarray(e1) ** 2 - np.asarray(e2) ** 2)
    d = d[~np.isnan(d)]
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    lrv = np.sum(dc ** 2) / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        lrv += 2 * w * np.sum(dc[k:] * dc[:-k]) / n
    if lrv <= 0:
        return np.nan
    dm = dbar / np.sqrt(lrv / n)
    h = lags + 1
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) if n + 1 - 2 * h > 0 else 1.0
    return 2 * (1 - stats.t.cdf(abs(dm * hln), df=n - 1))


def block_bootstrap_diff(a: pd.Series, b: pd.Series, block: int, reps: int = C.BOOTSTRAP_REPS,
                         seed: int = C.SEED) -> dict:
    """Circular block bootstrap of mean(a - b): CI and share of draws where a is not cheaper."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    means = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        means[i] = d[idx].mean()
    return {"mean": d.mean(), "ci_low": np.quantile(means, 0.025), "ci_high": np.quantile(means, 0.975),
            "p_not_better": float(np.mean(means >= 0))}


PERIODS = {
    "2005-07 hiking cycle": ("2005-01", "2007-12"),
    "2008-13 financial & euro crisis": ("2008-01", "2013-12"),
    "2014-19 negative rates": ("2014-01", "2019-12"),
    "2020-22 pandemic & inflation shock": ("2020-01", "2022-12"),
}


def by_period(dec: pd.DataFrame, choices: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean saving vs always-fixed (EUR) by decision period."""
    rows = {}
    for label, (a, b) in PERIODS.items():
        m = (dec.index >= pd.Period(a, "M")) & (dec.index <= pd.Period(b, "M"))
        if m.sum() == 0:
            continue
        d = dec[m]
        row = {"Decisions": int(m.sum())}
        for c in cols:
            r = realised(d, choices.loc[m, c].astype(bool))
            row[c] = (d["cost_fixed"] - r["cost"]).mean()
        rows[label] = row
    return pd.DataFrame(rows).T
