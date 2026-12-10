"""Forecasting models and the purged walk-forward training scheme.

All models predict the same target: the average change of the 1-year rate at the future
mortgage resets (features.make_target). They are re-trained every January on the rows
whose label was already known at that date, and their hyper-parameters are chosen by a
purged, expanding-window cross-validation inside the training data only.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import FEATURES


GRIDS = {
    "Ridge": {"alpha": [0.1, 1.0, 10.0, 100.0]},
    "RandomForest": {"max_depth": [3, 6], "min_samples_leaf": [20, 60]},
    "GradientBoosting": {"max_iter": [150, 400], "max_leaf_nodes": [4, 8], "min_samples_leaf": [30, 80]},
}

# Used when the training sample is too short for the inner cross-validation (only happens
# in the euro-only robustness run): the most heavily regularised setting of each grid.
DEFAULTS = {
    "Ridge": {"alpha": 100.0},
    "RandomForest": {"max_depth": 3, "min_samples_leaf": 20},
    "GradientBoosting": {"max_iter": 150, "max_leaf_nodes": 4, "min_samples_leaf": 30},
}


def build(name: str, params: dict):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(**params))
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=300, max_features=0.5, n_jobs=-1,
                                     random_state=C.SEED, **params)
    if name == "GradientBoosting":
        # histogram gradient boosting (the LightGBM algorithm), no early stopping so that
        # the number of trees is set by the purged cross-validation only
        return HistGradientBoostingRegressor(learning_rate=0.03, l2_regularization=1.0,
                                             max_features=0.8, early_stopping=False,
                                             random_state=C.SEED, **params)
    raise ValueError(name)


def predict(model, X) -> np.ndarray:
    """Deterministic prediction: random-forest averaging across threads is summed in a
    non-deterministic order, which can flip near-ties in tuning between runs."""
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=1)
    return model.predict(X)


def _grid(name: str):
    g = GRIDS[name]
    for values in itertools.product(*g.values()):
        yield dict(zip(g.keys(), values))


def purged_folds(train: pd.DataFrame, n_folds: int = C.INNER_CV_FOLDS):
    """Expanding-window folds over the last 30% of training dates.

    For each validation block, the fitting rows are those whose *label* was known before
    the block starts, so no target information from the validation period leaks in.
    """
    dates = np.sort(train["date"].unique())
    start = int(len(dates) * 0.7)
    blocks = np.array_split(dates[start:], n_folds)
    for block in blocks:
        v0, v1 = block[0], block[-1]
        fit = train[train["label_month"] < v0]
        val = train[(train["date"] >= v0) & (train["date"] <= v1)]
        if len(fit) > 100 and len(val) > 10:
            yield fit, val


def tune(name: str, train: pd.DataFrame, feats: list[str] = FEATURES) -> dict:
    best, best_mse = None, np.inf
    for params in _grid(name):
        errs = []
        for fit, val in purged_folds(train):
            m = build(name, params).fit(fit[feats], fit["target"])
            errs.append(np.mean((predict(m, val[feats]) - val["target"]) ** 2))
        if not errs:
            return dict(DEFAULTS[name])
        mse = np.mean(errs)
        if mse < best_mse:
            best, best_mse = params, mse
    return best


def walk_forward(panel: pd.DataFrame, decision_dates: pd.PeriodIndex, models: list[str],
                 regions: tuple[str, ...] = ("EUR", "US"),
                 feats: list[str] = FEATURES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict the EUR target at every decision date with annual re-training.

    Returns (predictions indexed by decision date, log of chosen hyper-parameters).
    """
    train_pool = panel[panel["region"].isin(regions)].dropna(subset=["target"])
    eur = panel[panel["region"] == "EUR"].set_index("date")
    preds = pd.DataFrame(index=decision_dates, columns=models, dtype=float)
    log = []
    for year in sorted({d.year for d in decision_dates}):
        refit_month = pd.Period(f"{year}-01", "M")
        months = [d for d in decision_dates if d.year == year]
        train = train_pool[train_pool["label_month"] <= refit_month]
        X_test = eur.loc[months, feats]
        for name in models:
            params = tune(name, train, feats)
            m = build(name, params).fit(train[feats], train["target"])
            preds.loc[months, name] = predict(m, X_test)
            log.append({"year": year, "model": name, "n_train": len(train),
                        "n_train_eur": int((train["region"] == "EUR").sum()), **params})
    return preds, pd.DataFrame(log)


def fit_final(panel: pd.DataFrame, name: str, regions=("EUR", "US"), feats: list[str] = FEATURES):
    """Model trained on every labelled row (used only for interpretation, not for testing)."""
    train = panel[panel["region"].isin(regions)].dropna(subset=["target"])
    params = tune(name, train, feats)
    return build(name, params).fit(train[feats], train["target"]), train, params
