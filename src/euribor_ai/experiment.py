"""One complete experiment: forecasts -> choices -> euro results, for a given specification."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import backtest as B
from . import config as C
from . import features as F
from . import models as M

ML_MODELS = ["Ridge", "RandomForest", "GradientBoosting"]


@dataclass
class Spec:
    label: str
    horizon: int = C.HORIZON_YEARS
    regions: tuple = ("EUR", "US")
    feats: list = field(default_factory=lambda: list(F.FEATURES))
    spread: str = "rolling"
    fixed: str = "es_mortgage_fixed10"
    margin: float = 0.0


@dataclass
class Result:
    spec: Spec
    dec: pd.DataFrame
    forecasts: pd.DataFrame
    choices: pd.DataFrame
    summary: pd.DataFrame
    fmetrics: pd.DataFrame
    hp_log: pd.DataFrame


def run(raw: dict, spec: Spec) -> Result:
    panel = F.build_panel(raw, spec.horizon)
    dec = B.decision_frame(raw, spec.horizon, spec.spread, spec.fixed)
    preds, log = M.walk_forward(panel, dec.index, ML_MODELS, spec.regions, spec.feats)
    fc = pd.DataFrame(index=dec.index)
    fc["No change"] = 0.0
    fc["Market"] = F.market_implied_change(raw, spec.horizon).reindex(dec.index)
    fc = fc.join(preds)
    choices = B.strategy_choices(dec, fc, spec.horizon, spec.margin)
    return Result(spec, dec, fc, choices, B.summarize(dec, choices),
                  B.forecast_metrics(dec["actual_change"], fc, spec.horizon), log)


def with_margin(res: Result, margin: float) -> pd.DataFrame:
    """Re-score the same forecasts for a household that demands a safety margin."""
    ch = B.strategy_choices(res.dec, res.forecasts, res.spec.horizon, margin)
    return B.summarize(res.dec, ch)
