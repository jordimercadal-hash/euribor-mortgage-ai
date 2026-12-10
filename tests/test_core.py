"""Checks on the parts where a silent bug would invalidate the results.

Run: python -m pytest -q
These tests use synthetic data only, so they run offline in a second.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from euribor_ai import backtest as B  # noqa: E402
from euribor_ai import config as C  # noqa: E402
from euribor_ai import features as F  # noqa: E402
from euribor_ai import models as M  # noqa: E402
from euribor_ai.mortgage import annuity_payment, simulate, variable_path  # noqa: E402

IDX = pd.period_range("1990-01", "2020-12", freq="M")


def synthetic_inputs(seed=0):
    rng = np.random.default_rng(seed)
    r1 = pd.Series(np.cumsum(rng.normal(0, 0.2, len(IDX))) + 4, index=IDX)
    return pd.DataFrame({"r1": r1, "r3m": r1 - 0.2, "y10": r1 + 1,
                         "infl": 2 + rng.normal(0, 0.5, len(IDX)),
                         "unemp": 7 + rng.normal(0, 0.3, len(IDX))}, index=IDX)


# ------------------------------------------------------------------ mortgage arithmetic
def test_annuity_matches_textbook_value():
    # EUR 200k, 3%, 25 years -> 948.42 EUR per month (standard annuity formula)
    assert annuity_payment(200_000, 3.0, 300) == pytest.approx(948.42, abs=0.01)


def test_zero_rate_payment_is_straight_line():
    assert annuity_payment(120_000, 0.0, 300) == pytest.approx(400.0)


def test_full_term_repays_the_loan():
    out = simulate([2.5] * 25, 25)
    assert out["balance"] == pytest.approx(0.0, abs=1e-6)


def test_negative_rate_is_floored_at_zero():
    out = simulate(variable_path(0.5, 0.2, [-1.0, -1.0]), 3)
    assert out["interest"] > 0
    assert simulate([-0.5] * 2, 2)["interest"] == 0.0


def test_variable_with_constant_rate_equals_fixed():
    fixed = simulate([3.0] * 5, 5)
    var = simulate(variable_path(3.0, 1.0, [2.0] * 4), 5)
    assert var["interest"] == pytest.approx(fixed["interest"])


# ------------------------------------------------------------------ no look-ahead
def test_features_do_not_use_future_data():
    inp = synthetic_inputs()
    base = F.make_features(inp)
    t = pd.Period("2005-06", "M")
    shocked = inp.copy()
    shocked.loc[shocked.index > t] += 5.0          # change only the future
    after = F.make_features(shocked)
    pd.testing.assert_frame_equal(base.loc[:t], after.loc[:t])


def test_macro_features_respect_publication_lag():
    inp = synthetic_inputs()
    t = pd.Period("2005-06", "M")
    shocked = inp.copy()
    shocked.loc[t, "infl"] += 10                    # this month's inflation is not yet published
    a, b = F.make_features(inp), F.make_features(shocked)
    assert a.loc[t, "infl"] == b.loc[t, "infl"]


def test_target_is_average_future_change_at_resets():
    r1 = pd.Series(np.arange(len(IDX), dtype=float), index=IDX)   # rises 1 per month
    y = F.make_target(r1, 3)
    L = C.RESET_LAG
    # resets at t+12-L and t+24-L -> mean change = (12-L + 24-L)/2
    assert y.iloc[0] == pytest.approx((12 - L + 24 - L) / 2)
    assert F.label_available(IDX[:1], 3)[0] == IDX[0] + 24 - L


def test_inner_cv_is_purged():
    panel = synthetic_panel()
    for fit, val in M.purged_folds(panel):
        assert fit["label_month"].max() < val["date"].min()


def test_walk_forward_trains_only_on_known_labels(monkeypatch):
    panel = synthetic_panel()
    seen = []
    real_tune = M.tune

    def spy(name, train, feats=F.FEATURES):
        seen.append(train["label_month"].max())
        return real_tune(name, train, feats)

    monkeypatch.setattr(M, "tune", spy)
    dates = pd.period_range("2012-01", "2013-12", freq="M")
    M.walk_forward(panel, dates, ["Ridge"], regions=("EUR",))
    assert seen[0] <= pd.Period("2012-01", "M")
    assert seen[1] <= pd.Period("2013-01", "M")


def synthetic_panel(horizon=3):
    inp = synthetic_inputs()
    f = F.make_features(inp)
    f["target"] = F.make_target(inp["r1"], horizon)
    f["region"] = "EUR"
    f["date"] = f.index
    f["label_month"] = F.label_available(f.index, horizon)
    return f.dropna(subset=F.FEATURES).reset_index(drop=True)


# ------------------------------------------------------------------ decision rule
def test_breakeven_separates_the_two_choices():
    H = 5
    dec = pd.DataFrame({"variable_rate": [2.0], "euribor": [1.0], "spread": [1.0],
                        "fixed_rate": [3.0]}, index=pd.PeriodIndex(["2010-01"], freq="M"))
    be = (H * 3.0 - 2.0) / (H - 1) - (1.0 + 1.0)
    assert bool(B.choose(dec, pd.Series(be - 0.01, index=dec.index), H).iloc[0]) is True
    assert bool(B.choose(dec, pd.Series(be + 0.01, index=dec.index), H).iloc[0]) is False


def test_dm_test_detects_clearly_better_forecast():
    rng = np.random.default_rng(1)
    e_good, e_bad = rng.normal(0, 1, 300), rng.normal(0, 3, 300)
    assert B.dm_test(e_good, e_bad, lags=5) < 0.01
