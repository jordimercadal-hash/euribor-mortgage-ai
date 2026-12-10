"""Reproduce every table, figure and number in the manuscript.

    python run_all.py            # uses cached raw data in data/raw (downloads if missing)
    python run_all.py --refresh  # re-download the raw data first
    python run_all.py --rerun    # ignore cached model runs in data/processed

Runtime: about 15 minutes on a laptop (12 walk-forward experiments with nested tuning).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from euribor_ai import backtest as B  # noqa: E402
from euribor_ai import config as C  # noqa: E402
from euribor_ai import data  # noqa: E402
from euribor_ai import features as F  # noqa: E402
from euribor_ai import models as M  # noqa: E402
from euribor_ai import report as R  # noqa: E402
from euribor_ai.experiment import Spec, run, with_margin  # noqa: E402

STRATS = ["Always fixed", "Always variable", "No change", "Market", "Ridge", "RandomForest",
          "GradientBoosting", "Oracle"]


def specs(feats, tag):
    return [
        Spec(f"{tag}Main (5-year horizon)", feats=feats),
        Spec(f"{tag}3-year horizon", horizon=3, feats=feats),
        Spec(f"{tag}10-year horizon", horizon=10, feats=feats),
        Spec(f"{tag}Constant 1pp spread", spread="constant", feats=feats),
        Spec(f"{tag}Fixed = any fixation >1y", fixed="es_mortgage_fixed1p", feats=feats),
        Spec(f"{tag}Euro-only training", regions=("EUR",), feats=feats),
    ]


def run_all_specs(raw, rerun: bool):
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    cache = C.PROC_DIR / "experiments.pkl"
    if cache.exists() and not rerun:
        return pickle.loads(cache.read_bytes())
    out = {}
    for s in specs(list(F.FEATURES), "") + specs(list(F.SCALE_FREE), "[Exploratory] "):
        print(f"  running: {s.label}", flush=True)
        out[s.label] = run(raw, s)
    cache.write_bytes(pickle.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    np.random.seed(C.SEED)

    print("1/5 data")
    raw = data.load_all(refresh=args.refresh)

    print("2/5 walk-forward experiments")
    exps = run_all_specs(raw, args.rerun)
    main_res = exps["Main (5-year horizon)"]
    H = main_res.spec.horizon
    dec = main_res.dec

    print("3/5 tables")
    R.write_table(data_table(raw), "table1_data", floatfmt="")
    R.write_table(main_res.fmetrics, "table2_forecasts", floatfmt=".3f")
    R.write_table(main_res.summary.loc[STRATS], "table3_decisions", floatfmt=",.1f")
    per = B.by_period(dec, main_res.choices, STRATS)
    R.write_table(per, "table4_periods", floatfmt=",.0f")

    rob = {}
    for label, res in exps.items():
        row = {"Decisions": len(res.dec), "First": str(res.dec.index.min()), "Last": str(res.dec.index.max())}
        row.update({k: res.summary.loc[k, "Saving vs always fixed (EUR)"] for k in STRATS[1:]})
        row["GB hit rate (%)"] = res.summary.loc["GradientBoosting", "Hit rate (%)"]
        row["GB OOS R2 (%)"] = res.fmetrics.loc["GradientBoosting", "OOS R2 vs no-change (%)"]
        rob[label] = row
    rob = pd.DataFrame(rob).T
    R.write_table(rob, "table5_robustness", floatfmt=",.0f")

    block = 12 * (H - 1) - C.RESET_LAG  # length of label overlap in months
    boot = {}
    costs = {n: B.realised(dec, main_res.choices[n].astype(bool))["cost"] for n in STRATS}
    for model in ["GradientBoosting", "RandomForest", "Ridge"]:
        for bench in ["No change", "Market", "Always variable", "Always fixed"]:
            boot[f"{model} - {bench}"] = B.block_bootstrap_diff(costs[model], costs[bench], block)
    boot = pd.DataFrame(boot).T.rename(columns={
        "mean": "Mean extra interest (EUR)", "ci_low": "95% CI low", "ci_high": "95% CI high",
        "p_not_better": "Share of draws model not cheaper"})
    R.write_table(boot, "table6_bootstrap", floatfmt=",.2f")

    curve = []
    for m in [0.0, 0.25, 0.5, 0.75, 1.0]:
        s = with_margin(main_res, m)
        for n in ["No change", "Market", "GradientBoosting", "RandomForest", "Ridge"]:
            curve.append({"margin": m, "strategy": n, **s.loc[n].to_dict()})
    curve = pd.DataFrame(curve)
    R.write_table(curve.set_index(["margin", "strategy"])[[
        "Variable chosen (%)", "Saving vs always fixed (EUR)", "Mean payment shock (%)",
        "Worst payment shock (%)"]], "table7_margin", floatfmt=",.1f")

    hp = main_res.hp_log
    R.write_table(hp.set_index(["year", "model"]), "tableA1_hyperparameters", floatfmt="g")

    print("4/5 interpretation (SHAP on the final gradient-boosting model)")
    panel = F.build_panel(raw, H)
    shap_imp, shap_dir = shap_importance(panel, list(F.FEATURES))
    R.write_table(pd.DataFrame({"Mean |SHAP|": shap_imp, "Direction": shap_dir}).sort_values(
        "Mean |SHAP|", ascending=False), "table8_shap", floatfmt=".3f")

    print("5/5 figures")
    R.fig_rates(raw)
    R.fig_breakeven(main_res)
    R.fig_risk_return(main_res)
    R.fig_periods(per)
    R.fig_margin(curve)
    R.fig_shap(shap_imp, "What drives the gradient-boosting forecast (euro-area months)", "fig6_shap.png")

    write_key_numbers(raw, exps, main_res, per, boot, shap_imp)
    print("done: see results/tables, results/figures and results/key_numbers.json")


def data_table(raw):
    rows = []
    desc = {
        "es_mortgage_variable": "Spain: new mortgages, variable or fixed <=1y (initial rate)",
        "es_mortgage_fixed10": "Spain: new mortgages, initial fixation >10 years",
        "es_mortgage_fixed1p": "Spain: new mortgages, initial fixation >1 year",
        "eur_euribor12m": "12-month Euribor (monthly average)",
        "eur_euribor3m": "3-month Euribor (monthly average)",
        "de_10y": "Germany 10-year government bond yield",
        "eur_hicp_yoy": "Euro area HICP inflation, y/y",
        "eur_unemployment": "Euro area unemployment rate",
        "yc_sr_1y": "Euro area AAA yield curve, spot rates 1-10y (daily)",
        "us_1y": "US 1-year Treasury yield", "us_3m": "US 3-month T-bill",
        "us_10y": "US 10-year Treasury yield", "us_cpi": "US CPI (y/y computed)",
        "us_unemployment": "US unemployment rate",
    }
    for k, d in desc.items():
        src = "FRED" if k.startswith("us_") else "ECB Data Portal"
        key = C.FRED_SERIES.get(k) or C.ECB_SERIES.get(k) or C.YC_KEY.format(m="1..10")
        s = raw[k]
        rows.append({"Series": d, "Source": src, "Code": key,
                     "Start": str(s.index.min()), "End": str(s.index.max())})
    return pd.DataFrame(rows).set_index("Series")


def shap_importance(panel, feats):
    import shap
    model, train, params = M.fit_final(panel, "GradientBoosting", feats=feats)
    X = train[train["region"] == "EUR"][feats]
    sv = shap.TreeExplainer(model).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=feats)
    direction = pd.Series([("+" if np.corrcoef(X[f], sv[:, i])[0, 1] > 0 else "-") for i, f in enumerate(feats)],
                          index=feats)
    return imp, direction


def write_key_numbers(raw, exps, main_res, per, boot, shap_imp):
    s, dec = main_res.summary, main_res.dec
    k = {}
    k["decisions"] = len(dec)
    k["first_decision"], k["last_decision"] = str(dec.index.min()), str(dec.index.max())
    k["share_oracle_variable_pct"] = float(100 * main_res.choices["Oracle"].mean())
    for n in STRATS:
        k[f"saving_{n}"] = float(s.loc[n, "Saving vs always fixed (EUR)"])
        k[f"hit_{n}"] = float(s.loc[n, "Hit rate (%)"])
        k[f"shock_{n}"] = float(s.loc[n, "Mean payment shock (%)"])
    k["no_change_share_of_oracle_pct"] = 100 * k["saving_No change"] / k["saving_Oracle"]
    fm = main_res.fmetrics
    for n in fm.index:
        k[f"r2_{n}"] = float(fm.loc[n, "OOS R2 vs no-change (%)"])
        k[f"bias_{n}"] = float(fm.loc[n, "Bias (pp)"])
    # case study: a household signing in January 2022
    t = pd.Period("2022-01", "M")
    if t in dec.index:
        r = dec.loc[t]
        k["case2022"] = {"euribor": r["euribor"], "fixed_rate": r["fixed_rate"],
                         "variable_rate": r["variable_rate"], "pay_fixed": r["pay0_fixed"],
                         "pay_variable_start": r["pay0_variable"], "pay_variable_max": r["paymax_variable"],
                         "extra_interest_variable": r["cost_variable"] - r["cost_fixed"],
                         "choices": {n: bool(main_res.choices.loc[t, n]) for n in STRATS}}
    k["boot"] = boot.to_dict(orient="index")
    k["shap_top"] = shap_imp.sort_values(ascending=False).head(4).to_dict()
    k["robustness"] = {lab: {n: float(r.summary.loc[n, "Saving vs always fixed (EUR)"]) for n in STRATS}
                       for lab, r in exps.items()}
    (C.ROOT / "results" / "key_numbers.json").write_text(json.dumps(k, indent=2, default=float))


if __name__ == "__main__":
    main()
