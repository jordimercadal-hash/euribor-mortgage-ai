"""Figures and tables for the manuscript (every file in results/ is written from here)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import backtest as B  # noqa: E402
from . import config as C  # noqa: E402

# Fixed colour per entity (validated categorical order), greys for reference strategies.
COLORS = {
    "No change": "#257de0", "Market": "#f47230", "GradientBoosting": "#00b894",
    "RandomForest": "#f2a600", "Ridge": "#ee7fac",
    "Always fixed": "#8a8a8a", "Always variable": "#4d4d4d", "Oracle": "#191919",
    "Euribor 12M": "#257de0", "Fixed rate (>10y)": "#f47230", "Variable rate (initial)": "#00b894",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {"No change": "No-change rule", "Market": "Market forwards",
          "GradientBoosting": "Gradient boosting", "RandomForest": "Random forest",
          "Ridge": "Ridge regression"}


def _style(ax, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _ts(idx):
    return idx.to_timestamp()


def shade_periods(ax):
    for i, (a, b) in enumerate(B.PERIODS.values()):
        if i % 2 == 1:
            ax.axvspan(pd.Period(a, "M").to_timestamp(), pd.Period(b, "M").to_timestamp(),
                       color="#f3f3f3", zorder=0)


def fig_rates(raw):
    d = pd.concat({"Euribor 12M": raw["eur_euribor12m"],
                   "Variable rate (initial)": raw["es_mortgage_variable"],
                   "Fixed rate (>10y)": raw["es_mortgage_fixed10"]}, axis=1).loc["2003":]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for c in d.columns:
        ax.plot(_ts(d.index), d[c], color=COLORS[c], lw=2, label=c)
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    _style(ax, "% per year")
    ax.set_title("Spanish new mortgage rates and 12-month Euribor, 2003-2026", loc="left",
                 fontsize=10, color=TEXT)
    _save(fig, "fig1_rates.png")


def fig_breakeven(res):
    dec, fc = res.dec, res.forecasts
    x = _ts(dec.index)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    shade_periods(ax)
    ax.plot(x, dec["breakeven"], color=TEXT, lw=2, label="Breakeven rise (variable loses above it)")
    ax.plot(x, dec["actual_change"], color="#8a8a8a", lw=2, ls="--", label="Realised Euribor change")
    ax.plot(x, fc["Market"], color=COLORS["Market"], lw=1.5, label=LABELS["Market"])
    ax.plot(x, fc[C.MAIN_MODEL], color=COLORS[C.MAIN_MODEL], lw=1.5, label=LABELS[C.MAIN_MODEL])
    ax.axhline(0, color=COLORS["No change"], lw=1.5, label=LABELS["No change"] + " (0)")
    ax.set_ylim(min(dec["actual_change"].min(), dec["breakeven"].min()) - 0.5,
                max(dec["breakeven"].max(), fc["Market"].max()) + 0.5)
    _style(ax, "Average change of Euribor at resets (pp)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax.set_title(f"Forecast vs breakeven, {res.spec.horizon}-year horizon "
                 "(variable chosen when forecast < breakeven)", loc="left", fontsize=10, color=TEXT)
    _save(fig, "fig2_breakeven.png")


# label offsets (points) chosen so that labels of nearby strategies do not overlap
LABEL_POS = {"No change": (8, 6, "left"), "RandomForest": (8, -2, "left"),
             "GradientBoosting": (8, -10, "left"), "Market": (0, -12, "center"),
             "Ridge": (0, -12, "center"), "Always variable": (0, 11, "center"),
             "Always fixed": (8, 0, "left"), "Oracle": (8, 0, "left")}


def fig_risk_return(res):
    s = res.summary
    names = ["Always fixed", "Always variable", "No change", "Market", "Ridge", "RandomForest",
             "GradientBoosting", "Oracle"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for n in names:
        ax.scatter(s.loc[n, "Mean payment shock (%)"], s.loc[n, "Saving vs always fixed (EUR)"] / 1000,
                   s=60, color=COLORS[n], edgecolor="white", linewidth=2, zorder=3)
        dx, dy, ha = LABEL_POS.get(n, (6, 3, "left"))
        ax.annotate(LABELS.get(n, n), (s.loc[n, "Mean payment shock (%)"],
                    s.loc[n, "Saving vs always fixed (EUR)"] / 1000), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8, color=TEXT, ha=ha, va="center")
    _style(ax, "Average saving vs always fixed (k EUR)")
    ax.set_xlabel("Average payment shock: largest monthly payment rise (%)", color=TEXT2, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title("Money saved vs payment risk, EUR 200k loan, first 5 years", loc="left",
                 fontsize=10, color=TEXT)
    _save(fig, "fig3_risk_return.png")


def fig_periods(per):
    cols = ["Always variable", "No change", "Market", "GradientBoosting", "Oracle"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.16
    x = np.arange(len(per))
    for i, c in enumerate(cols):
        ax.bar(x + (i - 2) * w, per[c] / 1000, width=w - 0.02, color=COLORS[c],
               label=LABELS.get(c, c), edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="#8a8a8a", lw=0.8)
    ax.set_xticks(x, [p.replace(" ", "\n", 1) for p in per.index], fontsize=8)
    _style(ax, "Saving vs always fixed (k EUR)")
    ax.legend(fontsize=7.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Who won, by decision period (average per mortgage)", loc="left", fontsize=10, color=TEXT)
    _save(fig, "fig4_periods.png")


def fig_margin(curve):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for n in ["No change", "Market", "GradientBoosting"]:
        c = curve[curve["strategy"] == n]
        ax.plot(c["Worst payment shock (%)"], c["Saving vs always fixed (EUR)"] / 1000, "-o",
                color=COLORS[n], lw=2, ms=5, label=LABELS[n])
        for _, r in c.iterrows():
            if r["margin"] in (0.0, 1.0):
                ax.annotate(f"m={r['margin']:.1f}", (r["Worst payment shock (%)"],
                            r["Saving vs always fixed (EUR)"] / 1000), xytext=(4, 4),
                            textcoords="offset points", fontsize=7, color=TEXT2)
    _style(ax, "Saving vs always fixed (k EUR)")
    ax.set_xlabel("Worst payment shock (%)", color=TEXT2, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Cautious households: safety margin m (pp) trades savings for safety",
                 loc="left", fontsize=10, color=TEXT)
    _save(fig, "fig5_margin.png")


FEATURE_NAMES = {
    "r1": "1-year rate level", "slope_1y_3m": "Money-market slope (1y - 3m)",
    "slope_10y_1y": "Term spread (10y - 1y)", "d3_r1": "3-month change in rate",
    "d12_r1": "12-month change in rate", "d12_y10": "12-month change in 10y yield",
    "r1_vs_5y": "Rate vs its 5-year average", "infl": "Inflation (y/y)",
    "d12_infl": "12-month change in inflation", "real_r1": "Real rate (rate - inflation)",
    "d12_unemp": "12-month change in unemployment",
}


def fig_shap(imp: pd.Series, title: str, name: str):
    imp = imp.rename(index=FEATURE_NAMES).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(imp.index, imp.values, color=COLORS["GradientBoosting"], height=0.6)
    for y, v in enumerate(imp.values):
        ax.annotate(f"{v:.2f}", (v, y), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=TEXT)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Mean |SHAP| (pp of forecast Euribor change)", color=TEXT2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    _save(fig, name)


def write_table(df: pd.DataFrame, name: str, floatfmt=".1f"):
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / f"{name}.csv")
    (C.TABLE_DIR / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))
