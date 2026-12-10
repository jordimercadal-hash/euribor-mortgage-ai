# Fixed or Variable? Can Machine Learning Help Spanish Households Choose a Mortgage?

Capstone project, *AI for Finance* (IE University, Prof. Josep Gisbert). **Type A: free application.**

* **Manuscript:** [manuscript/manuscript.pdf](manuscript/manuscript.pdf) (Word: [manuscriptJordi.docx](manuscript/manuscriptJordi.docx);
  text source: [manuscript_template.md](manuscript/manuscript_template.md), numbers filled in from `results/`)
* **Plain-language brief:** [PROJECT_BRIEF.md](PROJECT_BRIEF.md)
* **Presentation:** [Mercadal_Jordi_Capstone_Presentation.pptx](presentation/Mercadal_Jordi_Capstone_Presentation.pptx), [Fixed_or_Variable_defense.pptx](presentation/Fixed_or_Variable_defense.pptx) and [speaker notes with likely questions](presentation/speaker_notes.md)
* **Notebook:** [notebooks/reproduce.ipynb](notebooks/reproduce.ipynb) runs everything (locally or on Colab)

## The question

A Spanish household choosing a mortgage bets on Euribor. The variable loan is cheaper unless
Euribor rises, on average over the future annual resets, by more than a **breakeven** that is known
on the signing date. The project tests whether machine-learning forecasts of Euribor (ridge,
random forest, gradient boosting, trained on euro-area plus 60 years of US rate cycles) help a
household choose better than simple rules, in euros, for a €200,000, 25-year loan over the
first 5 years.

## Main findings

* The **no-change rule** (compare today's rates through the breakeven) captures about 72% of the
  hindsight-optimal saving against always fixed.
* The pre-registered **gradient-boosting model does not beat it**. It is significantly worse in the
  block bootstrap, and every model, the bond market's forward rates included, over-predicted Euribor
  rises during the negative-rate decade (negative out-of-sample R²).
* A **0.5-point safety margin** makes the simple rule both cheaper and much safer (smaller payment
  shocks). The ML models do not benefit from a margin.
* A post-hoc variant without rate-level features beats the simple rule in several designs. It is
  reported as **exploratory**, because it was designed after seeing the test results.

## How to reproduce

```bash
git clone https://github.com/jordimercadal-hash/euribor-mortgage-ai.git && cd euribor-mortgage-ai
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 12 tests: look-ahead, purging, mortgage maths (1 s)
python run_all.py                         # all experiments, tables, figures (~20 min first time; seconds with the cached experiments)
python manuscript/build_manuscript.py     # manuscript.md / .pdf / .docx with numbers from results/
```

`run_all.py` uses the raw data cached in `data/raw/` (download dates in `data/raw/MANIFEST.json`).
Use `--refresh` to re-download the latest data, or `--rerun` to ignore cached experiments in
`data/processed/`. All randomness is seeded (`config.SEED`), and predictions are single-threaded,
so re-runs give identical numbers.

## Data (all free, no registration)

| Source | Series |
|---|---|
| ECB Data Portal, MFI interest rate statistics (MIR) | Spanish new mortgages: variable or fixed up to 1 year; fixed over 10 years; fixed over 1 year |
| ECB Data Portal (FM, IRS, HICP, LFSI, YC) | 12M and 3M Euribor, German 10y yield, euro area HICP, unemployment, AAA yield curve |
| FRED (St. Louis Fed) | US 1y and 10y Treasury, 3M T-bill, CPI, unemployment |

## Repository layout

```
run_all.py                  one command: data -> experiments -> tables -> figures -> key_numbers.json
src/euribor_ai/
  config.py                 every assumption (loan size, horizon, lags, seeds, series codes)
  data.py                   download + cache raw series, monthly alignment
  features.py               11 features with publication lags, target, purge dates, market forecast
  models.py                 ridge / random forest / gradient boosting, purged walk-forward + inner CV
  mortgage.py               exact monthly annuity simulation (fixed and annually-reset variable)
  backtest.py               breakeven decision rule, euro metrics, Diebold-Mariano, block bootstrap
  experiment.py             one specification end to end
  report.py                 figures and tables
tests/test_core.py          look-ahead, publication lags, purging, mortgage maths, decision rule
results/tables, results/figures, results/key_numbers.json
manuscript/                 template, build script, PDF and DOCX
```

## Design choices that guard against common pitfalls

* **Look-ahead:** inflation and unemployment are lagged by their publication delay. The 5-year
  target is known only 46 months after the decision, so every training set (including inner
  cross-validation folds) is **purged** of rows whose outcome was not yet known. Tests check both.
* **Pre-registration:** gradient boosting was declared the main model, and the 5-year horizon the
  main case, before results were produced. Everything else is a robustness check, and the
  scale-free variant is labelled exploratory.
* **Economic evaluation:** decisions are scored by exact interest paid and payment shocks, not by
  forecast accuracy alone.

## Use of generative AI

Claude (Anthropic) assisted with code, figures and drafting. All results were checked by the author.
