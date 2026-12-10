# Fixed or Variable? Can Machine Learning Help Spanish Households Choose a Mortgage?

**AI for Finance — Capstone Project (Type A: Free Application)** · IE University · Prof. Josep Gisbert · December 2026

Code and data: `euribor-mortgage-ai` repository (`python run_all.py` reproduces every number, table and figure).

## Abstract

<!-- abstract -->
Every Spanish home buyer must choose between a fixed-rate mortgage and a variable one indexed to 12-month Euribor. I turn that choice into a single forecasting question: will Euribor rise, on average over the loan's resets, by more than a *breakeven* that is observable on the signing date? I train ridge regression, a random forest and gradient boosting on eleven market and macro indicators, pooling 60 years of US rate cycles with euro-area data, and compare them with a no-change rule, market forward rates, the two fixed policies and a hindsight oracle. Using ECB data on the rates actually offered on new Spanish mortgages, a purged walk-forward test simulates a household signing a €200,000, 25-year loan in each of 217 months between January 2005 and January 2023, and measures the interest paid over the first five years. The simple no-change rule saves €{{saving_No change}} per loan relative to always fixed and captures {{no_change_share}}% of the hindsight-optimal savings. The pre-registered gradient-boosting model saves €{{saving_GradientBoosting}}, significantly less than the simple rule (block-bootstrap 95% CI of the shortfall: €{{boot_gb_nc_lo}} to €{{boot_gb_nc_hi}}). Its forecasts have a negative out-of-sample R² ({{r2_GradientBoosting}}%) and are biased upwards by {{bias_GradientBoosting}} percentage points: the model learned from history that low rates mean-revert, and the 2014-2021 negative-rate era had no precedent. Market forward rates show the same bias. Adding a safety margin of 0.5 points to the simple rule raises the saving to €{{m05_nc_saving}} and cuts the average payment shock from {{shock_No change}}% to {{m05_nc_shock}}%. The economic value lies in the breakeven framework, not in the forecasting model.
<!-- /abstract -->

## 1. Introduction and business problem

Spain has one of the largest stocks of variable-rate mortgages in the euro area, and the choice between fixed and variable is the largest financial bet most households ever make. For two decades the variable loan looked like the obvious choice. Then 12-month Euribor rose from −0.5% at the start of 2022 to above 4% in 2023. A household that signed a €200,000 variable mortgage in January 2022 saw its monthly payment rise from €{{case_pay_start}} to €{{case_pay_max}}; the fixed alternative would have cost €{{case_pay_fixed}} for the whole term (Section 3.4). The opposite mistake is just as expensive, but quieter: households who fixed in 2010-2014, when fixed rates were 1.5 to 3 points above variable ones, paid on average around €20,000 more interest over five years than the variable loan charged.

**Financial objective.** At each signing date *t* the household chooses the loan that minimises the interest paid over the first *H* years (main case *H* = 5), given the rates actually offered that month: a fixed rate *F*, a first-year variable rate *V*, and a reset rate of Euribor plus a spread *s* in later years. The variable loan is cheaper unless the average increase of Euribor at the future resets exceeds a **breakeven**

> b = (H·F − V)/(H − 1) − (E + s),

where *E* is today's Euribor. The breakeven is known on the signing date; only the future path of Euribor is not. The business problem is therefore a forecasting problem with an explicit economic loss: what matters is not the forecast error itself but whether the forecast falls on the correct side of *b*.

**Why machine learning, and against what.** Interest-rate dynamics are plausibly non-linear: policy rates respond to inflation asymmetrically, are bounded near zero, and mean-revert at different speeds across regimes. Tree ensembles can represent such interactions without the analyst specifying them, while ridge regression is the classical linear alternative. Machine learning has improved return prediction (Gu et al., 2020) and credit scoring (Fuster et al., 2022), but the literature also gives strong reasons for scepticism here: the random walk is notoriously hard to beat for interest rates at long horizons, and machine-learning gains in macro forecasting are concentrated in specific regimes (Coulombe et al., 2022; Bianchi et al., 2021). The test is therefore against simple benchmarks a household or a bank adviser could actually use: the **no-change rule** (forecast zero change, i.e. compare today's rates), **market forward rates** from the euro-area yield curve, **always fixed** and **always variable**. A hindsight **oracle** gives the upper bound.

**Success metrics** were fixed before the test. The primary metric is the average interest saved relative to always fixed, in euros per €200,000 loan. Risk is measured by the *payment shock*, the largest monthly payment within the horizon relative to the first payment, and by regret relative to the oracle. Secondary metrics are the hit rate, out-of-sample R² against the no-change forecast, Diebold-Mariano tests and block-bootstrap confidence intervals. Gradient boosting was declared the main model before results were produced.

## 2. Data and methodology

### 2.1 Data

All data are free and downloaded by the code (Table 1). The decision inputs are the ECB's MFI interest-rate statistics for **new Spanish mortgages**: the average rate on loans with an initial fixation above ten years (the Spanish "fixed" product) and on variable loans or loans fixed for up to one year. These are rates actually charged to households each month, not list prices. The forecast target is **12-month Euribor**, the index of virtually all Spanish variable mortgages.

<!-- table: table1_data -->

<!-- figure: fig1_rates -->

Figure 1 shows why the decision is not trivial. The fixed premium (*F* − *V*) was close to zero in 2005-2008, between 1 and 3 points in 2010-2014, and **negative** from mid-2022, when banks priced expected rate cuts into long fixed loans.

**The reset spread.** The MIR variable rate is the rate of the *first* year, which often includes a promotional discount, so it understates the contractual spread in some periods (in 2023 it was barely 0.3 points above Euribor). For later years I therefore use the average gap between the variable rate and Euribor, lagged two months, over the previous twelve months, a figure known at signing. A constant 1-point spread is a robustness check. Variable rates reset annually to Euribor published two months earlier, as in Spanish contracts, and are floored at zero, as Spanish courts require.

### 2.2 Features, target and look-ahead bias

The models see eleven indicators, all known at the end of the decision month: the 1-year rate and its 3- and 12-month changes; its gap to its own 5-year average; the money-market slope (1-year minus 3-month), where markets price imminent policy moves; the term spread (10-year minus 1-year) and its 12-month change; inflation, its 12-month change and the real 1-year rate; and the 12-month change in unemployment. Inflation and unemployment enter with one- and two-month publication lags. All features are changes, spreads or rates, which keeps them close to stationary; the two level variables (the rate and the real rate) are discussed below.

The **target** is the average change of the 1-year rate at the future resets, *y* = mean over k = 1…H−1 of [r(t+12k−2) − r(t)]. With *H* = 5 it is observed only 46 months after the decision. This creates the subtle leakage trap of this problem. A naive split would train on rows whose outcome was not yet known at the decision date. I therefore **purge** every training set: a row enters only if its label month precedes the training date. Unit tests verify that features do not change when future data are altered, that publication lags hold and that the purge works.

**Why US data.** The euro area has existed only since 1999, so by 2005 fewer than 30 euro observations have a known five-year outcome, all from one cycle. I pool the euro data with US data from 1962, the 1-year and 3-month Treasury rates, the 10-year yield, CPI and unemployment, built with identical definitions. The models thus learn how rate cycles behave from about ten complete cycles. Euro-only training is a robustness check.

### 2.3 Models and validation

Three models predict *y*: ridge regression (standardised features), a random forest (300 trees) and histogram gradient boosting, the same algorithm as LightGBM, as implemented in scikit-learn. **Walk-forward protocol:** every January from 2005 to 2023, each model is re-tuned and re-fitted on the purged history and then forecasts each month of that year. Hyper-parameters are chosen by an expanding-window cross-validation with three folds over the last 30% of the training dates, with the same purge inside each fold. The grids, summarised in Table A1, deliberately favour shallow, heavily regularised models, because the effective sample is small.

The **market benchmark** converts the AAA euro-area yield curve into one-year forward rates, *f*ₖ = (k+1)·zₖ₊₁ − k·zₖ, and forecasts the average change of the forwards relative to the one-year spot rate. Working in changes removes the level gap between AAA yields and Euribor. A forecast becomes a decision through the breakeven: the household goes variable if the forecast is below *b*. Interest is then computed by exact monthly simulation of a French-amortisation loan.

## 3. Empirical results

### 3.1 Forecast accuracy

<!-- table: table2_forecasts -->

No model beats the no-change forecast (Table 2). All out-of-sample R² values are negative, from {{r2_RandomForest}}% for the random forest to {{r2_Ridge}}% for ridge, and the main model is significantly *worse* than no change (DM p = {{dm_gb}}). The reason is visible in the bias column: every forecast, including the market's, predicted Euribor rises that did not happen, by {{bias_RandomForest}} to {{bias_Ridge}} points on average. Figure 2 shows when. From 2009 to 2021 the models kept forecasting a return towards "normal" rates while Euribor fell below zero and stayed there.

<!-- figure: fig2_breakeven -->

### 3.2 The money result

<!-- table: table3_decisions -->

Table 3 translates forecasts into euros. Taking the variable loan was the cheaper choice in hindsight in {{share_oracle}}% of the months, so **always variable** saved €{{saving_Always variable}} per loan against always fixed. It did so at the cost of the largest payment shocks: up to €{{worst_var_eur}} more per month. The **no-change rule**, which simply compares today's fixed and variable rates through the breakeven, does better on both counts. It saves €{{saving_No change}}, has the highest hit rate of any implementable strategy ({{hit_No change}}%) and recovers {{no_change_share}}% of the oracle's €{{saving_Oracle}}.

The machine-learning models save between €{{saving_Ridge}} (ridge) and €{{saving_RandomForest}} (random forest); the main gradient-boosting model saves €{{saving_GradientBoosting}}. Figure 3 places every strategy on a risk-return map. Gradient boosting and the random forest are *dominated* by the no-change rule: they take about the same payment risk (average shock {{shock_GradientBoosting}}% and {{shock_RandomForest}}% against {{shock_No change}}%) and save less. Ridge and the market forecast choose fixed more often because of their upward bias, so they have lower average shocks ({{shock_Ridge}}% and {{shock_Market}}%) but cost €{{gap_ridge}} and €{{gap_market}} more in interest. Section 3.5 shows that the same risk reduction can be bought more cheaply.

<!-- figure: fig3_risk_return -->

<!-- table: table6_bootstrap -->

Table 6 quantifies the uncertainty. Consecutive decisions share most of their future, so the sample holds only about five independent five-year episodes, and the block bootstrap resamples 46-month blocks to respect that. Gradient boosting paid €{{boot_gb_nc}} more interest per loan than the no-change rule, with a 95% interval of €{{boot_gb_nc_lo}} to €{{boot_gb_nc_hi}}: the main model is **significantly worse** than the simple rule. The random forest and ridge shortfalls are not significant, and no model is significantly better than the market forecast or than always variable.

### 3.3 Robustness across periods and designs

<!-- table: table4_periods -->

<!-- figure: fig4_periods -->

The period breakdown (Table 4, Figure 4) explains where money was made and lost. In 2008-2013 variable loans saved more than €20,000 per loan, and every strategy that leaned variable won. The decisive period is 2020-2022. Always variable lost €{{p2022_var}} per loan, and the no-change rule cut that loss to €{{p2022_nc}} by switching to fixed as soon as fixed became cheaper in 2022. Gradient boosting lost €{{p2022_gb}} and the random forest €{{p2022_rf}}. **No model anticipated the 2022 inflation shock in time.** Ridge lost least (€{{p2022_ridge}}) only because it had been biased towards fixed throughout, which also cost it money in 2014-2019.

<!-- table: table5_robustness -->

Table 5 repeats the whole walk-forward experiment under alternative designs. The no-change rule beats the main gradient-boosting model in five of the six specifications. The exception is a flat 1-point reset spread, where all three ML models edge past the no-change rule (by €{{const_gb_gap}} for gradient boosting) but always variable is better than all of them. At three years the market forecast and the no-change rule are tied. At ten years the upward bias becomes severe: ridge picks fixed for every decision, and always variable is the best strategy because the low-rate decade dominates. Training on euro data alone removes the bias but leaves the forecasts too noisy to help, and defining "fixed" as any fixation above one year does not change the conclusion.

**A diagnostic, not a result.** The error analysis points to the two level features, the rate itself and the real rate, as the channel through which the models learned "low rates must rise" from US history. I dropped them, a change designed *after* seeing the main results, and re-ran every specification (Table 5, rows marked [Exploratory]). The upward bias largely disappears, and all three models beat the no-change rule at the five-year horizon (ridge €{{sf_ridge}} against €{{saving_No change}}). With a flat spread they also beat always variable. They tie at three years, beat the no-change rule but not always variable at ten years, and are no better with the alternative fixed-rate definition or with euro-only training. This is encouraging, but the variant was chosen with knowledge of the test data, so I treat it as a hypothesis for validation on future data, not as evidence.

### 3.4 Case study: January 2022

In January 2022 Euribor was {{case_e}}%, the fixed rate {{case_f}}% and the first-year variable rate {{case_v}}%. Fixed cost almost nothing extra, so the breakeven was close to zero. Over five years the variable loan cost €{{case_extra}} more in interest, and its monthly payment rose from €{{case_pay_start}} to €{{case_pay_max}}. The no-change rule chose {{case_nc}}, gradient boosting {{case_gb}}, the market forward curve {{case_mkt}} and the random forest {{case_rf}}. The right answer came from the *breakeven*, not from foresight. When fixed insurance is nearly free, a household should buy it, whatever the forecast. This is the most practical lesson of the study.

### 3.5 Interpretation and cautious households

<!-- table: table8_shap -->

SHAP values (Table 8, Figure 6) show what drives the gradient-boosting forecast: the real 1-year rate (a higher real rate lowers the forecast), the gap between the rate and its 5-year average (mean reversion), the money-market slope (when markets price hikes, the model forecasts rises) and the rate level. The model behaves like a mean-reversion and momentum rule: rates far below their 5-year average, or below inflation, are expected to rise. Economically this is sensible over sixty years of history. It failed in the euro area because the ECB held rates below zero for eight years.

<!-- figure: fig6_shap -->

Households are not risk-neutral. Table 7 and Figure 5 add a safety margin *m*: go variable only if its predicted average rate is at least *m* points below the fixed rate. The no-change rule improves on *both* dimensions at moderate margins. With *m* = 0.5 it saves €{{m05_nc_saving}}, more than with no margin, and its average payment shock falls from {{shock_No change}}% to {{m05_nc_shock}}%. With *m* = 1 the worst shock in the whole sample falls to {{m10_nc_worst}}% while it still saves €{{m10_nc_saving}}. The margin works because the zero-change forecast ignores an asymmetry: near the zero bound, rates can rise much more than they can fall. The margin acts as a simple risk premium for that tail. The ML models gain nothing from it, and their worst shocks stay above 50% at every margin. Because every margin is shown, rather than the best one selected, the comparison is not a product of tuning on the test data. Still, the size of the gain should be read as indicative.

<!-- table: table7_margin -->

<!-- figure: fig5_margin -->

## 4. Conclusion and implementation risks

The project set out to test whether machine learning can improve the most important financial decision of a Spanish household. The answer is clearly negative for the forecasting model and clearly positive for the decision framework. Expressing the choice as "will Euribor rise by more than the breakeven?" and answering it with today's rates captures about {{no_change_share}}% of the hindsight-optimal saving, roughly €{{saving_No change}} per €200,000 over five years against always fixed, with smaller payment shocks than always variable. With a half-point safety margin it saves more and cuts the average payment shock to {{m05_nc_shock}}%. Tree ensembles trained on 60 years of rate history did not improve on it, because the euro area's negative-rate decade lay outside anything the training data contained. That is a general lesson for AI in finance: more data from other regimes can teach a model the wrong prior.

**Implementation risks.**

- **Overfitting and data snooping.** The effective sample is about five independent episodes. Any model selected after looking at the results, including the scale-free variant, would appear to work by construction. Only the pre-declared specification is reported as the result.
- **Data limitations.** MIR rates are averages across banks and exclude fees, bundled products and promotional conditions, so an individual offer can differ. Macro series are final vintages rather than real-time data, a mild form of look-ahead that, if anything, favours the models. The evaluation covers the first H years only, while a fixed loan also insures the remaining term. Under Law 5/2019, switching from variable to fixed is cheap, which makes the variable loan's risk partly reversible.
- **Computational cost** is negligible: the whole study re-runs in about 15 minutes on a laptop.
- **Regulation.** A bank or comparison site using such a model to recommend a mortgage would be giving advice under Spanish Law 5/2019 and Banco de España transparency rules (Orden EHA/2899/2011). It would need to explain recommendations and test their suitability. Under the EU AI Act, systems that evaluate natural persons for credit are high-risk. A product-recommendation tool is less clearly covered, but would still face consumer-protection duties and model-risk governance. The breakeven rule has a practical advantage here: it is transparent and auditable.

Future work should re-test the scale-free model on new data from 2023 onwards, add real-time data vintages and model a household that can switch from variable to fixed under Law 5/2019.

## References

Bianchi, D., Büchner, M., & Tamoni, A. (2021). Bond risk premiums with machine learning. *Review of Financial Studies*, 34(2), 1046-1089.

Coulombe, P. G., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics*, 37(5), 920-964.

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.

Fuster, A., Goldsmith-Pinkham, P., Ramadorai, T., & Walther, A. (2022). Predictably unequal? The effects of machine learning on credit markets. *Journal of Finance*, 77(1), 5-47.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223-2273.

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.

## Use of generative AI

Claude (Anthropic) was used as a coding and drafting assistant: to write and test the Python pipeline, to produce figures and to draft and edit the text. All design choices, results and interpretations were reviewed by the author, who takes full responsibility for the content.

## Annex

<!-- table: tableA1_hyperparameters -->
