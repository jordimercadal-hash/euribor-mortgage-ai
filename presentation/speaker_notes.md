# Speaker notes (target: under 2 minutes, then 1 question)

Deck: the Slides artifact "Fixed or Variable? Capstone defense" (source in `presentation/deck/`).
Slides 8-9 are backup for the question round. Replace `[Your name]` on the cover.
Spoken words on slides 1-7: 223 (about 1.5 min at 150 words per minute).

## 1. Fixed or variable?

(≈12 s) Every Spanish home buyer bets on Euribor. A family that went variable in January 2022 paid almost 26,000 euros more interest over five years. Can machine learning help them choose?

## 2. The whole choice is one question: will Euribor rise more than the breakeven?

(≈13 s) The variable loan is cheaper at signing, so it only loses if Euribor rises by more than a breakeven that is known on signing day. The whole decision is one forecasting question.

## 3. A household signing a €200k, 25-year loan every month from 2005 to 2023

(≈15 s) I used ECB rates on new Spanish mortgages, trained three models on eleven indicators plus sixty years of US rate cycles, and simulated a 200,000-euro loan every month from 2005 to 2023, using only data known that day.

## 4. Every forecast expected rate rises that never came

(≈14 s) No model beat the forecast that rates stay where they are. All of them, and the bond market too, kept predicting a return to normal rates while the ECB held Euribor below zero for eight years.

## 5. In euros, the simple breakeven rule wins

(≈9 s) In euros, simply comparing today’s rates saved 7,859 euros per loan, 72 percent of perfect hindsight. My main model saved 6,716: significantly less.

## 6. Buy the insurance when it’s cheap

(≈16 s) So the value is in the framework, not the forecast. A half-point safety margin saves even more and cuts payment shocks from 9.4 to 2.7 percent. In January 2022 fixed was as cheap as variable, so the rule bought the insurance.

## 7. More history taught the model the wrong prior

(≈9 s) The lesson: more history taught the model the wrong prior. The risks are few independent episodes, bank-average data, and mortgage-advice regulation. Thank you.

## 8. The ranking holds across designs

Backup for questions. Each row is a full re-run of the walk-forward test.

## 9. The model learned mean reversion

Backup for questions. SHAP values of the final gradient-boosting model on euro-area months.

## Likely questions and short answers

**Why not just use the model's forecast accuracy?** Because the household only cares which side of the breakeven Euribor lands on. A model can have a worse RMSE and still choose well, or vice versa; I score decisions in euros.

**What is the purge and why does it matter?** The 5-year target is known only 46 months after the decision. A normal split would train on outcomes that were not yet known, which is look-ahead. Each January I train only on rows whose outcome was already observed. The same applies inside the cross-validation folds.

**Why add US data?** By 2005 the euro area had fewer than 30 observations with a known 5-year outcome, all from one cycle. US data since 1962 gives about ten cycles. Training on euro data alone removes the upward bias, but the forecasts become too noisy to help.

**Isn't the scale-free model the real answer?** Maybe, but I designed it after seeing the test results. Reporting it as the main result would be data snooping. It is a hypothesis to test on post-2023 data.

**Is the difference statistically significant?** Gradient boosting is significantly worse than the no-change rule (bootstrap 95% CI of extra interest €205 to €2,149; DM p = 0.01). Random forest and ridge are not significantly different from it. With only about five independent 5-year episodes, no strategy is significantly better than the market forecast.

**Why does the safety margin help?** The no-change forecast ignores that near zero rates can rise far more than they fall. The margin works as a risk premium for that tail. I show every margin from 0 to 1, rather than picking the best one.

**What spread do you assume?** The bank's average variable rate minus Euribor (lagged 2 months) over the previous 12 months, known at signing. A flat 1-point spread is a robustness check; there, all ML models beat the no-change rule, but always variable beats them all.

**Regulation?** Recommending a mortgage is advice under Law 5/2019 and the Banco de España transparency order (EHA/2899/2011). The EU AI Act makes creditworthiness scoring high-risk; a recommender has lighter obligations but still faces consumer-protection and model-risk rules. A transparent breakeven rule is easier to explain and audit.
