# Project brief: "Fixed or variable? Can AI help Spanish home buyers choose?"

*Plain-language guide to read before the manuscript. Results come later; this explains the idea and design.*

## 1. The problem (why it matters)
Every Spanish home buyer has to choose between two kinds of mortgage:
- **Fixed:** the same rate for the whole loan (for example 3%). It is safe but usually starts more expensive.
- **Variable:** **12-month Euribor + a spread** (for example Euribor + 1%), reset once a year. It is usually cheaper at the start but risky.

The choice can be worth tens of thousands of euros. Households that went variable in 2021, with Euribor at about −0.5%, saw their monthly payment jump by hundreds of euros in 2023, when Euribor passed 4%.

**Our question:** can a machine-learning model that forecasts Euribor help a household choose better than simple rules of thumb? How much money would it save, and how much risk would it avoid?

## 2. The key insight: the "breakeven"
The variable mortgage is cheaper at the start. It only loses if Euribor **rises by more than a certain amount** over the next years. We call that amount the *breakeven*:

> Variable wins unless Euribor rises by more than (fixed rate − variable rate), adjusted for the horizon.

So the whole decision is: **"Will Euribor rise more than the breakeven?"** That is what the AI forecasts.

## 3. Data (all free and public)
| What | Source | Period |
|---|---|---|
| Spanish fixed and variable mortgage rates actually offered to new borrowers | ECB statistics (MIR), Spain | 2003–2026 |
| 12-month and 3-month Euribor | ECB | 1994–2026 |
| German 10-year bond yield, euro area yield curve | ECB | 1990/2004–2026 |
| Euro area inflation and unemployment | ECB / Eurostat | 1991/1995–2026 |
| US interest rates, inflation, unemployment | FRED (US Federal Reserve) | 1953–2026 |

**Why US data?** The euro has existed only since 1999, so it has seen only about two full interest-rate cycles. US history since the 1960s has many cycles. The model learns *how rate cycles behave* from both, using the same indicators. As a check, we also train on euro data alone.

## 4. What the model looks at (11 indicators known at the decision date)
- The current Euribor level, and how much it moved in the last 3 and 12 months (momentum)
- Euribor compared with its own 5-year average (rates tend to come back)
- The 1-year vs 3-month gap: markets price expected central-bank moves here
- The 10-year vs 1-year gap (the term spread)
- Inflation and its change, and the "real rate" (Euribor minus inflation)
- The change in unemployment (business cycle)

**No look-ahead:** inflation and unemployment are used only after their real publication date (1–2 months later).

## 5. Models compared (simple to complex)
1. **Always fixed:** never take risk.
2. **Always variable:** always take the cheaper start.
3. **Naive rule ("rates won't change"):** pick whichever is cheaper today.
4. **Market forecast:** use the rate path implied by the bond market's yield curve (what professionals price).
5. **Ridge regression:** classical linear model.
6. **Random forest** and **LightGBM** (gradient-boosted trees): the AI models. LightGBM was chosen as the main model *before* looking at the results.

Plus an **oracle** that knows the future, used as the "best possible" reference.

## 6. How we test it fairly (walk-forward)
- We simulate a household deciding **every month from January 2005 to late 2022**.
- At each decision date the model is trained **only on data it could have known then**. That includes a "purge": we drop training examples whose outcome was not yet known, a subtle but important leakage trap.
- Models are re-trained every January, and settings are tuned on past data only.

## 7. How we measure success (in euros, not just accuracy)
For a **€200,000, 25-year mortgage**, we simulate the actual monthly payments over the first **5 years** (3 and 10 years as checks):
- **Interest paid** (€) and **savings vs always fixed**
- **Regret:** how much more you paid than the oracle (average and worst case)
- **Payment shock:** the largest jump in monthly payment (the household risk)
- **Hit rate:** how often the model chose the cheaper option
- **Stability:** how often the recommendation flips (like turnover)
- Statistical tests (Diebold-Mariano, block bootstrap) to check whether gains are real or luck

## 8. Robustness checks
- Different periods: pre-crisis 2005–07, crisis 2008–13, negative rates 2014–19, the 2022 shock
- Horizons of 3, 5 and 10 years
- Euro-only training (no US data)
- A different spread assumption, and a different definition of "fixed" mortgage
- A "cautious household" that only goes variable if the expected saving is large enough

## 9. Honest limitations we will discuss
- Few truly independent episodes: decisions in neighbouring months share the same future.
- Mortgage rates are averages across Spanish banks, not one bank's offer, and fees and bonuses are ignored.
- We judge over the first H years, while a fixed loan also protects the remaining years.
- Regulation: Spanish Law 5/2019 (cheap switching from variable to fixed), bank-of-Spain rules on mortgage advice, and the EU AI Act if a bank used this to advise clients.

## 10. The results in one paragraph (final)
- The simple **no-change rule** (compare today's rates through the breakeven) saved **€7,859** per €200k loan over 5 years against always fixed. That is 72% of what perfect hindsight would save.
- The main AI model (**gradient boosting**) saved **€6,716**, **significantly less** (bootstrap 95% CI of the extra interest: €205 to €2,149). No model beat the simple rule.
- **Why:** every model, and the bond market too, predicted rate rises that never came during the 2014–2021 negative-rate decade (bias of about +0.7 points). The models learned from 60 years of history that low rates go back up.
- **No one predicted 2022.** In January 2022, though, fixed cost the same as variable, so the breakeven rule chose fixed without needing any forecast.
- **Practical lesson:** the simple rule with a 0.5-point safety margin saves **€8,682** and cuts the average payment shock from 9.4% to 2.7%.
- A variant without the "rate level" features beats the rule in several designs, but it was designed after seeing the results, so it is labelled **exploratory**.

The full 2-minute script and likely professor questions are in `presentation/speaker_notes.md`.
