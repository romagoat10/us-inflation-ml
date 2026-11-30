# Experiment log

Every experiment in this project, in the order it was run. Each entry gives why it was run, what changed from the one before, what it found, and what it led to. Nothing was deleted: the results of every run are kept in `results/`.

| # | Experiment | Data | Results folder |
|---|---|---|---|
| 0 | Kazakhstan pilot | IMF CPI, 2010–2025 | separate repo: [-kazakhstan-inflation-ml](https://github.com/romagoat10/-kazakhstan-inflation-ml) |
| 1 | Trees predict the level | 21 US series (DBnomics) | `results/levels/` |
| 2 | Trees predict the change | 21 US series | `results/change/` |
| 3 | Fairness check with a linear AR12 | 21 US series | `results/change/ar12_check.csv` |
| 4 | Base-effect benchmark (RW-B) | 21 US series | `results/change/base_effect.csv` |
| 5 | **Confirmatory run** | full FRED-MD (126 series) | `results/fredmd_change/` |
| 6 | Robustness: FRED-MD factor step | full FRED-MD | `results/fredmd_change_em/` |
| 7 | Follow-up: forecast monthly rates | full FRED-MD | `results/fredmd_monthly_em/` |
| 8 | Real-time data (historical vintages) | 317 FRED-MD vintages | `results/realtime/` |

Experiments 1–4 are **exploratory**: they shaped the design. Experiment 5 is **confirmatory**: the design was written down in [DESIGN.md](DESIGN.md) before it was run, and it was run once. Experiments 6–8 were added afterwards, and they are labeled as such.

---

## 0. Kazakhstan pilot

- **Why:** a first test of the idea that machine learning can forecast inflation better than traditional models.
- **What:** random walk, AR, gradient boosting, and gradient boosting with the exchange rate and oil prices, for Kazakhstan's CPI, forecasts from 2010.
- **Found:** gradient boosting and AR beat the random walk by about 10–25%, but only 1 of 24 comparisons was significant. The exchange rate and oil did not help.
- **Led to:** too little data to say much. Move to the US, where there are more than 25 years of forecasts to test.

## 1. Trees predict the level of inflation

- **Why:** the first US run, with the simplest setup.
- **What:** 21 US series from DBnomics; the tree models predict the level of 12-month inflation h months ahead.
- **Found:** the trees were **2–3 times worse** than the random walk at 1 month (gradient boosting 2.31 in 2008–19). Two reasons: trees cannot add up 12 monthly rates, and they cannot predict values outside the training range, such as the 2009 deflation.
- **Led to:** make the trees predict the change from today's inflation instead, which is standard in the forecasting literature. This run is kept, so the switch is visible.

## 2. Trees predict the change

- **Why:** to fix the problem found in experiment 1.
- **What:** same data and models; the trees now predict the change π(t+h) − π(t), which is added back to today's rate.
- **Found:** every model that uses the last 12 monthly rates beat the random walk by **20–45% at 1–3 months**, significantly at 1 month.
- **Led to:** the gains looked too good. A fair linear model with the same inputs was needed before crediting machine learning.

## 3. Fairness check: linear AR12

- **Why:** to check whether the gain comes from machine learning or only from the inputs.
- **What:** a linear regression on today's inflation and the last 12 monthly rates (AR12), with the same inputs as the trees.
- **Found:** **AR12 was as accurate as the trees at 1–6 months.** Machine learning was never significantly better than AR12 there. The one exception was 12 months ahead in 2000–07, where GB+F was 27% better than AR12 (p < 0.001).
- **Led to:** the hypothesis that the short-horizon gain is the **base effect**: part of the coming change in 12-month inflation is already known, because old monthly rates drop out of the 12-month window. Any model that sees those rates gets this for free.

## 4. Base-effect benchmark (RW-B)

- **Why:** to measure the base effect directly.
- **What:** a new benchmark, RW-B: the random walk minus the base effect, plus the recent average monthly rate. No estimation at all. At 12 months it equals the random walk.
- **Found:** RW-B alone was **20–35% better than the random walk** at 1–3 months. Before 2020, no model beat RW-B at 1–6 months. After 2020, gradient boosting beat it by 12–14% at 3 and 6 months, but AR12 did equally well.
- **Led to:** a clear question that could be tested properly. It was written down in [DESIGN.md](DESIGN.md) (question, benchmarks, measures, settings) before the confirmatory run.

## 5. Confirmatory run on FRED-MD

- **Why:** experiments 1–4 had shaped the design, so they could not confirm it. A new, larger dataset and a fixed design were needed.
- **What:** the same code and settings on the full FRED-MD panel (126 series, October 2026 vintage), run once.
- **Found:**
  - RW-B is 20–35% better than the random walk at 1–3 months.
  - **No machine learning model is significantly better than RW-B** in any horizon and period after the Holm correction, except gradient boosting at 3 months after 2020 (0.86, p = 0.006). AR12 is equally accurate there (0.86).
  - **The 12-month machine learning win from experiment 3 did not replicate** (0.96, p = 0.61).
  - The 126 series did not help: the factor-augmented models were often worse.
- **Led to:** the main result of the paper. One open concern: the factor step was simple (mean-filled gaps, no outlier treatment), so the weak factor results might be the method's fault.

## 6. Robustness: FRED-MD factor step

- **Why:** to answer the concern from experiment 5.
- **What:** the factor treatment recommended by McCracken and Ng (2016): outliers more than 10 interquartile ranges from the median are removed, gaps are filled with the EM algorithm, and the most recent months are handled by least squares. Everything else is unchanged.
- **Found:** 162 outliers removed by 2025, 80 of them in 2020–21. After 2020, the factor model's error fell by 16–23% and GB+F's by up to 12%. Before 2020 nothing changed by more than 0.04. **The main conclusions did not change.**
- **Led to:** the weak factor results are not caused by the outlier and missing-value treatment.

---

## 7. Follow-up: forecast monthly inflation and add it up

- **Why:** the direct models have to learn the base effect, which may handicap the trees. Medeiros et al. (2021) forecast monthly inflation instead, so this is a fairer test of machine learning and a direct link to their paper.
- **What:** each model forecasts the monthly rate 1 to 12 months ahead (one direct model per month), with the same inputs, settings and FRED-MD factor step as experiment 6. The forecasts are combined with the months already known into 12-month inflation, so every model has the base effect built in. Check: with perfect monthly forecasts the combination reproduces 12-month inflation exactly. Script: `monthly.py`.
- **Found:**
  - The tree models beat RW-B significantly in 8 of 48 cells: at 1, 3 and 6 months in 2000–07 (gains of 10–17%) and at 3 months after 2020 (12–13%). None is significantly worse.
  - The linear model in the same setup (AR-m) never beats RW-B significantly and is within 3% of AR12, so the gain is specific to machine learning.
  - Forecasting monthly rates makes gradient boosting 10–12% more accurate than the direct version before 2020.
  - Nothing is significant in 2008–19 or at 12 months.
- **Led to:** a possible real ML edge of 10–17% in some periods. It was found after the main run, so it had to be tested on new data (experiment 8).

---

## 8. Real-time data (historical FRED-MD vintages)

- **Why:** every earlier experiment uses one FRED-MD file from October 2026, so the models see data revised years later. A forecaster in 2005 only had the 2005 data. Real-time data is also new data for the result of experiment 7.
- **What:** 317 monthly FRED-MD vintages (August 1999 to December 2025). The forecast made at month t uses the vintage dated t+1, the first that contains month t. Models are refit every 3 months on that date's vintage with the same settings and FRED-MD factor step; factor loadings from the refit vintage are applied to each month's own vintage. RW and RW-B use real-time CPI too. Outcomes come from the October 2026 vintage. 311 origins, 2000-01 to 2025-11; October 2025 is skipped (its CPI was never published). Nine models (GB+X left out), Holm across all nine. Script: `realtime.py`, results in `results/realtime/`.
- **Found:**
  - The base effect holds: RW-B is 18–28% better than the random walk at 1 and 3 months in every period (20–35% with revised data).
  - Direct models look the same as before: GB at 3 months after 2020 is still the only significant win (0.87), and AR12 is almost as good (0.88).
  - The monthly-rate gain mostly disappears. In 2000–07 the trees are only 2–7% better than RW-B at 1 and 3 months (10–17% with revised data). Only 1 of 48 monthly-rate cells is still significant (RF-m+F at 1 month in 2000–07, 0.93), also with Holm over the four monthly models only, as in experiment 7.
  - After 2020 the trees are still 8–23% better than RW-B, but with about 70–80 forecasts nothing is significant, and the linear AR-m is close (0.83–0.89).
- **Led to:** the final conclusion. Machine learning's edge over the random walk is mostly the base effect, and the small extra gain from forecasting monthly rates does not hold up reliably in real time.

## 9. Robustness: other price indexes (PCE and CPI less food)

- **Why:** every earlier experiment forecasts headline CPI. The Fed targets PCE inflation, and a reader may ask whether the result is specific to CPI.
- **What:** experiments 6 and 7 repeated with the PCE price index (PCEPI) and CPI less food (CPIULFSL) as the target; headline CPI stays in the panel as a predictor. FRED-MD has no core CPI or core PCE. Set `$env:US_PRICE = "PCEPI"` (or `"CPIULFSL"`) and run `forecast.py`, `ar12_check.py`, `base_effect.py` and `monthly.py`; results in `results/fredmd_change_em_PCEPI/`, `results/fredmd_monthly_em_PCEPI/` and the `_CPIULFSL` folders.
- **Found:**
  - The base effect is the same: RW-B is 20–35% better than the random walk at 1 and 3 months for both indexes.
  - No direct model is significantly better than RW-B anywhere. GB at 3 months after 2020 (the one CPI win, 0.86) is 0.93 for both; AR12 is about as good (0.86–0.92 after 2020 at 1–3 months).
  - Monthly-rate models: 3 of 48 cells significant for PCE and 2 for CPI less food (8 for CPI).
- **Led to:** the main finding does not depend on the price index; the small extra ML gain is weakest outside headline CPI.

## 10. Robustness: a test for nested models (Clark–West)

- **Why:** RW-B is a fixed linear combination of the last 12 monthly rates, so the linear AR12 and AR-m contain it exactly (and the trees approximately). The two-sided Diebold–Mariano test then rejects too rarely (Clark and West, 2007). This was the main weakness of the tests listed in the paper.
- **What:** the one-sided Clark–West test against RW-B on every saved forecast (direct, monthly, three price indexes, real time), same Holm groups as before; also a direct DM test of the three monthly-rate tree models against the linear AR-m. Script: `clark_west.py`, results in `results/clark_west/`. No model is refit.
- **Found:**
  - Many more cells are significant, for linear and tree models alike. Monthly-rate setup, CPI: AR-m 6 of 12 cells, trees 26 of 36 (DM: 0 and 8). Many of the gains are small (as little as 1–6%).
  - Trees vs AR-m: significantly better in 5 of 36 cells for CPI (all 2000–07, 3–12 months), 0 for PCE, CPI less food and real time.
- **Led to:** RW-B can be improved upon, but mostly by using the monthly rates, which a linear model does as well. The main conclusion stands.

## 11. Robustness: LASSO and ridge on the whole panel

- **Why:** the trees differ from AR12/AR-m in two ways: they see the whole panel, and they are nonlinear. A linear model with all the inputs separates the two.
- **What:** LASSO and ridge on every transformed FRED-MD series (outliers removed, >10% missing dropped), the last 12 monthly rates and pi12 (about 135 inputs), standardized with training-window statistics. Direct (change in pi12) and monthly-rate (LASSO-m, Ridge-m) versions. Penalty chosen at each refit by 5-fold time-series cross-validation on the training window only. Revised data, CPI. Script: `lasso_ridge.py` (`US_DATA=fredmd`, `US_FACTORS=em`), results in `results/fredmd_lasso_ridge_em/`. About 50 minutes.
- **Found:**
  - 1 month: 8–19% better than RW-B (monthly-rate trees 9–12%). 3 months after 2020: all four significantly better than RW-B (0.79–0.85). Ridge-m also at 1 month in 2000–07 (0.85).
  - 6 and 12 months before 2020: worse than RW-B (direct 3–27%, monthly-rate 2–19%).
  - Trees beat LASSO-m/Ridge-m in 7 of 36 comparisons, all 2000–07 at 3–12 months; nowhere else. LASSO/ridge beat AR12/AR-m in only 1 of 48.
- **Led to:** the short-horizon gain over RW-B is not nonlinearity; the trees' nonlinear edge is limited to 3–12 months in 2000–07 with revised data.

## 12. Model confidence set and fluctuation test

- **Why:** the earlier tests compare one model with RW-B in fixed periods. These compare all models at once (Hansen, Lunde and Nason, 2011) and look for changes over time (Giacomini and Rossi, 2010).
- **What:** MCS at 90% for each horizon and period (squared loss, Tmax statistic, moving-block bootstrap with 12-month blocks, 2,000 draws), with all 18 revised-data models and the 11 real-time models. Fluctuation test against RW-B: DM statistic in rolling 60-month windows over 308 forecasts, scaled by the full-sample Newey-West variance; two-sided 5% critical value 3.21, simulated. Script: `mcs_fluctuation.py`, results in `results/mcs_fluctuation/`. No model is refit; runs in seconds.
- **Found:**
  - RW-B is in the MCS in all 12 cells, revised and real time, as are AR12 and AR-m. The plain RW is excluded in 5 of 12 revised cells (all at 1 and 3 months) and 3 real-time cells. Sets are large (12–18 of 18; 7–11 of 11).
  - Fluctuation: no model is ever significantly worse than RW-B; nothing at 12 months. All significant gains come from windows containing 2008–09 (12-month CPI inflation 5.5% in July 2008, −2.0% in July 2009): RF-m+F at 1, 3, 6 months, GB-m at 1, 3, and AR12, AR-m, Ridge-m at 1 month. After 2020 models approach but never cross the band.
- **Led to:** the ML gain over RW-B is one episode, not a steady edge, and at 1 month linear models share it.

## 13. Tuned trees

- **Why:** the tree settings were chosen once and never tuned; the trees might just be badly set.
- **What:** grids tuned on 1985–99 only (origins 1985-01 to 1999-12, targets ≤ 1999-12, refit every 12 months): GB 18 settings (learning rate 0.01/0.03/0.1, depth 2/3/4, 300/800 trees), RF 9 settings (min leaf 1/5/20, max features 0.33/0.5/1.0). Score: RMSE relative to RW-B averaged over the four horizons. The best setting per family (GB, RF+F, GB-m, RF-m+F; GB's also for GB+F, GB-m's for GB-m+F) run once on 2000–2026 as before. Script: `tune_trees.py`, results in `results/fredmd_tuned_em/`. About 2 hours.
- **Found:**
  - Chosen: GB learning rate 0.01, depth 2, 800 trees; GB-m 0.01, depth 2, 300 trees; RF+F leaf 1, all inputs; RF-m+F leaf 5, a third of inputs. In 1985–99 only RF-m+F beat RW-B (0.96); direct GB was 17–26% worse.
  - 2000–2026: tuned ÷ untuned between 0.89 and 1.05, never significantly better, significantly worse in 4 of 72 (by 3–5%). Tuned models beat RW-B significantly in 7 of 72 cells, mostly the same cells as before; tuned monthly-rate trees beat AR-m only at 6 and 12 months in 2000–07.
- **Led to:** the results do not depend on the tree settings.

## 14. Further checks

- **Why:** answer weaknesses noted in a read-through: Holm only within cells, outcomes revised rather than first releases, tuning by average over horizons, and the approximation behind the base effect.
- **What:** on saved forecasts only (`extra_checks.py`, results in `results/extra_checks/`): Holm across every horizon, period and model of a comparison; real-time forecasts scored against first-release 12-month inflation (vintage dated target + 1); best tuning setting per horizon vs the chosen one; RW-B given the true future monthly rates.
- **Found:**
  - Holm across all cells: direct 0 of 96 (GB at 3 months after 2020 drops out), monthly-rate 4 of 48 (RF-m+F at 1, 3, 6 months and GB-m at 3 months, all 2000–07), real time 0 of 108.
  - First releases: RW-B 17–30% better than RW at 1–3 months; the same two real-time cells significant.
  - Per-horizon tuning lowers the 1985–99 RMSE by at most 1.3% (4.9% for direct GB at 12 months).
  - Approximation error RMSE 0.013–0.046 pp, under 0.2% of RW-B's MSE.
- **Led to:** the conclusion stands; the one direct-model win is not robust to a correction across all cells.

## 15. Two explanations tested

- **Why:** the paper reported two results without explaining them: FAAR is worse than RW-B everywhere, and the trees' significant gains come from 2008–09.
- **What:** `explain.py` (results in `results/explain/`). (1) Linear variants with the pre-specified data and refits: AR, AR12, FAAR, FAAR12 (12 lags + 5 factors), FAAR12 with 1 or 2 factors. (2) On the saved monthly-rate forecasts, the squared-error gain over RW-B split by target month and by the gap at the origin between the mean of the last 3 and the last 12 monthly rates.
- **Found:**
  - AR and FAAR see only 3 monthly rates and cannot compute the base effect: AR is 26–61% worse than RW-B at 1 month, AR12 6–13% better. FAAR12 is within 8% of AR12 at 1–3 months before 2020 (significantly better at 1 month in 2000–07, 0.92, p = 0.004); after 2020 the simple factors hurt (21–47% worse than AR12, not significant), and fewer factors do not help.
  - Jul 2008–Dec 2009 (6% of target months) gives 38–50% of the 1-month gain over RW-B of AR-m, GB-m, RF-m+F and Ridge-m, and 32–47% of the 3-month gain of the trees and Ridge-m. Monthly CPI fell 0.9% (Oct 2008) and 1.8% (Nov 2008); RW-B, which assumes the 12-month average, forecast 3.25% for Nov 2008 against 1.10% (models 2.2–2.9%). In the top 10% of gap months the models are 13–24% better than RW-B at 1 month, 8–13% otherwise.
- **Led to:** both results have a mechanical explanation; why the trees gain more than AR-m at 3–6 months remains open.

## 16. How much of each model's gain is the base effect

- **Why:** make the novelty concrete. RW-B has no parameters, so a model's gain over RW splits into the gain of RW-B over RW (arithmetic) and the model's gain over RW-B (learned).
- **What:** share = [MSE(RW) − MSE(RW-B)] / [MSE(RW) − MSE(model)] on saved forecasts, 2000–2026 and by period, 1–6 months, revised and real time. Script: `base_effect_share.py`, results in `results/base_effect_share/`.
- **Found:** direct GB 99% at 1, 3 and 6 months; monthly-rate trees 79–87% at 1–3 months and 64–75% at 6 months; real time 80–87% at 1–3 months. Direct trees with factors are above 100% at 3–6 months (worse than RW-B).
- **Led to:** Section 3.1 and Appendix B; the headline number for the paper.

---

## Next experiments (planned, not run yet)

1. A small neural network, tuned on a hold-out period before 2000.
2. Core CPI and core PCE (not in FRED-MD; they would need separate BLS/BEA data).
3. The same test for the UK and Kazakhstan.
