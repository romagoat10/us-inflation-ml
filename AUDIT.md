# Code audit and reproduction check (1 December 2026)

## Reproduction

The repository was cloned fresh from GitHub (commit `b7ede80`) and the core experiments were re-run from scratch. The only file copied over by hand was `data/vintages/` (292 MB, too large for git). The runs were:

| Script | Settings | Time |
|---|---|---|
| `forecast.py`, `ar12_check.py`, `base_effect.py` | `US_DATA=fredmd` | 16 min |
| `forecast.py`, `ar12_check.py`, `base_effect.py`, `monthly.py` | `US_DATA=fredmd`, `US_FACTORS=em` | 45 min |
| `realtime.py` | `US_DATA=fredmd` | 42 min |

Every CSV in the four main results folders was compared with the saved version:

| Results folder | Files | Largest difference |
|---|---|---|
| `results/fredmd_change/` | 8 | 0 |
| `results/fredmd_change_em/` | 8 | 0 |
| `results/fredmd_monthly_em/` | 9 | 0 |
| `results/realtime/` | 6 | 0 |

All 31 files match exactly. The later experiments (`tune_trees.py`, `extra_checks.py`, `explain.py`, `base_effect_share.py`) read these saved forecasts, so they rest on numbers that reproduce.

## Audit

The code was read against the method described in the paper. No errors were found.

- **No look-ahead.** A training pair (t, t+h) is used only when t+h is at or before the forecast origin. Factors, standardization and cross-validation use only data up to the origin.
- **RW-B and the monthly combine.** RW-B = π(t) − B + h·m̄12, as in Section 3. Monthly forecasts are combined into the 12-month rate by exact compounding over the 12 − h months already known.
- **Real time.** The forecast made at origin t uses the vintage dated t+1, the first one that contains month t. First-release scoring uses the vintage dated one month after the target month.
- **Tests.** Diebold–Mariano (Newey–West, Bartlett weights, h − 1 lags), Holm, Clark–West, the model confidence set (Tmax, block bootstrap) and the fluctuation test (critical value 3.21) match their formulas.
- **Data.** 126 FRED-MD series. CPI matches the December 2025 vintage before 2020.

## Choices worth knowing (not errors)

- The revised-data runs fill the ragged edge of the latest month.
- Diebold–Mariano is reported without the Harvey–Leybourne–Newbold small-sample correction.
- Each tree model is run with a single random seed. The re-run reproduces it exactly, but other seeds would give slightly different numbers.
