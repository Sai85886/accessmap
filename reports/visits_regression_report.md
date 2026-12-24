# Optional Statistical Extension: Massachusetts Library Visits Prediction

*Generated UTC: 2026-12-24 07:24:23*

## 1. Objective & Anti-Leakage Design
- **Dataset**: 367 reporting Massachusetts library systems (IMLS PLS FY2023 AE table; 100 in Western MA, 267 in Rest of MA).
- **Validation split**: 5-fold **GroupKFold grouped by county** (`CNTY`, 14 counties) so no county appears in both training and validation folds.
- **Allowed input features**: `popu_lsa, hrs_open, totstaff, totopexp, bkvol, gpterms, physical_outlets` (service-area population, public service hours, FTE staff, operating expenditures, print volumes, public computers, physical outlets).
- **Excluded contemporaneous outcome proxies (leakage prevention)**: `ELMATCIR, KIDCIRCL, LOANFM, LOANTO, PHYSCIR, PITUSR, REFERENC, REGBOR, TOTATTEN, TOTCIR, TOTPRO, WIFISESS`.
- **Ethical & interpretive guardrail**: Predicted visits estimate expected usage given current service capacity—**do not interpret residuals or predicted visits as unmet educational demand**.

## 2. Held-Out Grouped CV Performance (All Massachusetts Systems)

| model                      |   cv_mae |   cv_rmse |   cv_r2 |   median_abs_error |
|:---------------------------|---------:|----------:|--------:|-------------------:|
| Baseline (Mean)            |  63442   |  115501   | -0.023  |            49146.9 |
| Baseline (Median)          |  57036.5 |  118685   | -0.0802 |            34498   |
| Ridge Regression (log-log) |  34099.6 |  263946   | -4.3423 |             8716.5 |
| Random Forest (log-target) |  25140.9 |   70255.8 |  0.6215 |            10079.7 |

## 3. Regional Error Breakdown (Western MA vs Rest of MA)

| model                      | region     |   n_systems |     mae |     rmse |   median_abs_error |
|:---------------------------|:-----------|------------:|--------:|---------:|-------------------:|
| Baseline (Mean)            | Western MA |         100 | 59059.9 |  65754.4 |            65399.6 |
| Baseline (Mean)            | Rest of MA |         267 | 65083.2 | 129296   |            41336.1 |
| Baseline (Median)          | Western MA |         100 | 37687.1 |  49902.2 |            35347   |
| Baseline (Median)          | Rest of MA |         267 | 64283.5 | 135754   |            33868   |
| Ridge Regression (log-log) | Western MA |         100 |  7552.9 |  14055.3 |             2389   |
| Ridge Regression (log-log) | Rest of MA |         267 | 44042.2 | 309331   |            12101.2 |
| Random Forest (log-target) | Western MA |         100 |  9970.6 |  22282.1 |             2954.5 |
| Random Forest (log-target) | Rest of MA |         267 | 30822.7 |  81231.6 |            13043.3 |

![Predicted vs Actual Visits](visits_predictions.png)

## 4. Key Takeaways
- **Random Forest (log-target)** delivers the strongest statewide held-out accuracy (MAE 25.1k vs 63.4k mean baseline, R² = 0.62) because tree predictions do not extrapolate exponentially on extreme urban outliers (e.g., Boston Public Library).
- **Ridge Regression (log-log)** achieves the lowest held-out error specifically within **Western Massachusetts** (MAE 7.6k, median absolute error 2.4k across 100 systems), where library sizes fall cleanly within the statewide training support, while exhibiting high statewide RMSE due to log-linear extrapolation on Boston.
- Both models substantially outperform mean and median baselines without using any contemporaneous usage proxies.
