# AccessMap Evaluation Report — Western Massachusetts

*Generated UTC: 2026-12-23 17:33:17*

## 1. Data & Baseline Access Summary
- **Geography**: Western Massachusetts (Berkshire, Franklin, Hampden, Hampshire counties)
- **Tracts**: 198 census tracts (ACS join coverage: 100.0%, total population: 818,417)
- **Library Outlets**: 118 active physical outlets (IMLS PLS FY2023; 1 non-physical bookmobile/books-by-mail record excluded from fixed-building distance; 3 outlets with missing reported hours)
- **Median tract distance to nearest physical library**: 1.86 km (90th percentile: 4.30 km)
- **Baseline population within 5.0 km**: 93.56% (765,684 / 818,417 residents; 52,733 uncovered)

## 2. Equal-Budget Placement Strategy Comparison (K=5, Budget=$125,000, Threshold=5.0 km)

| strategy                              | status   |   num_stops |   total_cost_usd |   existing_coverage_pct |   total_coverage_pct |   newly_covered_pop |   newly_covered_weighted_pop |   newly_covered_tracts |   uncovered_pop_remaining |   runtime_sec |
|:--------------------------------------|:---------|------------:|-----------------:|------------------------:|---------------------:|--------------------:|-----------------------------:|-----------------------:|--------------------------:|--------------:|
| Existing Outlets Only                 | BASELINE |           0 |                0 |                   93.56 |                93.56 |                   0 |                          0   |                      0 |                     52733 |        0      |
| Random Baseline (seed=42)             | BASELINE |           5 |           125000 |                   93.56 |                93.56 |                   0 |                          0   |                      0 |                     52733 |        0.0005 |
| Population-Greedy                     | BASELINE |           5 |           125000 |                   93.56 |                98.25 |               38403 |                      21221.6 |                      7 |                     14330 |        0.0009 |
| Need-Greedy                           | BASELINE |           5 |           125000 |                   93.56 |                98.25 |               38403 |                      21221.6 |                      7 |                     14330 |        0.0009 |
| Optimized (CP-SAT, Need-Weighted)     | OPTIMAL  |           5 |           125000 |                   93.56 |                98.25 |               38403 |                      21221.6 |                      7 |                     14330 |        0.0159 |
| Optimized (CP-SAT, >=1/County Equity) | OPTIMAL  |           5 |           125000 |                   93.56 |                97.86 |               35252 |                      19514.4 |                      7 |                     17481 |        0.0042 |

![Strategy Comparison](strategy_comparison.png)

## 3. County-Level Regional Equity (Existing vs Optimized)

| county_name   |   total_pop |   existing_cov_pct |   final_cov_pct |   newly_covered_pop |   uncovered_pop_remaining |
|:--------------|------------:|-------------------:|----------------:|--------------------:|--------------------------:|
| Berkshire     |      128047 |              92.64 |           96.82 |                5351 |                      4073 |
| Franklin      |       70922 |              95.32 |           95.32 |                   0 |                      3316 |
| Hampden       |      462853 |              92.96 |           98.98 |               27827 |                      4736 |
| Hampshire     |      156595 |              95.26 |           98.59 |                5225 |                      2205 |

![County Equity](county_equity.png)

## 4. Sensitivity to Number of Outreach Stops (K)

|   max_stops_k |   budget_usd | strategy           |   total_coverage_pct |   newly_covered_pop |   uncovered_pop_remaining |
|--------------:|-------------:|:-------------------|---------------------:|--------------------:|--------------------------:|
|             1 |        25000 | Population-Greedy  |                95.28 |               14109 |                     38624 |
|             1 |        25000 | Optimized (CP-SAT) |                95.28 |               14109 |                     38624 |
|             3 |        75000 | Population-Greedy  |                96.96 |               27827 |                     24906 |
|             3 |        75000 | Optimized (CP-SAT) |                96.96 |               27827 |                     24906 |
|             5 |       125000 | Population-Greedy  |                98.25 |               38403 |                     14330 |
|             5 |       125000 | Optimized (CP-SAT) |                98.25 |               38403 |                     14330 |
|             8 |       200000 | Population-Greedy  |                99.55 |               49021 |                      3712 |
|             8 |       200000 | Optimized (CP-SAT) |                99.55 |               49021 |                      3712 |
|            10 |       250000 | Population-Greedy  |               100    |               52733 |                         0 |
|            10 |       250000 | Optimized (CP-SAT) |               100    |               52733 |                         0 |

![Sensitivity to K](sensitivity_k.png)

## 5. Sensitivity to Travel Threshold & Straight-Line vs Road-Detour Proxy (1.25x)

| distance_mode    |   threshold_km |   existing_coverage_pct |   optimized_coverage_pct |   newly_covered_pop |   uncovered_pop_remaining | solver_status   |
|:-----------------|---------------:|------------------------:|-------------------------:|--------------------:|--------------------------:|:----------------|
| straight_line    |              3 |                   75.49 |                    81.65 |               50381 |                    150214 | OPTIMAL         |
| straight_line    |              5 |                   93.56 |                    98.25 |               38403 |                     14330 | OPTIMAL         |
| straight_line    |              8 |                   99.7  |                   100    |                2434 |                         0 | OPTIMAL         |
| straight_line    |             10 |                  100    |                   100    |                   0 |                         0 | OPTIMAL         |
| road_proxy_1.25x |              3 |                   62.69 |                    69.06 |               52133 |                    253255 | OPTIMAL         |
| road_proxy_1.25x |              5 |                   87.05 |                    92.2  |               42142 |                     63831 | OPTIMAL         |
| road_proxy_1.25x |              8 |                   99.7  |                   100    |                2434 |                         0 | OPTIMAL         |
| road_proxy_1.25x |             10 |                   99.7  |                   100    |                2434 |                         0 | OPTIMAL         |

## 6. Sensitivity to Need-Weight Profiles

| weight_profile                                       |   newly_covered_pop |   newly_covered_weighted_pop |   total_coverage_pct |
|:-----------------------------------------------------|--------------------:|-----------------------------:|---------------------:|
| Default (0.35 dist / 0.25 veh / 0.25 pov / 0.15 net) |               38403 |                      21221.6 |                98.25 |
| Equal Weights (0.25 each)                            |               38403 |                      19020.2 |                98.25 |
| Distance-Only                                        |               38403 |                      36142.6 |                98.25 |
| Equity-Heavy (Poverty + Zero-Vehicle)                |               38403 |                      15351   |                98.25 |

## 7. Key Assumptions, Limitations & Ethical Boundaries
- **Hypothetical candidates & costs**: Candidate mobile stops are placed at populated tract representative points with an illustrative $25,000/stop scenario cost. Actual site suitability, parking, and operating budgets require local library stakeholder validation.
- **Distance proxy**: Straight-line projected distance (`EPSG:26986`) is used as the default baseline, with a 1.25x road-detour sensitivity check. Real travel times vary by rural road network, transit availability, and seasonal conditions.
- **Aggregate indicators only**: Census ACS 5-year estimates include sampling margins of error and reflect neighborhood-level aggregates—not individual educational need. Simulated coverage gains are proposed scenario comparisons, not observed community impact.
