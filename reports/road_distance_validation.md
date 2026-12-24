# Road-Network vs Straight-Line Distance Validation (Western MA Sample)

*Queried: 2026-12-24 07:30 UTC | Router: Public OSRM (`router.project-osrm.org`) over OpenStreetMap | Mode: Car driving*

## 1. Summary Findings
- **Stratified sample**: 40 census tracts (10 per county across Berkshire, Franklin, Hampden, and Hampshire spanning distance quantiles).
- **Empirical road detour ratio**: Median **1.426×**, Mean **1.532×**, 90th percentile **2.132×**.
- **Estimated driving time to nearest library**: Median **4.2 min** (90th percentile **10.0 min**).
- **Threshold sensitivity (5.0 km)**: 36/40 sampled tracts are within 5.0 km straight-line vs 30/40 by road distance (6 tract(s) appear covered straight-line but exceed 5.0 km on actual roads).

## 2. County-Level Empirical Detour Summary

| county_name   |   n_tracts |   median_straight_km |   median_road_km |   median_detour_ratio |   median_drive_min |
|:--------------|-----------:|---------------------:|-----------------:|----------------------:|-------------------:|
| Berkshire     |         10 |                 2.22 |             2.74 |                  1.18 |               5.65 |
| Franklin      |         10 |                 2.15 |             2.48 |                  1.44 |               4.26 |
| Hampden       |         10 |                 1.68 |             2.95 |                  1.42 |               4.16 |
| Hampshire     |         10 |                 1.54 |             2.09 |                  1.87 |               3.66 |

![Straight-Line vs Road Distance](road_distance_comparison.png)

## 3. Routing Assumptions & Limitations
- Estimates reflect free-flow passenger-car driving distances on the public OpenStreetMap road graph and do not account for public transit routes, walking safety, traffic congestion, or winter road conditions.
- Straight-line distances (`EPSG:26986`) systematically understate travel distance in hilly/rural Western MA: the empirical median detour (1.43×) shows that even the `1.25×` sensitivity proxy in the AccessMap dashboard is conservative.
