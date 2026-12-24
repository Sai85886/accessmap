# AccessMap — Western Massachusetts Library Access & Outreach Planner

[![CI](https://github.com/Sai85886/accessmap/actions/workflows/ci.yml/badge.svg)](https://github.com/Sai85886/accessmap/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![OR-Tools CP-SAT](https://img.shields.io/badge/solver-OR--Tools%20CP--SAT-green.svg)](https://developers.google.com/optimization)

**AccessMap** is an open-source, reproducible public-interest data science prototype that measures geographic library access across **Western Massachusetts** (Berkshire, Franklin, Hampden, and Hampshire counties) and uses constrained **Maximum Coverage Location Problem (MCLP)** optimization to compare candidate mobile-library / outreach stop placements.

> **Scope & Ethical Boundary**: AccessMap is a proposed planning aid built solely on public aggregate datasets. Candidate stops and per-stop costs are clearly labeled hypothetical scenario inputs until validated with local library stakeholders. Access scores do not profile individuals or measure household educational need, and simulated coverage gains are scenario comparisons rather than observed community impact.

---

## Key Results (Measured on Real Public Data)

- **Geography**: 198 census tracts across Berkshire, Franklin, Hampden, and Hampshire counties (**818,417 residents**, 100.0% ACS join coverage).
- **Existing Library Network**: **118 active physical library outlets** from IMLS PLS FY2023 (1 non-physical bookmobile/books-by-mail record separated from fixed-building distance; 3 outlets flagged with missing annual hours).
- **Baseline Access**: Median tract distance to nearest physical library is **1.86 km** (90th percentile **4.30 km**). At a **5.0 km** (~3.1 mi) straight-line threshold, **93.56%** of residents are covered (**52,733 uncovered**); under a **1.25× road-detour proxy**, baseline coverage drops to **87.05%** (**63,831 uncovered** even after 5 stops at 5 km; **62.69%** baseline at 3 km).
- **Optimization Impact (K=5 stops, $125,000 hypothetical budget, 5.0 km threshold)**:
  - **Random baseline (seed=42)**: +0 newly covered residents (93.56%)
  - **Optimized CP-SAT (Need-Weighted)**: **+38,403 newly covered residents** (98.25% total coverage, solved to `OPTIMAL` in 7.4 ms)
  - **Optimized CP-SAT (≥1 Stop/County Equity)**: **+35,252 newly covered residents** (97.86% total coverage) — explicitly quantifying the 3,151-resident trade-off required to guarantee outreach stops in all four counties (including Franklin County).

Full measured tables and sensitivity plots are in [`reports/evaluation_report.md`](reports/evaluation_report.md).

### Additional Validated Reports
- **Empirical Road-Network Validation** ([`reports/road_distance_validation.md`](reports/road_distance_validation.md)): Stratified 40-tract OpenStreetMap/OSRM sample across all 4 counties measured a median road detour of **1.426×** (mean 1.532×, median drive time 4.2 min) and found 6/40 tracts (15%) covered straight-line at 5 km exceed 5 km on actual roads.
- **Optional Visits Statistical Extension** ([`reports/visits_regression_report.md`](reports/visits_regression_report.md)): 5-fold county-grouped CV across 367 Massachusetts library systems (strictly excluding contemporaneous outcome proxies) — Random Forest (`log-target`) cuts statewide MAE from 63,442 (mean baseline) to **25,141** (R² = 0.62), while Ridge (`log-log`) achieves **7,553 MAE** across Western MA systems.

---

## Dashboard Preview

| KPI Overview & Scenario Controls | Interactive Western MA Map & Strategy Comparison |
|---|---|
| ![AccessMap Overview](docs/screenshots/dashboard_overview.png) | ![AccessMap Map](docs/screenshots/dashboard_map.png) |

---

## Repository Structure

```text
accessmap/
├── configs/western_ma.yaml       # Geography, CRS (EPSG:26986), sources, default thresholds & weights
├── data/
│   ├── raw/manifest.json         # Provenance manifest (URLs, timestamps, SHA-256, licenses)
│   └── processed/                # Cleaned GeoParquet artifacts & data_audit.json
├── src/
│   ├── config.py                 # YAML config loader
│   ├── ingest/
│   │   ├── fetch_data.py         # Reproducible downloader & ACS stream filter
│   │   └── clean_data.py         # Cleaning, schema checks, missingness flags, candidate generation
│   ├── geo/distance.py           # Projected CRS distance & binary coverage matrix A[i, j]
│   ├── models/access_score.py    # Transparent configurable composite access-need score
│   ├── optimize/
│   │   ├── baselines.py          # Existing, seeded Random, Population-Greedy, Need-Greedy
│   │   └── max_coverage.py       # OR-Tools CP-SAT MCLP solver + independent coverage verifier
│   └── evaluate/experiments.py   # Strategy comparison, K/threshold/weight sensitivity, plots & report
├── app/streamlit_app.py          # Interactive Folium map, scenario controls, equity chart, CSV export
├── scripts/run_pipeline.py       # One-command E2E pipeline runner
├── tests/                        # Pytest acceptance suite (data contract + known toy optimum)
└── reports/                      # Auto-generated evaluation_report.md, CSVs, and PNG plots
```

---

## Public Data Sources (No API Keys Required)

| Dataset | Vintage | Use | License |
|---|---|---|---|
| **US Census TIGER/Line Cartographic Boundaries** (`cb_2023_25_tract_500k.zip`) | 2023 | Massachusetts census tract polygons & projected representative points (`EPSG:26986`) | Public Domain |
| **US Census ACS 5-Year Table-Based Summary Files** (`B01003`, `B17001`, `B08201`, `B28002`) | 2019–2023 | Tract population, poverty, zero-vehicle households, no-internet households + MOEs | Public Domain |
| **IMLS Public Libraries Survey (PLS)** (`pls_fy2023_csv.zip`) | FY2023 | Active physical library outlets (`CE`, `BR`), coordinates, geocoding quality, annual hours | Public Domain |

---

## Quickstart (One-Command Pipeline & Demo)

```bash
# 1. Create virtual environment & install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the complete E2E pipeline (fetch -> clean -> optimize -> evaluate -> report)
python -m scripts.run_pipeline
# (Use `python -m scripts.run_pipeline --skip-fetch` to reuse cached raw files)

# 3. Run the acceptance test suite
pytest -v

# 4. Launch the interactive Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Quick Demo Guide

1. Start the dashboard with `streamlit run app/streamlit_app.py`.
2. In the sidebar, adjust **Coverage Travel Threshold (km)** (e.g., switch between `3.0 km` and `5.0 km`) and toggle **Distance Proxy** (`Straight-line 1.0x` vs `Road-detour proxy 1.25x`) to see how rural/suburban access gaps shift.
3. Adjust **Max New Outreach Stops (K)**, **Budget**, and **Access Need Weights** (`Distance`, `Zero-Vehicle`, `Poverty`, `No Internet`) to compare `Existing`, `Random`, `Population-Greedy`, `Need-Greedy`, and `Optimized (CP-SAT)` live.
4. Toggle **Enforce County Equity (≥1 stop per selected county)** — try setting `K=2` with all 4 counties selected to verify that infeasible constraints are explicitly explained rather than silently dropped.
5. Export the active scenario using **Download Selected Stops CSV** and **Download Strategy Summary CSV**.
