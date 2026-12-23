"""End-to-end evaluation experiments, sensitivity analysis, plots, and report generation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config, resolve_path
from src.geo.distance import build_coverage_matrix, compute_nearest_outlet
from src.models.access_score import compute_access_scores
from src.optimize.baselines import (
    select_existing_only,
    select_need_greedy,
    select_population_greedy,
    select_random_seeded,
)
from src.optimize.max_coverage import OptimizationResult, solve_max_coverage


def _result_to_row(res: OptimizationResult) -> dict[str, Any]:
    return {
        "strategy": res.strategy,
        "status": res.status,
        "num_stops": res.num_stops,
        "total_cost_usd": res.total_cost_usd,
        "existing_coverage_pct": res.existing_coverage_pct,
        "total_coverage_pct": res.total_coverage_pct,
        "newly_covered_pop": round(res.newly_covered_pop, 1),
        "newly_covered_weighted_pop": round(res.newly_covered_weighted_pop, 1),
        "newly_covered_tracts": res.newly_covered_tracts,
        "uncovered_pop_remaining": round(res.uncovered_pop_remaining, 1),
        "runtime_sec": res.runtime_sec,
    }


def run_strategy_comparison(
    tracts_scored: pd.DataFrame,
    candidates: pd.DataFrame,
    threshold_km: float,
    max_stops_k: int,
    budget_usd: float,
    seed: int = 42,
    detour_factor: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, OptimizationResult]]:
    A = build_coverage_matrix(
        tracts_scored, candidates, threshold_km=threshold_km, detour_factor=detour_factor
    )
    results = [
        select_existing_only(tracts_scored, candidates, A),
        select_random_seeded(tracts_scored, candidates, A, max_stops_k, budget_usd, seed=seed),
        select_population_greedy(tracts_scored, candidates, A, max_stops_k, budget_usd),
        select_need_greedy(tracts_scored, candidates, A, max_stops_k, budget_usd),
        solve_max_coverage(
            tracts_scored,
            candidates,
            A,
            max_stops_k=max_stops_k,
            budget_usd=budget_usd,
            min_stops_per_county=0,
            use_weighted_population=True,
            strategy_name="Optimized (CP-SAT, Need-Weighted)",
        ),
        solve_max_coverage(
            tracts_scored,
            candidates,
            A,
            max_stops_k=max_stops_k,
            budget_usd=budget_usd,
            min_stops_per_county=1,
            use_weighted_population=True,
            strategy_name="Optimized (CP-SAT, >=1/County Equity)",
        ),
    ]
    df = pd.DataFrame([_result_to_row(r) for r in results])
    return df, {r.strategy: r for r in results}


def _plot_strategy_comparison(df: pd.DataFrame, out_path: Path) -> None:
    plot_df = df[df["strategy"] != "Existing Outlets Only"].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(plot_df["strategy"], plot_df["newly_covered_pop"], color="#2563eb")
    ax.invert_yaxis()
    ax.set_xlabel("Newly Covered Population (residents)")
    ax.set_title("Equal-Budget Placement Strategy Comparison (Western MA)")
    for bar, val in zip(bars, plot_df["newly_covered_pop"]):
        ax.text(val + max(plot_df["newly_covered_pop"].max() * 0.01, 50), bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", va="center", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_sensitivity_k(k_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for strat, grp in k_df.groupby("strategy"):
        ax.plot(grp["max_stops_k"], grp["total_coverage_pct"], marker="o", label=strat)
    ax.set_xlabel("Number of Outreach Stops (K)")
    ax.set_ylabel("Total Population Coverage (%)")
    ax.set_title("Sensitivity of Population Coverage to Outreach Stops (K)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_county_equity(
    existing_res: OptimizationResult,
    opt_res: OptimizationResult,
    eq_res: OptimizationResult,
    out_path: Path,
) -> None:
    ex = pd.DataFrame(existing_res.county_summary).set_index("county_name")
    op = pd.DataFrame(opt_res.county_summary).set_index("county_name")
    eq = pd.DataFrame(eq_res.county_summary).set_index("county_name")

    counties = ex.index.tolist()
    x = range(len(counties))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar([i - w for i in x], ex["existing_cov_pct"], width=w, label="Existing Outlets", color="#94a3b8")
    ax.bar(x, op["final_cov_pct"], width=w, label="Optimized (CP-SAT)", color="#2563eb")
    ax.bar([i + w for i in x], eq["final_cov_pct"], width=w, label="Optimized (>=1/County)", color="#16a34a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(counties)
    ax.set_ylabel("Population Within Threshold (%)")
    ax.set_title("County-Level Access Coverage: Existing vs Optimized Outreach")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_all_experiments(config_path: str | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracts = gpd.read_parquet(processed_dir / "tracts.parquet")
    outlets = gpd.read_parquet(processed_dir / "outlets.parquet")
    candidates = gpd.read_parquet(processed_dir / "candidates.parquet")
    with (processed_dir / "data_audit.json").open("r", encoding="utf-8") as f:
        audit = json.load(f)

    defaults = cfg["defaults"]
    threshold_km = float(defaults["coverage_threshold_km"])
    k_default = int(defaults["max_stops_k"])
    cost_per_stop = float(defaults["cost_per_stop_usd"])
    budget_default = float(defaults["budget_usd"])
    seed = int(defaults["random_seed"])
    weights_default = defaults["weights"]

    # 1. Baseline access measurement & save access_baseline.parquet
    tracts_dist = compute_nearest_outlet(tracts, outlets, detour_factor=1.0)
    tracts_scored = compute_access_scores(
        tracts_dist, weights=weights_default, threshold_km=threshold_km
    )
    tracts_scored.to_parquet(processed_dir / "access_baseline.parquet", index=False)

    # 2. Equal-budget strategy comparison
    comp_df, comp_results = run_strategy_comparison(
        tracts_scored,
        candidates,
        threshold_km=threshold_km,
        max_stops_k=k_default,
        budget_usd=budget_default,
        seed=seed,
    )
    comp_df.to_csv(reports_dir / "strategy_comparison.csv", index=False)

    # 3. Sensitivity to K (stops / budget)
    k_rows: list[dict[str, Any]] = []
    A_default = build_coverage_matrix(tracts_scored, candidates, threshold_km=threshold_km)
    for k in [1, 3, 5, 8, 10]:
        b = k * cost_per_stop
        for res in [
            select_population_greedy(tracts_scored, candidates, A_default, k, b),
            solve_max_coverage(
                tracts_scored, candidates, A_default, k, b,
                strategy_name="Optimized (CP-SAT)",
            ),
        ]:
            row = _result_to_row(res)
            row["max_stops_k"] = k
            row["budget_usd"] = b
            k_rows.append(row)
    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(reports_dir / "sensitivity_k.csv", index=False)

    # 4. Sensitivity to distance threshold & road-detour proxy (1.0 straight-line vs 1.25 road proxy)
    thresh_rows: list[dict[str, Any]] = []
    for detour, mode_label in [(1.0, "straight_line"), (1.25, "road_proxy_1.25x")]:
        t_dist = compute_nearest_outlet(tracts, outlets, detour_factor=detour)
        for thr in [3.0, 5.0, 8.0, 10.0]:
            t_sc = compute_access_scores(t_dist, weights=weights_default, threshold_km=thr)
            A_thr = build_coverage_matrix(t_sc, candidates, threshold_km=thr, detour_factor=detour)
            opt_res = solve_max_coverage(
                t_sc, candidates, A_thr, k_default, budget_default,
                strategy_name="Optimized (CP-SAT)",
            )
            thresh_rows.append(
                {
                    "distance_mode": mode_label,
                    "threshold_km": thr,
                    "existing_coverage_pct": opt_res.existing_coverage_pct,
                    "optimized_coverage_pct": opt_res.total_coverage_pct,
                    "newly_covered_pop": round(opt_res.newly_covered_pop, 1),
                    "uncovered_pop_remaining": round(opt_res.uncovered_pop_remaining, 1),
                    "solver_status": opt_res.status,
                }
            )
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(reports_dir / "sensitivity_threshold.csv", index=False)

    # 5. Sensitivity to need-weight profiles
    weight_profiles = {
        "Default (0.35 dist / 0.25 veh / 0.25 pov / 0.15 net)": weights_default,
        "Equal Weights (0.25 each)": {"distance": 0.25, "zero_vehicle": 0.25, "poverty": 0.25, "no_internet": 0.25},
        "Distance-Only": {"distance": 1.0, "zero_vehicle": 0.0, "poverty": 0.0, "no_internet": 0.0},
        "Equity-Heavy (Poverty + Zero-Vehicle)": {"distance": 0.10, "zero_vehicle": 0.40, "poverty": 0.40, "no_internet": 0.10},
    }
    w_rows: list[dict[str, Any]] = []
    for label, w_cfg in weight_profiles.items():
        t_sc = compute_access_scores(tracts_dist, weights=w_cfg, threshold_km=threshold_km)
        res = solve_max_coverage(
            t_sc, candidates, A_default, k_default, budget_default,
            strategy_name=label,
        )
        w_rows.append(
            {
                "weight_profile": label,
                "newly_covered_pop": round(res.newly_covered_pop, 1),
                "newly_covered_weighted_pop": round(res.newly_covered_weighted_pop, 1),
                "total_coverage_pct": res.total_coverage_pct,
                "selected_stops": ", ".join(res.selected_candidate_ids),
            }
        )
    w_df = pd.DataFrame(w_rows)
    w_df.to_csv(reports_dir / "sensitivity_weights.csv", index=False)

    # 6. Generate figures
    _plot_strategy_comparison(comp_df, reports_dir / "strategy_comparison.png")
    _plot_sensitivity_k(k_df, reports_dir / "sensitivity_k.png")
    _plot_county_equity(
        comp_results["Existing Outlets Only"],
        comp_results["Optimized (CP-SAT, Need-Weighted)"],
        comp_results["Optimized (CP-SAT, >=1/County Equity)"],
        reports_dir / "county_equity.png",
    )

    # 7. Write Markdown Evaluation Report from real measured results
    ex_res = comp_results["Existing Outlets Only"]
    opt_res = comp_results["Optimized (CP-SAT, Need-Weighted)"]
    eq_res = comp_results["Optimized (CP-SAT, >=1/County Equity)"]
    median_dist = float(tracts_scored["nearest_outlet_km"].median())
    p90_dist = float(tracts_scored["nearest_outlet_km"].quantile(0.90))

    md_lines = [
        "# AccessMap Evaluation Report — Western Massachusetts",
        "",
        f"*Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
        "## 1. Data & Baseline Access Summary",
        f"- **Geography**: Western Massachusetts (Berkshire, Franklin, Hampden, Hampshire counties)",
        f"- **Tracts**: {audit['tracts']['joined_tracts_count']} census tracts (ACS join coverage: {audit['tracts']['acs_join_coverage_pct']}%, total population: {audit['tracts']['total_population']:,})",
        f"- **Library Outlets**: {audit['outlets']['physical_fixed_outlets']} active physical outlets (IMLS PLS FY2023; {audit['outlets']['non_physical_outlets_bs']} non-physical bookmobile/books-by-mail record excluded from fixed-building distance; {audit['outlets']['missing_hours_outlets']} outlets with missing reported hours)",
        f"- **Median tract distance to nearest physical library**: {median_dist:.2f} km (90th percentile: {p90_dist:.2f} km)",
        f"- **Baseline population within {threshold_km:.1f} km**: {ex_res.existing_coverage_pct:.2f}% ({ex_res.existing_covered_pop:,.0f} / {ex_res.total_pop:,.0f} residents; {ex_res.uncovered_pop_remaining:,.0f} uncovered)",
        "",
        f"## 2. Equal-Budget Placement Strategy Comparison (K={k_default}, Budget=${budget_default:,.0f}, Threshold={threshold_km:.1f} km)",
        "",
        comp_df.to_markdown(index=False),
        "",
        "![Strategy Comparison](strategy_comparison.png)",
        "",
        "## 3. County-Level Regional Equity (Existing vs Optimized)",
        "",
        pd.DataFrame(opt_res.county_summary).to_markdown(index=False),
        "",
        "![County Equity](county_equity.png)",
        "",
        "## 4. Sensitivity to Number of Outreach Stops (K)",
        "",
        k_df[["max_stops_k", "budget_usd", "strategy", "total_coverage_pct", "newly_covered_pop", "uncovered_pop_remaining"]].to_markdown(index=False),
        "",
        "![Sensitivity to K](sensitivity_k.png)",
        "",
        "## 5. Sensitivity to Travel Threshold & Straight-Line vs Road-Detour Proxy (1.25x)",
        "",
        thresh_df.to_markdown(index=False),
        "",
        "## 6. Sensitivity to Need-Weight Profiles",
        "",
        w_df[["weight_profile", "newly_covered_pop", "newly_covered_weighted_pop", "total_coverage_pct"]].to_markdown(index=False),
        "",
        "## 7. Key Assumptions, Limitations & Ethical Boundaries",
        "- **Hypothetical candidates & costs**: Candidate mobile stops are placed at populated tract representative points with an illustrative $25,000/stop scenario cost. Actual site suitability, parking, and operating budgets require local library stakeholder validation.",
        "- **Distance proxy**: Straight-line projected distance (`EPSG:26986`) is used as the default baseline, with a 1.25x road-detour sensitivity check. Real travel times vary by rural road network, transit availability, and seasonal conditions.",
        "- **Aggregate indicators only**: Census ACS 5-year estimates include sampling margins of error and reflect neighborhood-level aggregates—not individual educational need. Simulated coverage gains are proposed scenario comparisons, not observed community impact.",
        "",
    ]
    report_path = reports_dir / "evaluation_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote evaluation report and plots to {reports_dir}")
    return {
        "comparison": comp_df.to_dict(orient="records"),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AccessMap evaluation experiments.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    args = parser.parse_args()
    run_all_experiments(config_path=args.config)


if __name__ == "__main__":
    main()
