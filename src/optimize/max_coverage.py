"""Maximum Coverage Location Problem (MCLP) solver using OR-Tools CP-SAT,
plus independent coverage recomputation shared by all placement strategies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


@dataclass
class OptimizationResult:
    strategy: str
    status: str
    selected_indices: list[int]
    selected_candidate_ids: list[str]
    total_cost_usd: float
    num_stops: int
    existing_covered_pop: float
    newly_covered_pop: float
    total_covered_pop: float
    uncovered_pop_remaining: float
    total_pop: float
    existing_coverage_pct: float
    total_coverage_pct: float
    newly_covered_weighted_pop: float
    newly_covered_tracts: int
    runtime_sec: float
    county_summary: list[dict[str, Any]] = field(default_factory=list)
    infeasibility_reason: str | None = None


def evaluate_selection(
    strategy: str,
    selected_indices: list[int],
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
    status: str = "OK",
    runtime_sec: float = 0.0,
    infeasibility_reason: str | None = None,
) -> OptimizationResult:
    """Independently recompute coverage, cost, and regional equity metrics from A[i, j]."""
    pop = tracts["population"].to_numpy(dtype=float)
    wpop = tracts["weighted_population"].to_numpy(dtype=float)
    existing_cov = tracts["is_covered_existing"].to_numpy(dtype=bool)

    if selected_indices:
        new_cov_mask = coverage_matrix[:, selected_indices].any(axis=1)
        total_cost = float(candidates.iloc[selected_indices]["cost_usd"].sum())
        selected_ids = candidates.iloc[selected_indices]["candidate_id"].astype(str).tolist()
    else:
        new_cov_mask = np.zeros(len(tracts), dtype=bool)
        total_cost = 0.0
        selected_ids = []

    newly_cov = (~existing_cov) & new_cov_mask
    final_cov = existing_cov | new_cov_mask

    total_pop = float(pop.sum())
    existing_pop = float(pop[existing_cov].sum())
    newly_pop = float(pop[newly_cov].sum())
    final_pop = float(pop[final_cov].sum())
    uncovered_pop = max(0.0, total_pop - final_pop)

    # County-level equity breakdown
    county_rows: list[dict[str, Any]] = []
    if "county_name" in tracts.columns:
        tmp = pd.DataFrame(
            {
                "county_name": tracts["county_name"].to_numpy(),
                "pop": pop,
                "existing_cov": existing_cov,
                "final_cov": final_cov,
                "newly_cov": newly_cov,
            }
        )
        for county, grp in tmp.groupby("county_name", sort=True):
            c_tot = float(grp["pop"].sum())
            c_ex = float(grp.loc[grp["existing_cov"], "pop"].sum())
            c_fin = float(grp.loc[grp["final_cov"], "pop"].sum())
            c_new = float(grp.loc[grp["newly_cov"], "pop"].sum())
            county_rows.append(
                {
                    "county_name": str(county),
                    "total_pop": round(c_tot, 1),
                    "existing_cov_pct": round(100.0 * c_ex / c_tot, 2) if c_tot > 0 else 0.0,
                    "final_cov_pct": round(100.0 * c_fin / c_tot, 2) if c_tot > 0 else 0.0,
                    "newly_covered_pop": round(c_new, 1),
                    "uncovered_pop_remaining": round(max(0.0, c_tot - c_fin), 1),
                }
            )

    return OptimizationResult(
        strategy=strategy,
        status=status,
        selected_indices=list(selected_indices),
        selected_candidate_ids=selected_ids,
        total_cost_usd=total_cost,
        num_stops=len(selected_indices),
        existing_covered_pop=existing_pop,
        newly_covered_pop=newly_pop,
        total_covered_pop=final_pop,
        uncovered_pop_remaining=uncovered_pop,
        total_pop=total_pop,
        existing_coverage_pct=round(100.0 * existing_pop / total_pop, 2) if total_pop > 0 else 0.0,
        total_coverage_pct=round(100.0 * final_pop / total_pop, 2) if total_pop > 0 else 0.0,
        newly_covered_weighted_pop=float(wpop[newly_cov].sum()),
        newly_covered_tracts=int(newly_cov.sum()),
        runtime_sec=round(runtime_sec, 4),
        county_summary=county_rows,
        infeasibility_reason=infeasibility_reason,
    )


def solve_max_coverage(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
    max_stops_k: int,
    budget_usd: float,
    min_stops_per_county: int = 0,
    use_weighted_population: bool = True,
    time_limit_sec: float = 10.0,
    strategy_name: str = "Optimized (CP-SAT)",
) -> OptimizationResult:
    """Solve constrained Maximum Coverage Location Problem with OR-Tools CP-SAT.

    Objective: maximize newly covered (weighted) population among currently uncovered tracts.
    Constraints:
      - At most max_stops_k stops selected
      - Total cost <= budget_usd
      - Optional regional equity: at least min_stops_per_county stops in each county
        that has at least one candidate stop.
    """
    t0 = time.perf_counter()

    n_tracts, n_cands = coverage_matrix.shape
    if max_stops_k < 0 or budget_usd < 0:
        return evaluate_selection(
            strategy=strategy_name,
            selected_indices=[],
            tracts=tracts,
            candidates=candidates,
            coverage_matrix=coverage_matrix,
            status="INFEASIBLE",
            runtime_sec=time.perf_counter() - t0,
            infeasibility_reason="max_stops_k and budget_usd must be non-negative.",
        )

    existing_cov = tracts["is_covered_existing"].to_numpy(dtype=bool)
    weights_float = (
        tracts["weighted_population"].to_numpy(dtype=float)
        if use_weighted_population
        else tracts["population"].to_numpy(dtype=float)
    )
    # Integer-scaled weights for CP-SAT (scale by 100 to preserve 2 decimal places)
    WEIGHT_SCALE = 100
    int_weights = np.rint(weights_float * WEIGHT_SCALE).astype(np.int64)

    costs_int = np.rint(candidates["cost_usd"].to_numpy(dtype=float)).astype(np.int64)
    budget_int = int(np.floor(budget_usd))

    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x_{j}") for j in range(n_cands)]

    # Only create coverage variables for currently uncovered tracts with positive weight
    uncovered_indices = [
        i for i in range(n_tracts) if (not existing_cov[i]) and int_weights[i] > 0
    ]
    y: dict[int, cp_model.IntVar] = {}
    for i in uncovered_indices:
        covering_cands = np.flatnonzero(coverage_matrix[i] == 1).tolist()
        if not covering_cands:
            continue
        yi = model.NewBoolVar(f"y_{i}")
        y[i] = yi
        model.Add(yi <= sum(x[j] for j in covering_cands))

    # Max stops constraint
    model.Add(sum(x) <= int(max_stops_k))

    # Budget constraint
    model.Add(sum(int(costs_int[j]) * x[j] for j in range(n_cands)) <= budget_int)

    # Optional regional equity constraint
    infeasibility_hint: str | None = None
    if min_stops_per_county > 0 and "county_name" in candidates.columns:
        counties = sorted(candidates["county_name"].dropna().unique().tolist())
        required_total_stops = min_stops_per_county * len(counties)
        if required_total_stops > max_stops_k:
            infeasibility_hint = (
                f"Regional equity requires {min_stops_per_county} stop(s) in each of "
                f"{len(counties)} counties ({required_total_stops} total), which exceeds "
                f"max_stops_k={max_stops_k}."
            )
        for county in counties:
            c_idx = np.flatnonzero(candidates["county_name"].to_numpy() == county).tolist()
            model.Add(sum(x[j] for j in c_idx) >= int(min_stops_per_county))
            min_county_cost = int(np.sort(costs_int[c_idx])[:min_stops_per_county].sum()) if len(c_idx) >= min_stops_per_county else budget_int + 1
            if len(c_idx) < min_stops_per_county:
                infeasibility_hint = (
                    f"County '{county}' has only {len(c_idx)} candidate(s), fewer than "
                    f"min_stops_per_county={min_stops_per_county}."
                )
            elif min_county_cost > budget_int and infeasibility_hint is None:
                infeasibility_hint = (
                    f"Budget (${budget_usd:,.0f}) is too small to satisfy "
                    f"min_stops_per_county={min_stops_per_county} across {len(counties)} counties."
                )

    # Objective: maximize integer-scaled newly covered weighted population
    if y:
        model.Maximize(sum(int(int_weights[i]) * yi for i, yi in y.items()))
    else:
        model.Maximize(0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = 4
    status_code = solver.Solve(model)
    status_name = solver.StatusName(status_code)
    elapsed = time.perf_counter() - t0

    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        reason = infeasibility_hint or (
            f"Solver returned {status_name}: no feasible stop selection satisfies "
            f"max_stops_k={max_stops_k}, budget=${budget_usd:,.0f}, "
            f"min_stops_per_county={min_stops_per_county}."
        )
        return evaluate_selection(
            strategy=strategy_name,
            selected_indices=[],
            tracts=tracts,
            candidates=candidates,
            coverage_matrix=coverage_matrix,
            status=status_name,
            runtime_sec=elapsed,
            infeasibility_reason=reason,
        )

    selected = [j for j in range(n_cands) if solver.Value(x[j]) == 1]
    result = evaluate_selection(
        strategy=strategy_name,
        selected_indices=selected,
        tracts=tracts,
        candidates=candidates,
        coverage_matrix=coverage_matrix,
        status=status_name,
        runtime_sec=elapsed,
    )

    # Sanity check: verify solver objective agrees with independently recomputed coverage
    if y:
        solver_obj = solver.ObjectiveValue() / WEIGHT_SCALE
        recomputed = (
            result.newly_covered_weighted_pop
            if use_weighted_population
            else result.newly_covered_pop
        )
        if abs(solver_obj - recomputed) > 1.0:
            raise AssertionError(
                f"Coverage verification mismatch: solver={solver_obj:.2f} vs recomputed={recomputed:.2f}"
            )

    return result
