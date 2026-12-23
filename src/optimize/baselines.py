"""Reproducible baseline placement strategies under identical budget and stop constraints."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.optimize.max_coverage import OptimizationResult, evaluate_selection


def select_existing_only(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
) -> OptimizationResult:
    """Baseline 0: existing physical library outlets only (0 new outreach stops)."""
    return evaluate_selection(
        strategy="Existing Outlets Only",
        selected_indices=[],
        tracts=tracts,
        candidates=candidates,
        coverage_matrix=coverage_matrix,
        status="BASELINE",
        runtime_sec=0.0,
    )


def select_random_seeded(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
    max_stops_k: int,
    budget_usd: float,
    seed: int = 42,
) -> OptimizationResult:
    """Baseline 1: deterministic seeded random selection within K and budget constraints."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    costs = candidates["cost_usd"].to_numpy(dtype=float)
    order = rng.permutation(len(candidates))

    selected: list[int] = []
    spent = 0.0
    for j in order:
        if len(selected) >= max_stops_k:
            break
        if spent + costs[j] <= budget_usd + 1e-9:
            selected.append(int(j))
            spent += float(costs[j])

    return evaluate_selection(
        strategy=f"Random Baseline (seed={seed})",
        selected_indices=selected,
        tracts=tracts,
        candidates=candidates,
        coverage_matrix=coverage_matrix,
        status="BASELINE",
        runtime_sec=time.perf_counter() - t0,
    )


def _select_greedy(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
    max_stops_k: int,
    budget_usd: float,
    weight_col: str,
    strategy_name: str,
) -> OptimizationResult:
    """Iteratively pick the affordable candidate with highest marginal newly covered weight."""
    t0 = time.perf_counter()
    covered = tracts["is_covered_existing"].to_numpy(dtype=bool).copy()
    weights = tracts[weight_col].to_numpy(dtype=float)
    costs = candidates["cost_usd"].to_numpy(dtype=float)
    n_cands = len(candidates)

    selected: list[int] = []
    selected_set: set[int] = set()
    spent = 0.0

    for _ in range(max_stops_k):
        best_j = -1
        best_gain = -1.0
        uncovered_weights = np.where(covered, 0.0, weights)

        for j in range(n_cands):
            if j in selected_set:
                continue
            if spent + costs[j] > budget_usd + 1e-9:
                continue
            gain = float(uncovered_weights[coverage_matrix[:, j] == 1].sum())
            if gain > best_gain:
                best_gain = gain
                best_j = j

        if best_j < 0 or best_gain <= 0.0:
            break

        selected.append(best_j)
        selected_set.add(best_j)
        spent += float(costs[best_j])
        covered |= coverage_matrix[:, best_j] == 1

    return evaluate_selection(
        strategy=strategy_name,
        selected_indices=selected,
        tracts=tracts,
        candidates=candidates,
        coverage_matrix=coverage_matrix,
        status="BASELINE",
        runtime_sec=time.perf_counter() - t0,
    )


def select_population_greedy(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
    max_stops_k: int,
    budget_usd: float,
) -> OptimizationResult:
    """Baseline 2: greedy selection maximizing newly covered raw population."""
    return _select_greedy(
        tracts=tracts,
        candidates=candidates,
        coverage_matrix=coverage_matrix,
        max_stops_k=max_stops_k,
        budget_usd=budget_usd,
        weight_col="population",
        strategy_name="Population-Greedy",
    )


def select_need_greedy(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    coverage_matrix: np.ndarray,
    max_stops_k: int,
    budget_usd: float,
) -> OptimizationResult:
    """Baseline 3: greedy selection maximizing newly covered need-weighted population."""
    return _select_greedy(
        tracts=tracts,
        candidates=candidates,
        coverage_matrix=coverage_matrix,
        max_stops_k=max_stops_k,
        budget_usd=budget_usd,
        weight_col="weighted_population",
        strategy_name="Need-Greedy",
    )
