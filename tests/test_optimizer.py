"""Optimization & baseline acceptance tests on synthetic toy cases with known exact optima."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.optimize.baselines import (
    select_need_greedy,
    select_population_greedy,
    select_random_seeded,
)
from src.optimize.max_coverage import evaluate_selection, solve_max_coverage


def _make_toy_problem() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Synthetic toy problem where greedy picks candidate 0 (weight=110),
    leaving only 40+40=80 for the second stop (total=150),
    whereas the exact optimum picks candidates 1 & 2 (total=100+100=200).
    """
    tracts = pd.DataFrame(
        {
            "geoid": ["T0", "T1", "T2", "T3"],
            "county_name": ["CountyA", "CountyA", "CountyB", "CountyB"],
            "population": [100.0, 100.0, 55.0, 55.0],
            "weighted_population": [100.0, 100.0, 55.0, 55.0],
            "is_covered_existing": [False, False, False, False],
        }
    )
    candidates = pd.DataFrame(
        {
            "candidate_id": ["C0", "C1", "C2"],
            "county_name": ["CountyA", "CountyA", "CountyB"],
            "cost_usd": [100.0, 100.0, 100.0],
        }
    )
    # C0 covers T2 & T3 (sum=110); C1 covers T0 (100); C2 covers T1 (100)
    # With K=2: Greedy picks C0 (110) + C1 (100) = 210? Wait: let's make C0 overlap both!
    # Let's make:
    # T0=60, T1=60, T2=50, T3=50
    # C0 covers {T1, T2} -> 110 (greedy picks C0 first!)
    # C1 covers {T0, T1} -> 120? No, make C0={T0,T2} (110), C1={T0,T1} (100), C2={T2,T3} (100)
    # With T0=55, T1=45, T2=55, T3=45:
    #   C0 covers {T0, T2} = 110 -> Greedy picks C0 first, then C1 adds only T1 (45) -> total 155!
    #   Optimal K=2 picks {C1, C2} covering {T0, T1, T2, T3} = 200!
    tracts["population"] = [55.0, 45.0, 55.0, 45.0]
    tracts["weighted_population"] = [55.0, 45.0, 55.0, 45.0]
    A = np.array(
        [
            [1, 1, 0],  # T0 covered by C0, C1
            [0, 1, 0],  # T1 covered by C1
            [1, 0, 1],  # T2 covered by C0, C2
            [0, 0, 1],  # T3 covered by C2
        ],
        dtype=np.int8,
    )
    return tracts, candidates, A


def test_cpsat_finds_known_toy_optimum_beating_greedy() -> None:
    tracts, candidates, A = _make_toy_problem()

    greedy_res = select_population_greedy(tracts, candidates, A, max_stops_k=2, budget_usd=200.0)
    opt_res = solve_max_coverage(tracts, candidates, A, max_stops_k=2, budget_usd=200.0)

    assert greedy_res.newly_covered_pop == 155.0
    assert opt_res.status == "OPTIMAL"
    assert set(opt_res.selected_candidate_ids) == {"C1", "C2"}
    assert opt_res.newly_covered_pop == 200.0
    assert opt_res.total_cost_usd <= 200.0
    assert opt_res.newly_covered_pop > greedy_res.newly_covered_pop


def test_budget_constraint_strictly_respected() -> None:
    tracts, candidates, A = _make_toy_problem()
    opt_res = solve_max_coverage(tracts, candidates, A, max_stops_k=3, budget_usd=150.0)
    assert opt_res.status == "OPTIMAL"
    assert opt_res.num_stops == 1
    assert opt_res.total_cost_usd <= 150.0
    assert opt_res.selected_candidate_ids == ["C0"]
    assert opt_res.newly_covered_pop == 110.0


def test_random_baseline_is_deterministic() -> None:
    tracts, candidates, A = _make_toy_problem()
    r1 = select_random_seeded(tracts, candidates, A, max_stops_k=2, budget_usd=200.0, seed=123)
    r2 = select_random_seeded(tracts, candidates, A, max_stops_k=2, budget_usd=200.0, seed=123)
    assert r1.selected_candidate_ids == r2.selected_candidate_ids
    assert r1.newly_covered_pop == r2.newly_covered_pop


def test_infeasible_equity_constraint_returns_clear_explanation() -> None:
    tracts, candidates, A = _make_toy_problem()
    # 2 counties exist (CountyA, CountyB), requiring 1 stop each = 2 stops, but K=1 -> INFEASIBLE
    res = solve_max_coverage(
        tracts,
        candidates,
        A,
        max_stops_k=1,
        budget_usd=500.0,
        min_stops_per_county=1,
    )
    assert res.status == "INFEASIBLE"
    assert res.selected_indices == []
    assert res.infeasibility_reason is not None
    assert "max_stops_k=1" in res.infeasibility_reason


def test_independent_recomputation_matches_need_greedy() -> None:
    tracts, candidates, A = _make_toy_problem()
    res = select_need_greedy(tracts, candidates, A, max_stops_k=2, budget_usd=200.0)
    recomputed = evaluate_selection("check", res.selected_indices, tracts, candidates, A)
    assert res.newly_covered_pop == recomputed.newly_covered_pop
    assert res.total_cost_usd == recomputed.total_cost_usd
