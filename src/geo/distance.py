"""Spatial distance and coverage matrix calculations in projected CRS (meters -> km)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pairwise_distance_km(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    detour_factor: float = 1.0,
) -> np.ndarray:
    """Compute Euclidean distance matrix (km) between projected coordinate arrays.

    Args:
        x1, y1: Projected coordinates (meters) of origin points (shape N).
        x2, y2: Projected coordinates (meters) of destination points (shape M).
        detour_factor: Optional multiplier (>= 1.0) to approximate road-network detour.

    Returns:
        Distance matrix of shape (N, M) in kilometers.
    """
    if detour_factor < 1.0:
        raise ValueError("detour_factor must be >= 1.0")
    dx = x1[:, None] - x2[None, :]
    dy = y1[:, None] - y2[None, :]
    return (np.hypot(dx, dy) / 1000.0) * detour_factor


def compute_nearest_outlet(
    tracts: pd.DataFrame,
    outlets: pd.DataFrame,
    detour_factor: float = 1.0,
) -> pd.DataFrame:
    """Attach nearest active physical library outlet distance and metadata to tracts."""
    phys = outlets[outlets["is_physical_outlet"]].reset_index(drop=True)
    if phys.empty:
        raise ValueError("No active physical library outlets available.")

    dist_km = pairwise_distance_km(
        tracts["rep_x"].to_numpy(dtype=float),
        tracts["rep_y"].to_numpy(dtype=float),
        phys["proj_x"].to_numpy(dtype=float),
        phys["proj_y"].to_numpy(dtype=float),
        detour_factor=detour_factor,
    )
    nearest_idx = np.argmin(dist_km, axis=1)
    nearest_dist = dist_km[np.arange(len(tracts)), nearest_idx]

    result = tracts.copy()
    result["nearest_outlet_km"] = nearest_dist
    result["nearest_outlet_id"] = phys.loc[nearest_idx, "site_id"].to_numpy()
    result["nearest_outlet_name"] = phys.loc[nearest_idx, "lib_name"].to_numpy()
    result["nearest_outlet_annual_hours"] = phys.loc[nearest_idx, "annual_hours"].to_numpy()
    return result


def build_coverage_matrix(
    tracts: pd.DataFrame,
    candidates: pd.DataFrame,
    threshold_km: float,
    detour_factor: float = 1.0,
) -> np.ndarray:
    """Build binary coverage matrix A[i, j] = 1 iff tract i is within threshold_km of candidate j."""
    if threshold_km <= 0:
        raise ValueError("threshold_km must be positive.")
    dist_km = pairwise_distance_km(
        tracts["rep_x"].to_numpy(dtype=float),
        tracts["rep_y"].to_numpy(dtype=float),
        candidates["proj_x"].to_numpy(dtype=float),
        candidates["proj_y"].to_numpy(dtype=float),
        detour_factor=detour_factor,
    )
    return (dist_km <= threshold_km).astype(np.int8)
