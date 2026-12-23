"""Transparent, configurable tract-level access need scoring.

Important ethical note:
This composite score is an aggregate geographic planning aid combining public
distance and socioeconomic indicators. It is NOT a validated measure of
individual educational need.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS: dict[str, float] = {
    "distance": 0.35,
    "zero_vehicle": 0.25,
    "poverty": 0.25,
    "no_internet": 0.15,
}


def _minmax_normalize(series: pd.Series, cap_quantile: float | None = None) -> pd.Series:
    s = series.astype(float).copy()
    if s.isna().all():
        return pd.Series(0.0, index=s.index, dtype="float64")
    median_val = float(s.median())
    s = s.fillna(median_val)
    if cap_quantile is not None:
        upper = float(s.quantile(cap_quantile))
        s = s.clip(upper=upper)
    lo = float(s.min())
    hi = float(s.max())
    if hi <= lo:
        return pd.Series(0.0, index=s.index, dtype="float64")
    return ((s - lo) / (hi - lo)).clip(0.0, 1.0)


def normalize_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    raw = dict(DEFAULT_WEIGHTS if weights is None else weights)
    for k, v in raw.items():
        if v < 0:
            raise ValueError(f"Weight for '{k}' must be non-negative, got {v}")
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("Sum of weights must be positive.")
    return {k: float(v) / total for k, v in raw.items()}


def compute_access_scores(
    tracts: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    threshold_km: float = 5.0,
) -> pd.DataFrame:
    """Compute normalized indicator components, composite access need score, and weighted demand."""
    w = normalize_weights(weights)
    df = tracts.copy()

    df["norm_distance"] = _minmax_normalize(df["nearest_outlet_km"], cap_quantile=0.98)
    df["norm_zero_vehicle"] = _minmax_normalize(df["zero_vehicle_rate"])
    df["norm_poverty"] = _minmax_normalize(df["poverty_rate"])
    df["norm_no_internet"] = _minmax_normalize(df["no_internet_rate"])

    df["access_need_score"] = (
        w.get("distance", 0.0) * df["norm_distance"]
        + w.get("zero_vehicle", 0.0) * df["norm_zero_vehicle"]
        + w.get("poverty", 0.0) * df["norm_poverty"]
        + w.get("no_internet", 0.0) * df["norm_no_internet"]
    ).clip(0.0, 1.0)

    df["is_covered_existing"] = df["nearest_outlet_km"] <= threshold_km
    # Weighted population prioritizes high-need tracts while keeping every resident counted
    df["weighted_population"] = df["population"] * (0.25 + 0.75 * df["access_need_score"])
    return df
