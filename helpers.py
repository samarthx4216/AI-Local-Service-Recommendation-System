"""
utils/helpers.py
----------------
Shared utility functions used across scripts and the Streamlit app.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def compute_suitability(df: pd.DataFrame) -> pd.Series:
    """
    Rule-based suitability score (mirrors the generation formula).
    Useful as a quick baseline without loading any model.
    """
    score = (
        (df["rating"] / 5.0)                  * 40
        + (df["experience_yrs"] / 30.0)        * 25
        + (df["completed_jobs"] / 500.0)       * 15
        - (df["price_per_hr"] / 150.0)         * 10
        - (df["distance_km"] / 50.0)           * 10
        + df["available"]                      * 5
    )
    return score.clip(0, 100).round(2)


def filter_workers(
    df: pd.DataFrame,
    service_type: str,
    max_price: float,
    max_distance: float,
    min_rating: float,
    available_only: bool = True,
) -> pd.DataFrame:
    """Apply user-specified filters and return a copy."""
    mask = (
        (df["service_type"]  == service_type)
        & (df["price_per_hr"] <= max_price)
        & (df["distance_km"]  <= max_distance)
        & (df["rating"]       >= min_rating)
    )
    if available_only:
        mask &= df["available"] == 1
    return df[mask].copy().reset_index(drop=True)


def top_n(df: pd.DataFrame, score_col: str, n: int = 3) -> pd.DataFrame:
    """Return the top-n rows sorted by score_col descending."""
    return df.nlargest(n, score_col).reset_index(drop=True)
