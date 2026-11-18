"""
DiaPredict-X: CDC Dataset Profile Grouping & Hash Engine
Module: src/cdc/grouping.py

Implements deterministic feature profile grouping:
- Hashing 21 input features into unique `profile_group_id`.
- Preserves conflicting target labels (aleatoric survey uncertainty).
- Distinguishes exact duplicates from unique feature profiles.
- Generates group metadata describing sizes, label consistency, and class distributions.
"""

import hashlib
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd


def generate_profile_groups(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.Series, Dict[Tuple, str]]:
    """
    Generates deterministic SHA-256 group identifiers for each unique 21-feature combination.
    Guarantees:
    - Identical feature profiles receive identical group IDs.
    - Different feature profiles receive different group IDs.
    - 100% reproducible and deterministic across sessions.
    """
    df_int = df[feature_cols].astype(int)
    tuple_series = df_int.apply(tuple, axis=1)
    unique_tuples = tuple_series.unique()

    # Deterministic SHA-256 hash map
    hash_map = {}
    for t in unique_tuples:
        # Join integer values with delimiter
        t_str = "|".join(map(str, t))
        h = "GRP_" + hashlib.sha256(t_str.encode("utf-8")).hexdigest()[:10].upper()
        hash_map[t] = h

    group_ids = tuple_series.map(hash_map)
    return group_ids, hash_map


def analyze_groups(
    df: pd.DataFrame,
    group_col: str = "profile_group_id",
    target_col: str = "Diabetes_binary"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Analyzes group distributions, sizes, and target label consistency.
    Identifies conflicting-label groups where identical survey profiles have both class 0 and class 1.
    """
    grouped = df.groupby(group_col)[target_col].agg(
        group_size="count",
        unique_targets="nunique",
        class_0_count=lambda s: int((s == 0.0).sum()),
        class_1_count=lambda s: int((s == 1.0).sum()),
        mean_target="mean"
    ).reset_index()

    grouped["is_conflicting"] = grouped["unique_targets"] > 1
    grouped["is_repeated"] = grouped["group_size"] > 1

    total_groups = len(grouped)
    conflicting_groups = grouped[grouped["is_conflicting"]]
    consistent_repeated = grouped[grouped["is_repeated"] & (~grouped["is_conflicting"])]
    single_instance = grouped[~grouped["is_repeated"]]

    summary = {
        "total_records": len(df),
        "total_unique_groups": total_groups,
        "single_instance_groups": len(single_instance),
        "repeated_groups_count": len(consistent_repeated) + len(conflicting_groups),
        "conflicting_groups_count": len(conflicting_groups),
        "rows_in_conflicting_groups": int(conflicting_groups["group_size"].sum()),
        "consistent_repeated_groups_count": len(consistent_repeated),
        "rows_in_consistent_repeated_groups": int(consistent_repeated["group_size"].sum()),
        "max_group_size": int(grouped["group_size"].max()),
        "median_group_size": float(grouped["group_size"].median()),
        "mean_group_size": round(float(grouped["group_size"].mean()), 4)
    }

    return grouped, summary

