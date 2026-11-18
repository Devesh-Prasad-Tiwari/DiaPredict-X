"""
DiaPredict-X: CDC Dataset Preprocessing & Validation Module
Module: src/cdc/preprocessing.py

Provides:
- 21 input features specification and taxonomy.
- Schema, boundary, and data type validation.
- Clean integer encoding of binary, ordinal, and discrete indicators.
- Memory optimization and canonical column ordering.
"""

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from src.cdc.grouping import generate_profile_groups

TARGET_COLUMN = "Diabetes_binary"

CDC_INPUT_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
]

BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"
]

ORDINAL_FEATURES = ["Age", "Education", "Income", "GenHlth"]

CONTINUOUS_FEATURES = ["BMI", "MentHlth", "PhysHlth"]


def validate_cdc_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates:
    - Target column presence and binary domain {0, 1}.
    - Exactly 21 input features present with original names.
    - Zero missing values.
    - Expected row count (253,680).
    """
    errors = []

    # Check target
    if TARGET_COLUMN not in df.columns:
        errors.append(f"Target column '{TARGET_COLUMN}' is missing.")
    else:
        target_vals = set(df[TARGET_COLUMN].dropna().unique())
        if not target_vals.issubset({0.0, 1.0, 0, 1}):
            errors.append(f"Unexpected target values: {target_vals}. Must be strictly subset of {{0, 1}}.")

    # Check features
    missing_feats = [f for f in CDC_INPUT_FEATURES if f not in df.columns]
    if missing_feats:
        errors.append(f"Missing input features: {missing_feats}")

    # Check missing values
    null_count = int(df.isnull().sum().sum())
    if null_count > 0:
        errors.append(f"Found {null_count} null/missing values in dataset.")

    # Check row count
    if len(df) != 253680:
        errors.append(f"Expected 253,680 rows, but found {len(df)} rows.")

    is_valid = len(errors) == 0
    return {
        "is_valid": is_valid,
        "errors": errors,
        "n_rows": len(df),
        "n_features": len(CDC_INPUT_FEATURES),
        "target_column": TARGET_COLUMN,
        "missing_values": null_count
    }


def prepare_cdc_encoded_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validates, standardizes data types, computes `profile_group_id`, and formats canonical column layout:
    [profile_group_id, Diabetes_binary, HighBP, HighChol, ..., Income]
    """
    val_report = validate_cdc_dataset(df)
    if not val_report["is_valid"]:
        raise ValueError(f"CDC Dataset Validation failed: {val_report['errors']}")

    # Clean integer casting
    df_clean = df.copy()
    for col in CDC_INPUT_FEATURES:
        df_clean[col] = df_clean[col].astype(int)
    df_clean[TARGET_COLUMN] = df_clean[TARGET_COLUMN].astype(int)

    # Deterministic profile hashing
    group_ids, _ = generate_profile_groups(df_clean, CDC_INPUT_FEATURES)
    df_clean["profile_group_id"] = group_ids

    # Canonical column arrangement: group_id, target, then 21 features
    ordered_cols = ["profile_group_id", TARGET_COLUMN] + CDC_INPUT_FEATURES
    df_encoded = df_clean[ordered_cols]

    summary = {
        "total_records": len(df_encoded),
        "total_columns": len(df_encoded.columns),
        "input_features_count": len(CDC_INPUT_FEATURES),
        "unique_groups_count": df_encoded["profile_group_id"].nunique(),
        "memory_usage_mb": round(df_encoded.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    }

    return df_encoded, summary

