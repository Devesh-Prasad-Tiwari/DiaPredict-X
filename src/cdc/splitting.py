"""
DiaPredict-X: CDC Leakage-Safe Group-Aware Train-Test Splitting
Module: src/cdc/splitting.py

Implements 80:20 train-test splitting using `StratifiedGroupKFold`:
- Guarantees zero group overlap between training and testing folds (zero data leakage).
- Preserves target class distribution in both partitions (~86.07% vs ~13.93%).
- Fully reproducible using a fixed random seed.
"""

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def split_cdc_dataset(
    df: pd.DataFrame,
    group_col: str = "profile_group_id",
    target_col: str = "Diabetes_binary",
    n_splits: int = 5,
    test_fold: int = 0,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Splits the CDC dataset into 80% training and 20% testing sets using StratifiedGroupKFold.
    Ensures identical feature combinations never leak across partitions.
    """
    if group_col not in df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found.")
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found.")

    y = df[target_col].astype(int).values
    groups = df[group_col].values

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(sgkf.split(df, y, groups=groups))

    train_idx, test_idx = splits[test_fold]

    df_train = df.iloc[train_idx].copy().reset_index(drop=True)
    df_test = df.iloc[test_idx].copy().reset_index(drop=True)

    # 1. Verification of Zero Group Overlap
    train_groups = set(df_train[group_col].unique())
    test_groups = set(df_test[group_col].unique())
    overlap = train_groups.intersection(test_groups)

    if len(overlap) > 0:
        raise ValueError(f"CRITICAL LEAKAGE DETECTED: {len(overlap)} groups overlap between train and test!")

    # 2. Class Distribution Analysis
    n_train = len(df_train)
    n_test = len(df_test)
    total = len(df)

    y_train = df_train[target_col]
    y_test = df_test[target_col]

    train_c0 = int((y_train == 0).sum())
    train_c1 = int((y_train == 1).sum())
    test_c0 = int((y_test == 0).sum())
    test_c1 = int((y_test == 1).sum())

    metadata = {
        "splitting_method": "StratifiedGroupKFold",
        "n_splits": n_splits,
        "selected_test_fold": test_fold,
        "random_state": random_state,
        "total_records": total,
        "train": {
            "record_count": n_train,
            "percentage": round((n_train / total) * 100, 2),
            "unique_groups": len(train_groups),
            "class_0_count": train_c0,
            "class_0_pct": round((train_c0 / n_train) * 100, 2),
            "class_1_count": train_c1,
            "class_1_pct": round((train_c1 / n_train) * 100, 2),
            "imbalance_ratio": round(train_c0 / train_c1, 4)
        },
        "test": {
            "record_count": n_test,
            "percentage": round((n_test / total) * 100, 2),
            "unique_groups": len(test_groups),
            "class_0_count": test_c0,
            "class_0_pct": round((test_c0 / n_test) * 100, 2),
            "class_1_count": test_c1,
            "class_1_pct": round((test_c1 / n_test) * 100, 2),
            "imbalance_ratio": round(test_c0 / test_c1, 4)
        },
        "leakage_verification": {
            "group_overlap_count": len(overlap),
            "has_leakage": len(overlap) > 0,
            "train_test_disjoint": True
        }
    }

    return df_train, df_test, metadata

