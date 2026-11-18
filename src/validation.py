"""
DiaPredict-X: Validation Framework & Leakage Prevention
Module: src/validation.py

Provides:
- Group-aware cross-validation splitters (StratifiedGroupKFold) for Track A.
- Stratified cross-validation splitters (StratifiedKFold) for Track B.
- Mathematical verification of zero train/test group leakage.
- Class weight calculators and class imbalance mitigation utilities.
- Strict anti-leakage execution guardrails.
"""

from typing import Dict, List, Tuple, Generator, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight


# -----------------------------------------------------------------------------
# TASK 6 & 7: Group-Aware and Stratified Validation Splitters
# -----------------------------------------------------------------------------
def get_group_cv_splitter(
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42
) -> StratifiedGroupKFold:
    """
    Returns a StratifiedGroupKFold cross-validator for Track A (Original 520 records).
    Ensures identical feature profiles (same profile_group_id) are strictly contained
    within either the training or the validation fold, never spanning both.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)


def get_stratified_cv_splitter(
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42
) -> StratifiedKFold:
    """
    Returns a StratifiedKFold cross-validator for Track B (Deduplicated 251 unique profiles).
    Preserves exact class ratios across folds.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)


# -----------------------------------------------------------------------------
# TASK 7: Leakage Verification Guardrails
# -----------------------------------------------------------------------------
def verify_zero_leakage(
    train_groups: np.ndarray,
    val_groups: np.ndarray
) -> bool:
    """
    Asserts that the intersection of training groups and validation groups is empty.
    Raises AssertionError if data leakage is detected.
    """
    train_set = set(train_groups)
    val_set = set(val_groups)
    overlap = train_set.intersection(val_set)
    if len(overlap) > 0:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED: {len(overlap)} duplicate profile groups found in both train and validation sets! Overlap groups: {list(overlap)[:5]}"
        )
    return True


def audit_cross_validation_splits(
    df: pd.DataFrame,
    features: List[str],
    target_col: str,
    group_col: str,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Dict[str, Any]]:
    """
    Runs a full 5-fold cross-validation audit on the provided dataset.
    Verifies:
      1. Zero group leakage across folds.
      2. Train/validation fold dimensions.
      3. Target class balance across folds.
    """
    X = df[features]
    y = df[target_col]
    groups = df[group_col]

    sgkf = get_group_cv_splitter(n_splits=n_splits, shuffle=True, random_state=random_state)
    audit_results = []

    for fold_num, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        train_groups = groups.iloc[train_idx].values
        val_groups = groups.iloc[val_idx].values

        # Strict leakage assertion
        verify_zero_leakage(train_groups, val_groups)

        train_y = y.iloc[train_idx]
        val_y = y.iloc[val_idx]

        fold_stat = {
            "fold": fold_num,
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "train_unique_groups": len(set(train_groups)),
            "val_unique_groups": len(set(val_groups)),
            "group_overlap": 0,
            "train_positive_rate": round(float(train_y.mean() * 100), 2),
            "val_positive_rate": round(float(val_y.mean() * 100), 2),
            "train_pos_count": int(train_y.sum()),
            "train_neg_count": int((train_y == 0).sum()),
            "val_pos_count": int(val_y.sum()),
            "val_neg_count": int((val_y == 0).sum())
        }
        audit_results.append(fold_stat)

    return audit_results


# -----------------------------------------------------------------------------
# TASK 8: Class Imbalance Utilities & Weight Calculations
# -----------------------------------------------------------------------------
def calculate_class_weights(y: pd.Series | np.ndarray) -> Dict[int, float]:
    """
    Computes balanced class weights inversely proportional to class frequencies:
      w_j = n_samples / (n_classes * n_samples_j)
    """
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(cls): round(float(w), 4) for cls, w in zip(classes, weights)}


def get_imbalance_configuration() -> Dict[str, Any]:
    """
    Returns configuration and architectural guidelines for Phase 7 model training.
    Strictly documents that resampling MUST be applied ONLY within CV training folds.
    """
    return {
        "recommended_primary_strategy": "Cost-Sensitive Loss via class_weight='balanced'",
        "secondary_experiment_strategy": "SMOTE (Synthetic Minority Over-sampling Technique) inside Pipeline",
        "tertiary_experiment_strategy": "RandomOverSampler inside Pipeline",
        "leakage_warning": (
            "CRITICAL: Never apply SMOTE or oversampling to the dataset prior to cross-validation. "
            "Resampling must be nested inside an imbalanced-learn Pipeline so only the training fold is oversampled."
        ),
        "primary_evaluation_metrics": [
            "PR-AUC (Average Precision)",
            "ROC-AUC",
            "Balanced Accuracy",
            "Recall / Sensitivity (Minimizing False Negatives in Diabetes Diagnosis)",
            "F1-Score"
        ]
    }

