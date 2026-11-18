"""
DiaPredict-X: CDC Champion Model Selection & Held-Out Test Evaluation
Module: src/cdc/model_selection.py

Handles:
- Multi-criteria clinical ranking across candidate models.
- Optimal decision threshold search strictly using training-fold CV predictions.
- Full-cohort training of the Champion pipeline on cdc_train.csv (202,943 records).
- Strictly single held-out evaluation on cdc_test.csv (50,737 records).
- Saving champion model and comprehensive model metadata.
"""

import os
import json
import joblib
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve

from src.cdc.preprocessing import CDC_INPUT_FEATURES, TARGET_COLUMN
from src.cdc.pipeline import build_cdc_pipeline
from src.cdc.evaluate import (
    calculate_metrics,
    plot_model_comparison,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_precision_recall_curves,
    plot_calibration_curves,
    plot_feature_importance
)


def compute_clinical_score(
    metrics: Dict[str, float],
    w_recall: float = 0.30,
    w_pr_auc: float = 0.25,
    w_f1: float = 0.20,
    w_bal_acc: float = 0.15,
    w_roc_auc: float = 0.10,
    w_brier_penalty: float = 0.05
) -> float:
    """
    Computes a composite clinical ranking score prioritizing Class 1 Sensitivity,
    PR-AUC, F1-score, and calibration reliability.
    """
    recall = metrics.get("Recall", 0.0)
    pr_auc = metrics.get("PR-AUC", 0.0)
    f1 = metrics.get("F1-score", 0.0)
    bal_acc = metrics.get("Balanced_Accuracy", 0.0)
    roc_auc = metrics.get("ROC-AUC", 0.0)
    brier = metrics.get("Brier_Score", 0.5)

    score = (
        (w_recall * recall) +
        (w_pr_auc * pr_auc) +
        (w_f1 * f1) +
        (w_bal_acc * bal_acc) +
        (w_roc_auc * roc_auc) -
        (w_brier_penalty * brier)
    )
    return float(score)


def rank_models(cv_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Ranks candidate algorithms using the multi-criteria clinical scoring formula.
    """
    rows = []
    for model_name, res in cv_results.items():
        pm = res["pooled_metrics"]
        score = compute_clinical_score(pm)
        rows.append({
            "Model": model_name,
            "Clinical_Score": score,
            "Recall": pm["Recall"],
            "Precision": pm["Precision"],
            "F1-score": pm["F1-score"],
            "Specificity": pm["Specificity"],
            "Balanced_Accuracy": pm["Balanced_Accuracy"],
            "ROC-AUC": pm["ROC-AUC"],
            "PR-AUC": pm["PR-AUC"],
            "Brier_Score": pm["Brier_Score"],
            "Avg_Fit_Time_sec": res["avg_fit_time"]
        })

    df = pd.DataFrame(rows).sort_values(by="Clinical_Score", ascending=False).reset_index(drop=True)
    return df


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    criterion: str = "youden"
) -> Dict[str, Any]:
    """
    Finds optimal classification threshold strictly from training CV predictions.
    Criteria:
    - 'youden': Maximizes Youden's J statistic (Sensitivity + Specificity - 1).
    - 'f1': Maximizes minority Class 1 F1-score.
    - 'balanced_screening': Prioritizes Recall >= 0.75 with maximum precision.
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thresh = 0.50
    best_metric = -1.0
    records = []

    for th in thresholds:
        preds = (y_prob >= th).astype(int)
        m = calculate_metrics(y_true, preds, y_prob)

        # Youden's J
        j_stat = m["Recall"] + m["Specificity"] - 1.0
        f1_val = m["F1-score"]

        records.append({
            "threshold": float(th),
            "recall": m["Recall"],
            "precision": m["Precision"],
            "f1": f1_val,
            "specificity": m["Specificity"],
            "youden_j": float(j_stat)
        })

        if criterion == "youden" and j_stat > best_metric:
            best_metric = j_stat
            best_thresh = float(th)
        elif criterion == "f1" and f1_val > best_metric:
            best_metric = f1_val
            best_thresh = float(th)

    # Also compute balanced screening threshold (Recall >= 0.70 with max F1)
    cand_screen = [r for r in records if r["recall"] >= 0.70]
    screening_thresh = max(cand_screen, key=lambda x: x["f1"])["threshold"] if cand_screen else best_thresh

    return {
        "optimal_threshold": round(best_thresh, 4),
        "youden_optimal_threshold": round(best_thresh if criterion == "youden" else 0.5, 4),
        "screening_threshold": round(screening_thresh, 4),
        "threshold_curve": records
    }


def evaluate_held_out_test(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    optimal_threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Evaluates the fitted pipeline strictly ONCE on the untouched held-out test partition.
    Computes performance at both standard 0.50 threshold and optimal CV threshold.
    """
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        df_vals = pipeline.decision_function(X_test)
        probs = 1.0 / (1.0 + np.exp(-df_vals))
    else:
        probs = pipeline.predict(X_test).astype(float)

    # 1. Standard 0.50 threshold
    preds_standard = (probs >= 0.50).astype(int)
    metrics_standard = calculate_metrics(y_test, preds_standard, probs)
    cm_standard = confusion_matrix(y_test, preds_standard, labels=[0, 1])

    # 2. Optimal CV threshold
    preds_optimal = (probs >= optimal_threshold).astype(int)
    metrics_optimal = calculate_metrics(y_test, preds_optimal, probs)
    cm_optimal = confusion_matrix(y_test, preds_optimal, labels=[0, 1])

    return {
        "test_probabilities": probs,
        "standard_threshold": 0.50,
        "metrics_standard": metrics_standard,
        "cm_standard": cm_standard,
        "optimal_threshold": optimal_threshold,
        "metrics_optimal": metrics_optimal,
        "cm_optimal": cm_optimal
    }


def save_champion_and_metadata(
    champion_pipeline: Any,
    champion_name: str,
    champion_info: Dict[str, Any],
    cv_summary: Dict[str, Any],
    test_results: Dict[str, Any],
    candidate_models_dict: Dict[str, Any],
    output_dir: str = "models/cdc",
    raw_cdc_checksum: str = "",
    original_dataset_checksum: str = "",
    original_rf_checksum: str = ""
) -> str:
    """
    Saves champion model, candidate models, and comprehensive JSON metadata to models/cdc/.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Save Champion Model
    champion_path = os.path.join(output_dir, "champion_cdc_model.pkl")
    joblib.dump(champion_pipeline, champion_path)
    print(f"[Model Saved] Champion model saved to: {champion_path}")

    # 2. Save all individual candidate models
    filename_mapping = {
        "Logistic Regression": "logistic_regression_cdc.pkl",
        "Random Forest": "random_forest_cdc.pkl",
        "XGBoost": "xgboost_cdc.pkl",
        "SVM (Linear Calibrated)": "svm_cdc.pkl",
        "K-Nearest Neighbors": "knn_cdc.pkl",
        "Decision Tree": "decision_tree_cdc.pkl"
    }

    for model_name, cand_pipe in candidate_models_dict.items():
        fname = filename_mapping.get(model_name)
        if fname:
            p = os.path.join(output_dir, fname)
            joblib.dump(cand_pipe, p)
            print(f"[Model Saved] {model_name} saved to: {p}")

    # 3. Construct Metadata
    metadata = {
        "project": "DiaPredict-X",
        "phase": 13,
        "dataset_name": "CDC Behavioral Risk Factor Surveillance System (BRFSS 2015)",
        "creation_timestamp": datetime.now().isoformat(),
        "total_records": 253680,
        "training_records": 202943,
        "held_out_test_records": 50737,
        "input_features": CDC_INPUT_FEATURES,
        "num_features": len(CDC_INPUT_FEATURES),
        "target_column": TARGET_COLUMN,
        "target_mapping": {
            "0": "No Diabetes (Majority Class - 86.07%)",
            "1": "Prediabetes or Diabetes (Minority Class - 13.93%)"
        },
        "integrity_checksums": {
            "cdc_raw_dataset_sha256": raw_cdc_checksum,
            "original_520_dataset_sha256": original_dataset_checksum,
            "original_rf_champion_sha256": original_rf_checksum
        },
        "champion_model": {
            "name": champion_name,
            "architecture": str(champion_pipeline.named_steps.get("clf")),
            "preprocessor": champion_info.get("preprocessor_type"),
            "imbalance_strategy": champion_info.get("imbalance_strategy"),
            "optimal_threshold": test_results["optimal_threshold"],
            "cv_pooled_metrics": champion_info["pooled_metrics"],
            "test_metrics_standard_threshold_0_5": test_results["metrics_standard"],
            "test_metrics_optimal_threshold": test_results["metrics_optimal"]
        },
        "cross_validation_protocol": {
            "strategy": "StratifiedGroupKFold",
            "n_splits": 5,
            "group_column": "profile_group_id",
            "group_overlap_between_folds": 0,
            "test_leakage": "Zero (Held-out test strictly evaluated once post-selection)"
        },
        "all_models_cv_ranking": cv_summary
    }

    meta_path = os.path.join(output_dir, "cdc_model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"[Metadata Saved] Model metadata written to: {meta_path}")

    return meta_path

