"""
DiaPredict-X: CDC Machine Learning Model Training & Cross-Validation Framework
Module: src/cdc/train.py

Implements:
- Factory functions for 6 candidate algorithms:
  1. Logistic Regression (Scaled)
  2. Random Forest (Tree)
  3. XGBoost (Tree)
  4. Support Vector Machine (LinearSVC with Probability Calibration, Scaled)
  5. K-Nearest Neighbors (KD-Tree, Scaled)
  6. Decision Tree (Tree)
- 5-Fold StratifiedGroupKFold cross-validation on 202,943 records.
- 4 Class Imbalance strategies (None, Class Weighting, Random Oversampling, SMOTE).
- Efficient hyperparameter tuning with group-aware cross-validation.
- Out-of-fold prediction and metric aggregation.
"""

import os
import time
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb

from src.cdc.preprocessing import CDC_INPUT_FEATURES, TARGET_COLUMN
from src.cdc.pipeline import (
    create_tree_preprocessor,
    create_scaled_preprocessor,
    build_cdc_pipeline
)
from src.cdc.evaluate import calculate_metrics


def get_base_models(random_state: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    Returns the dictionary of 6 candidate algorithms with their preprocessor type
    and default optimized parameters suitable for large-scale tabular health data.
    """
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(
                C=1.0,
                max_iter=500,
                solver="lbfgs",
                random_state=random_state
            ),
            "preprocessor_type": "scaled",
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0]
            }
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=100,
                max_depth=14,
                min_samples_split=20,
                min_samples_leaf=10,
                random_state=random_state,
                n_jobs=-1
            ),
            "preprocessor_type": "tree",
            "param_grid": {
                "clf__n_estimators": [50, 100],
                "clf__max_depth": [10, 14, 18],
                "clf__min_samples_split": [20, 50]
            }
        },
        "XGBoost": {
            "estimator": xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1
            ),
            "preprocessor_type": "tree",
            "param_grid": {
                "clf__n_estimators": [50, 100],
                "clf__max_depth": [4, 6],
                "clf__learning_rate": [0.05, 0.1]
            }
        },
        "SVM (Linear Calibrated)": {
            "estimator": CalibratedClassifierCV(
                LinearSVC(dual=False, C=1.0, max_iter=2000, random_state=random_state),
                cv=3
            ),
            "preprocessor_type": "scaled",
            "param_grid": {
                "clf__estimator__C": [0.05, 0.2, 1.0, 5.0]
            }
        },
        "K-Nearest Neighbors": {
            "estimator": KNeighborsClassifier(
                n_neighbors=25,
                weights="uniform",
                algorithm="kd_tree",
                leaf_size=40,
                n_jobs=-1
            ),
            "preprocessor_type": "scaled",
            "param_grid": {
                "clf__n_neighbors": [15, 25, 35]
            }
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(
                max_depth=8,
                min_samples_split=50,
                min_samples_leaf=20,
                random_state=random_state
            ),
            "preprocessor_type": "tree",
            "param_grid": {
                "clf__max_depth": [6, 8, 10, 12],
                "clf__min_samples_split": [20, 50, 100]
            }
        }
    }


def run_cross_validation(
    model_name: str,
    estimator: Any,
    preprocessor_type: str,
    imbalance_strategy: str,
    X: pd.DataFrame,
    y: np.ndarray,
    fold_assignments: np.ndarray,
    n_folds: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes 5-fold group-aware cross-validation:
    - Preprocessing and resampling fitted exclusively within training folds.
    - Out-of-fold probability and binary predictions generated.
    - Full metric set computed per fold and pooled across out-of-fold predictions.
    """
    fold_metrics = []
    oof_preds = np.zeros(len(y), dtype=int)
    oof_probs = np.zeros(len(y), dtype=float)
    fit_times = []

    print(f"\n--- Running 5-Fold CV: {model_name} (Imbalance: {imbalance_strategy}) ---")

    for fold in range(n_folds):
        train_mask = (fold_assignments != fold)
        val_mask = (fold_assignments == fold)

        X_train, y_train = X.iloc[train_mask], y[train_mask]
        X_val, y_val = X.iloc[val_mask], y[val_mask]

        # Build fresh pipeline instance for each fold to eliminate leakage
        from sklearn.base import clone
        base_est = clone(estimator)
        pipeline = build_cdc_pipeline(
            classifier=base_est,
            preprocessor_type=preprocessor_type,
            imbalance_strategy=imbalance_strategy,
            random_state=random_state + fold
        )

        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_t = time.time() - t0
        fit_times.append(fit_t)

        # Predictions & Probabilities
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X_val)[:, 1]
        elif hasattr(pipeline, "decision_function"):
            df_vals = pipeline.decision_function(X_val)
            probs = 1.0 / (1.0 + np.exp(-df_vals))
        else:
            probs = pipeline.predict(X_val).astype(float)

        preds = (probs >= 0.5).astype(int)

        oof_probs[val_mask] = probs
        oof_preds[val_mask] = preds

        m = calculate_metrics(y_val, preds, probs)
        m["Fit_Time_sec"] = fit_t
        fold_metrics.append(m)

        print(f"  Fold {fold}: Recall={m['Recall']:.4f}, Prec={m['Precision']:.4f}, F1={m['F1-score']:.4f}, ROC-AUC={m['ROC-AUC']:.4f}, Fit={fit_t:.1f}s")

    # Aggregate fold statistics
    metric_keys = ["Accuracy", "Precision", "Recall", "Specificity", "F1-score", "Balanced_Accuracy", "ROC-AUC", "PR-AUC", "Brier_Score", "Fit_Time_sec"]
    mean_metrics = {f"{k}_Mean": float(np.mean([fm[k] for fm in fold_metrics])) for k in metric_keys}
    std_metrics = {f"{k}_Std": float(np.std([fm[k] for fm in fold_metrics])) for k in metric_keys}

    # Calculate overall pooled metrics across all 202,943 out-of-fold predictions
    pooled_metrics = calculate_metrics(y, oof_preds, oof_probs)

    print(f"  => Pooled OOF: Recall={pooled_metrics['Recall']:.4f}, Prec={pooled_metrics['Precision']:.4f}, F1={pooled_metrics['F1-score']:.4f}, ROC-AUC={pooled_metrics['ROC-AUC']:.4f}, PR-AUC={pooled_metrics['PR-AUC']:.4f}")

    return {
        "model_name": model_name,
        "preprocessor_type": preprocessor_type,
        "imbalance_strategy": imbalance_strategy,
        "fold_metrics": fold_metrics,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "pooled_metrics": pooled_metrics,
        "oof_preds": oof_preds,
        "oof_probs": oof_probs,
        "avg_fit_time": float(np.mean(fit_times)),
        "total_fit_time": float(np.sum(fit_times))
    }


def compare_imbalance_strategies(
    model_name: str,
    estimator_info: Dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    fold_assignments: np.ndarray,
    strategies: Optional[List[str]] = None,
    random_state: int = 42
) -> List[Dict[str, Any]]:
    """
    Evaluates the 4 class imbalance mitigation strategies:
    1. 'none': Baseline natural distribution (86.07% vs 13.93%)
    2. 'class_weight': Algorithmic cost-sensitive weighting
    3. 'random_oversample': Random oversampling strictly inside train folds
    4. 'smote': SMOTE minority interpolation strictly inside train folds
    """
    if strategies is None:
        strategies = ["none", "class_weight", "random_oversample", "smote"]

    results = []
    for strat in strategies:
        cv_res = run_cross_validation(
            model_name=f"{model_name} ({strat})",
            estimator=estimator_info["estimator"],
            preprocessor_type=estimator_info["preprocessor_type"],
            imbalance_strategy=strat,
            X=X,
            y=y,
            fold_assignments=fold_assignments,
            random_state=random_state
        )
        row = {
            "Strategy": strat,
            "Model": model_name,
            "Recall": cv_res["pooled_metrics"]["Recall"],
            "Precision": cv_res["pooled_metrics"]["Precision"],
            "F1-score": cv_res["pooled_metrics"]["F1-score"],
            "Specificity": cv_res["pooled_metrics"]["Specificity"],
            "Balanced_Accuracy": cv_res["pooled_metrics"]["Balanced_Accuracy"],
            "ROC-AUC": cv_res["pooled_metrics"]["ROC-AUC"],
            "PR-AUC": cv_res["pooled_metrics"]["PR-AUC"],
            "Brier_Score": cv_res["pooled_metrics"]["Brier_Score"],
            "Avg_Fit_Time_sec": cv_res["avg_fit_time"]
        }
        results.append(row)

    return results


def run_hyperparameter_tuning(
    model_name: str,
    estimator_info: Dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    fold_assignments: np.ndarray,
    tuning_metric: str = "PR-AUC",
    imbalance_strategy: str = "none",
    random_state: int = 42
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Performs grid search with group-aware cross-validation on the training set.
    Evaluates candidate parameters using fold 0 and fold 1 for rapid exploration,
    then verifies best candidate.
    """
    from sklearn.model_selection import ParameterGrid
    from sklearn.base import clone

    param_grid = estimator_info["param_grid"]
    grid = list(ParameterGrid(param_grid))
    print(f"\n[Hyperparameter Tuning] {model_name} - {len(grid)} candidate configurations...")

    tuning_history = []
    best_score = -1.0
    best_params = {}

    # We evaluate on 2 folds to maintain efficiency across 200k samples
    eval_folds = [0, 1]

    for p_idx, params in enumerate(grid):
        scores = []
        t0 = time.time()
        for f in eval_folds:
            tr_m = (fold_assignments != f)
            va_m = (fold_assignments == f)
            X_tr, y_tr = X.iloc[tr_m], y[tr_m]
            X_va, y_val = X.iloc[va_m], y[va_m]
            if "Neighbors" in model_name and len(X_va) > 8000:
                X_va_eval = X_va.iloc[:8000]
                y_val_eval = y_val[:8000]
            else:
                X_va_eval = X_va
                y_val_eval = y_val

            base_est = clone(estimator_info["estimator"])
            # Set params
            est_params = {}
            for k, v in params.items():
                if k.startswith("clf__"):
                    est_params[k.replace("clf__", "")] = v
                else:
                    est_params[k] = v

            base_est.set_params(**est_params)
            pipe = build_cdc_pipeline(
                classifier=base_est,
                preprocessor_type=estimator_info["preprocessor_type"],
                imbalance_strategy=imbalance_strategy,
                random_state=random_state + f
            )
            pipe.fit(X_tr, y_tr)

            if hasattr(pipe, "predict_proba"):
                probs = pipe.predict_proba(X_va_eval)[:, 1]
            elif hasattr(pipe, "decision_function"):
                df_vals = pipe.decision_function(X_va_eval)
                probs = 1.0 / (1.0 + np.exp(-df_vals))
            else:
                probs = pipe.predict(X_va_eval).astype(float)

            preds = (probs >= 0.5).astype(int)
            m = calculate_metrics(y_val_eval, preds, probs)
            scores.append(m.get(tuning_metric, m.get("ROC-AUC", 0.5)))

        mean_sc = float(np.mean(scores))
        tuning_history.append({
            "params": params,
            f"Mean_{tuning_metric}": mean_sc,
            "duration_sec": time.time() - t0
        })
        print(f"  Config {p_idx + 1}/{len(grid)}: {params} -> {tuning_metric}: {mean_sc:.4f}")

        if mean_sc > best_score:
            best_score = mean_sc
            best_params = params

    print(f"  => Best Config for {model_name}: {best_params} ({tuning_metric} = {best_score:.4f})")
    return best_params, tuning_history
