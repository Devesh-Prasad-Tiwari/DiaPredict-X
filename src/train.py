"""
DiaPredict-X: Machine Learning Training Framework
Module: src/train.py

Implements 5 supervised machine learning classifiers:
1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier
4. Support Vector Machine (RBF Kernel)
5. K-Nearest Neighbors

Features:
- Nested cross-validation with inner hyperparameter optimization.
- Preprocessing pipelines tailored per algorithm (StandardScaler on Age vs Passthrough).
- Dual-input compatibility (handles raw string inputs and encoded numeric inputs).
- Support for baseline, class-weighted, and SMOTE/oversampled pipelines via imblearn.
- Zero-leakage verification on each fold.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from src.evaluate import compute_classification_metrics, aggregate_cv_metrics

FEATURE_COLUMNS = [
    "Age", "Gender", "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
    "Polyphagia", "Genital thrush", "visual blurring", "Itching",
    "Irritability", "delayed healing", "partial paresis", "muscle stiffness",
    "Alopecia", "Obesity"
]

GENDER_MAP = {"Male": 0, "Female": 1}
SYMPTOM_MAP = {"No": 0, "Yes": 1}


def _robust_clinical_encoder(X: Any) -> pd.DataFrame:
    """
    Robust dual-input encoder for deployment & pipeline inference.
    If inputs are strings ('Male'/'Female', 'Yes'/'No'), maps them to 0/1.
    If inputs are already numeric 0/1, preserves them.
    Ensures saved pipelines are 100% compatible with future Streamlit inputs.
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=FEATURE_COLUMNS[:getattr(X, "shape", [None, len(FEATURE_COLUMNS)])[1]])
    X_out = X.copy()
    if "Gender" in X_out.columns:
        X_out["Gender"] = X_out["Gender"].map(GENDER_MAP).fillna(X_out["Gender"])
    for col in FEATURE_COLUMNS[2:]:
        if col in X_out.columns:
            X_out[col] = X_out[col].map(SYMPTOM_MAP).fillna(X_out[col])
    return X_out.astype(float)


def build_algorithm_pipeline(
    model_name: str,
    imbalance_mode: str = "none",
    hyperparams: Optional[Dict[str, Any]] = None,
    random_state: int = 42
) -> Any:
    """
    Constructs a complete preprocessing and classifier pipeline tailored to the algorithm.
    """
    steps = []

    # 1. Dual-input encoder step
    steps.append(("encoder", FunctionTransformer(_robust_clinical_encoder, validate=False)))

    # 2. Scaling step based on algorithm mathematical requirements
    if model_name in ["Logistic Regression", "SVM (RBF)", "K-Nearest Neighbors"]:
        scaler = ColumnTransformer(
            transformers=[("scale_age", StandardScaler(), ["Age"])],
            remainder="passthrough"
        )
        steps.append(("scaler", scaler))
    else:
        # Tree-based models (Random Forest, XGBoost) do not require feature scaling
        pass

    # 3. Resampling step (if using imblearn)
    if imbalance_mode == "smote":
        steps.append(("resampler", SMOTE(random_state=random_state)))
    elif imbalance_mode == "random_oversample":
        steps.append(("resampler", RandomOverSampler(random_state=random_state)))

    # 4. Estimator initialization
    cw = "balanced" if imbalance_mode == "class_weight" else None

    if model_name == "Logistic Regression":
        clf = LogisticRegression(
            solver="liblinear",
            class_weight=cw,
            random_state=random_state,
            max_iter=1000
        )
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(
            class_weight=cw,
            random_state=random_state,
            n_jobs=-1
        )
    elif model_name == "XGBoost":
        # scale_pos_weight is approx neg_count / pos_count = 200/320 = 0.625 for weighted mode
        spw = 0.625 if imbalance_mode == "class_weight" else 1.0
        clf = XGBClassifier(
            scale_pos_weight=spw,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1
        )
    elif model_name == "SVM (RBF)":
        clf = SVC(
            kernel="rbf",
            probability=True,
            class_weight=cw,
            random_state=random_state
        )
    elif model_name == "K-Nearest Neighbors":
        clf = KNeighborsClassifier(n_jobs=-1)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # Set parameters if provided
    if hyperparams:
        clf.set_params(**hyperparams)

    steps.append(("clf", clf))

    # Return imblearn Pipeline if resampling used, else standard Pipeline
    if imbalance_mode in ["smote", "random_oversample"]:
        return ImbPipeline(steps)
    return SkPipeline(steps)


def get_hyperparameter_grids() -> Dict[str, Dict[str, List[Any]]]:
    """
    Returns computationally compact hyperparameter grids for tuning small clinical datasets.
    """
    return {
        "Logistic Regression": {
            "clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "clf__penalty": ["l1", "l2"]
        },
        "Random Forest": {
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [4, 6, 8, None],
            "clf__min_samples_split": [2, 4],
            "clf__min_samples_leaf": [1, 2]
        },
        "XGBoost": {
            "clf__n_estimators": [50, 80, 120],
            "clf__max_depth": [3, 4, 5],
            "clf__learning_rate": [0.05, 0.1, 0.2],
            "clf__subsample": [0.8, 1.0]
        },
        "SVM (RBF)": {
            "clf__C": [0.1, 0.5, 1.0, 5.0, 10.0],
            "clf__gamma": ["scale", "auto", 0.05, 0.1]
        },
        "K-Nearest Neighbors": {
            "clf__n_neighbors": [3, 5, 7, 9],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"]
        }
    }


def cross_validate_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series],
    cv_splitter: Any,
    imbalance_mode: str = "none",
    tune: bool = True,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes rigorous 5-fold cross-validation with nested inner tuning and zero leakage verification.
    """
    param_grid = get_hyperparameter_grids().get(model_name, {})
    fold_metrics = []
    
    oof_y_true = []
    oof_y_pred = []
    oof_y_prob = []
    best_params_per_fold = []

    split_args = (X, y, groups) if groups is not None else (X, y)

    for fold_num, (train_idx, val_idx) in enumerate(cv_splitter.split(*split_args), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        # Strict group leakage guard
        if groups is not None:
            train_g = set(groups.iloc[train_idx])
            val_g = set(groups.iloc[val_idx])
            overlap = train_g.intersection(val_g)
            if len(overlap) > 0:
                raise AssertionError(f"LEAKAGE in Fold {fold_num}: {len(overlap)} groups overlap!")

        # Build base pipeline
        base_pipe = build_algorithm_pipeline(
            model_name=model_name,
            imbalance_mode=imbalance_mode,
            random_state=random_state
        )

        if tune and param_grid:
            # Inner 3-fold stratified cross-validation for hyperparameter tuning
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
            grid_search = GridSearchCV(
                estimator=base_pipe,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True
            )
            grid_search.fit(X_train, y_train)
            fitted_pipe = grid_search.best_estimator_
            best_params_per_fold.append(grid_search.best_params_)
        else:
            base_pipe.fit(X_train, y_train)
            fitted_pipe = base_pipe

        # Out-of-fold evaluation on unseen validation fold
        y_val_pred = fitted_pipe.predict(X_val)
        y_val_prob = fitted_pipe.predict_proba(X_val)[:, 1]

        metrics = compute_classification_metrics(y_val, y_val_pred, y_val_prob)
        metrics["fold"] = fold_num
        fold_metrics.append(metrics)

        oof_y_true.extend(y_val.tolist())
        oof_y_pred.extend(y_val_pred.tolist())
        oof_y_prob.extend(y_val_prob.tolist())

    # Aggregate cross-validation performance
    summary = aggregate_cv_metrics(fold_metrics)
    summary["model_name"] = model_name
    summary["imbalance_mode"] = imbalance_mode

    # Overall out-of-fold pooled metrics
    overall_oof_metrics = compute_classification_metrics(
        np.array(oof_y_true),
        np.array(oof_y_pred),
        np.array(oof_y_prob)
    )

    return {
        "model_name": model_name,
        "imbalance_mode": imbalance_mode,
        "summary": summary,
        "fold_metrics": fold_metrics,
        "overall_oof_metrics": overall_oof_metrics,
        "oof_data": {
            "y_true": np.array(oof_y_true),
            "y_pred": np.array(oof_y_pred),
            "y_prob": np.array(oof_y_prob)
        },
        "best_params_per_fold": best_params_per_fold
    }


def fit_final_champion_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    best_params: Optional[Dict[str, Any]] = None,
    imbalance_mode: str = "none",
    random_state: int = 42
) -> Any:
    """
    Fits final deployable pipeline on complete dataset with best hyperparameters.
    Ready for Streamlit inference and Joblib persistence.
    """
    pipe = build_algorithm_pipeline(
        model_name=model_name,
        imbalance_mode=imbalance_mode,
        hyperparams=best_params,
        random_state=random_state
    )
    pipe.fit(X, y)
    return pipe

