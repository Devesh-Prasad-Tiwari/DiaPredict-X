"""
DiaPredict-X: CDC Preprocessing & Imbalance Pipeline Architecture
Module: src/cdc/pipeline.py

Builds reusable, leakage-safe Scikit-learn and Imbalanced-Learn pipelines:
- Tree-based preprocessor: Preserves ordinal and discrete values without unnecessary scaling.
- Scaled preprocessor: Standardizes continuous/count and ordinal scales for Linear/SVM/KNN models.
- Imbalance mitigation wrappers:
  1. Baseline (No resampling)
  2. Class weighting (algorithmic cost-sensitive learning)
  3. Random Over-sampling (RO)
  4. Synthetic Minority Over-sampling Technique (SMOTE)
- Strictly enforces that transformations and resampling occur ONLY during training fold fitting.
"""

from typing import Dict, List, Any, Optional
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE

from src.cdc.preprocessing import (
    CDC_INPUT_FEATURES,
    BINARY_FEATURES,
    ORDINAL_FEATURES,
    CONTINUOUS_FEATURES
)


def create_tree_preprocessor() -> ColumnTransformer:
    """
    Creates preprocessing pipeline for Tree-based algorithms (Random Forest, XGBoost, Decision Tree).
    - Preserves native integer/ordinal scales.
    - Zero unnecessary feature distortion or scaling.
    """
    return ColumnTransformer(
        transformers=[
            ("passthrough_all", "passthrough", CDC_INPUT_FEATURES)
        ],
        remainder="drop"
    )


def create_scaled_preprocessor(scaler_type: str = "standard") -> ColumnTransformer:
    """
    Creates preprocessing pipeline for Distance-based and Linear models (Logistic Regression, SVM, KNN).
    - Continuous features (BMI, MentHlth, PhysHlth): Standardized via StandardScaler.
    - Ordinal features (Age, Education, Income, GenHlth): Scaled preserving monotonic rank order (NO one-hot encoding).
    - Binary features (HighBP, HighChol, etc.): Passed through as native 0/1.
    """
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()

    return ColumnTransformer(
        transformers=[
            ("continuous_scaler", scaler, CONTINUOUS_FEATURES),
            ("ordinal_scaler", scaler, ORDINAL_FEATURES),
            ("binary_passthrough", "passthrough", BINARY_FEATURES)
        ],
        remainder="drop"
    )


def build_cdc_pipeline(
    classifier: Any,
    preprocessor_type: str = "tree",
    imbalance_strategy: str = "none",
    random_state: int = 42
) -> Any:
    """
    Builds a complete, leakage-safe pipeline.
    
    Parameters:
    - classifier: Fitted or unfitted Scikit-learn / XGBoost estimator.
    - preprocessor_type: 'tree' (passthrough) or 'scaled' (StandardScaler for continuous/ordinal).
    - imbalance_strategy:
        * 'none': Baseline model.
        * 'class_weight': Algorithmic cost-sensitive weighting (adjusts estimator parameter).
        * 'random_oversample': Random oversampling applied strictly within training folds.
        * 'smote': SMOTE synthetic oversampling applied strictly within training folds.
    - random_state: Reproducibility seed.
    """
    preprocessor = create_tree_preprocessor() if preprocessor_type == "tree" else create_scaled_preprocessor()

    # Handle algorithmic class weighting if requested
    if imbalance_strategy == "class_weight":
        if hasattr(classifier, "class_weight"):
            classifier.set_params(class_weight="balanced")
        elif hasattr(classifier, "scale_pos_weight"):
            # Approx 6.18:1 negative to positive ratio
            classifier.set_params(scale_pos_weight=6.18)

    # Build Pipeline based on resampling requirements
    if imbalance_strategy in ["none", "class_weight"]:
        return Pipeline([
            ("preprocessor", preprocessor),
            ("clf", classifier)
        ])
    elif imbalance_strategy == "random_oversample":
        ros = RandomOverSampler(random_state=random_state)
        return ImbPipeline([
            ("preprocessor", preprocessor),
            ("sampler", ros),
            ("clf", classifier)
        ])
    elif imbalance_strategy == "smote":
        smote = SMOTE(random_state=random_state)
        return ImbPipeline([
            ("preprocessor", preprocessor),
            ("sampler", smote),
            ("clf", classifier)
        ])
    else:
        raise ValueError(f"Unknown imbalance_strategy: '{imbalance_strategy}'. Expected: 'none', 'class_weight', 'random_oversample', 'smote'.")

