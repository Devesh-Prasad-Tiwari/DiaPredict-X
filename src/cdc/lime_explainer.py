"""
DiaPredict-X: CDC LIME Explainability Engine
Module: src/cdc/lime_explainer.py

Implements LimeTabularExplainer for the CDC Champion XGBoost model:
- Configured with the empirical training distribution of 21 survey features.
- Converts perturbed synthetic arrays into proper DataFrames to ensure pipeline compatibility.
- Explains individual patient instances with local surrogate linear models.
- Generates publication-quality horizontal bar charts of local feature attributions.
- Target orientation: Class 1 = Prediabetes / Diabetes.
"""

import os
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import lime
import lime.lime_tabular

from src.cdc.preprocessing import (
    CDC_INPUT_FEATURES,
    BINARY_FEATURES,
    ORDINAL_FEATURES,
    CONTINUOUS_FEATURES,
    TARGET_COLUMN
)

PRIMARY_BLUE = "#1e3a8a"
SECONDARY_BLUE = "#0284c7"
DANGER_RED = "#ef4444"
SUCCESS_GREEN = "#10b981"
BORDER_COLOR = "#cbd5e1"


class CDC_LIMEExplainer:
    """
    Unified LIME Explainability Engine for CDC Tabular Health Indicators.
    Wraps LimeTabularExplainer with DataFrame-aware prediction wrappers.
    """

    def __init__(
        self,
        model_pipeline: Any,
        training_df: pd.DataFrame,
        background_samples: int = 5000,
        random_state: int = 42
    ):
        """
        Initializes LimeTabularExplainer with representative background data.
        """
        self.pipeline = model_pipeline
        self.feature_names = CDC_INPUT_FEATURES
        self.random_state = random_state

        # Sample background data if large
        if len(training_df) > background_samples:
            sample_df = training_df[self.feature_names].sample(
                n=background_samples,
                random_state=random_state
            )
        else:
            sample_df = training_df[self.feature_names]

        self.background_matrix = sample_df.values

        # Identify categorical feature indices (binary + ordinal)
        categorical_indices = [
            i for i, f in enumerate(self.feature_names)
            if f in BINARY_FEATURES or f in ORDINAL_FEATURES
        ]

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.background_matrix,
            feature_names=self.feature_names,
            class_names=["No Diabetes", "Prediabetes/Diabetes"],
            categorical_features=categorical_indices,
            mode="classification",
            random_state=random_state,
            discretize_continuous=True
        )

    def _predict_fn(self, arr: np.ndarray) -> np.ndarray:
        """
        Prediction callback for LIME:
        Converts perturbed synthetic numpy arrays into a DataFrame with canonical
        column names so Scikit-learn ColumnTransformer operates without error.
        """
        if not isinstance(arr, pd.DataFrame):
            df = pd.DataFrame(arr, columns=self.feature_names)
        else:
            df = arr[self.feature_names]
        return self.pipeline.predict_proba(df)

    def explain_local(
        self,
        x_row: Union[pd.Series, pd.DataFrame, dict],
        num_features: int = 10
    ) -> Dict[str, Any]:
        """
        Explains an individual patient record using LIME:
        - Extracts local prediction probability for Class 1.
        - Calculates surrogate linear model R^2 (local fidelity).
        - Separates positive risk contributors and negative protective factors.
        """
        if isinstance(x_row, dict):
            row_vals = np.array([x_row[f] for f in self.feature_names])
            input_dict = x_row
        elif isinstance(x_row, pd.Series):
            row_vals = x_row[self.feature_names].values
            input_dict = x_row[self.feature_names].to_dict()
        elif isinstance(x_row, pd.DataFrame):
            row_vals = x_row[self.feature_names].iloc[0].values
            input_dict = x_row[self.feature_names].iloc[0].to_dict()
        else:
            row_vals = np.asarray(x_row)
            input_dict = dict(zip(self.feature_names, row_vals))

        # Explain instance for Class 1 (Prediabetes/Diabetes)
        exp = self.explainer.explain_instance(
            data_row=row_vals,
            predict_fn=self._predict_fn,
            num_features=num_features,
            labels=(1,)
        )

        # Actual pipeline prediction
        pred_probs = self._predict_fn(row_vals.reshape(1, -1))[0]
        actual_prob = float(pred_probs[1])

        # Local explanation attributes for class 1
        feature_weights = exp.as_list(label=1)
        local_pred = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else actual_prob
        fidelity_r2 = float(exp.score) if hasattr(exp, "score") else 1.0
        intercept = float(exp.intercept[1]) if hasattr(exp, "intercept") and 1 in exp.intercept else 0.0

        positive_factors = []
        negative_factors = []
        ranked_rules = []

        for rule_str, weight in feature_weights:
            item = {
                "rule": rule_str,
                "weight": float(weight),
                "abs_weight": float(abs(weight))
            }
            ranked_rules.append(item)
            if weight > 0:
                positive_factors.append(item)
            else:
                negative_factors.append(item)

        return {
            "input_features": input_dict,
            "actual_probability": actual_prob,
            "local_surrogate_prediction": local_pred,
            "local_fidelity_r2": fidelity_r2,
            "local_intercept": intercept,
            "feature_weights": feature_weights,
            "ranked_rules": ranked_rules,
            "positive_contributors": positive_factors,
            "negative_contributors": negative_factors,
            "lime_explanation_object": exp
        }

    def plot_local_explanation(
        self,
        local_explanation: Dict[str, Any],
        save_path: str,
        title: Optional[str] = None
    ) -> None:
        """
        Renders and saves a horizontal bar chart of the LIME local surrogate weights.
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        rules = [item["rule"] for item in local_explanation["ranked_rules"]][::-1]
        weights = [item["weight"] for item in local_explanation["ranked_rules"]][::-1]

        colors = [DANGER_RED if w > 0 else SECONDARY_BLUE for w in weights]

        plt.figure(figsize=(10, 6), dpi=300)
        sns.set_theme(style="whitegrid")

        y_pos = np.arange(len(rules))
        bars = plt.barh(y_pos, weights, color=colors, edgecolor=BORDER_COLOR)

        plt.yticks(y_pos, rules, fontsize=10)
        plt.xlabel("LIME Local Weight (Impact on Class 1 Probability)", fontsize=11, fontweight="semibold")

        prob = local_explanation["actual_probability"]
        r2 = local_explanation["local_fidelity_r2"]
        default_title = (
            f"DiaPredict-X (CDC): Local LIME Explanation\n"
            f"Model Predicted Risk P(Y=1) = {prob*100:.1f}% | Local Surrogate Fidelity R² = {r2:.3f}"
        )
        plt.title(title if title else default_title, fontsize=12, fontweight="bold", pad=12)

        # Legend handles
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=DANGER_RED, label="Risk-Increasing Indicator (Weight > 0)"),
            Patch(facecolor=SECONDARY_BLUE, label="Risk-Reducing / Protective Indicator (Weight < 0)")
        ]
        plt.legend(handles=legend_elements, loc="lower right", frameon=True, fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

