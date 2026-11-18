"""
DiaPredict-X: CDC SHAP Explainability Engine
Module: src/cdc/explainability.py

Implements TreeExplainer for the CDC Champion XGBoost model:
- Global feature attribution: Summary Beeswarm, Bar plot, Dependence scatter plots, Interaction analysis.
- Local patient-level explanations: Waterfall plots, feature risk decomposition.
- Exact efficiency axiom verification (sum of SHAP values + base value == log-odds margin).
- Probability conversion via logistic sigmoid transformation.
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
import shap

from src.cdc.preprocessing import CDC_INPUT_FEATURES, TARGET_COLUMN

PRIMARY_BLUE = "#1e3a8a"
SECONDARY_BLUE = "#0284c7"
ACCENT_CYAN = "#06b6d4"
NEUTRAL_DARK = "#1e293b"
DANGER_RED = "#ef4444"
SUCCESS_GREEN = "#10b981"


class CDC_SHAPExplainer:
    """
    Unified SHAP Explainability Engine for CDC Tabular Health Indicators.
    Wraps the trained XGBoost champion model pipeline with shap.TreeExplainer.
    """

    def __init__(self, model_pipeline: Any):
        """
        Initializes TreeExplainer on the fitted XGBoost classifier within the pipeline.
        """
        self.pipeline = model_pipeline
        self.preprocessor = model_pipeline.named_steps["preprocessor"]
        self.clf = model_pipeline.named_steps["clf"]
        self.feature_names = CDC_INPUT_FEATURES

        # Initialize TreeExplainer
        self.explainer = shap.TreeExplainer(self.clf)
        ev_arr = np.ravel(self.explainer.expected_value)
        self.expected_value = float(ev_arr[0])
        # Base probability from expected margin
        self.base_probability = float(1.0 / (1.0 + np.exp(-self.expected_value)))

    def _prepare_input(self, X: Union[pd.DataFrame, pd.Series, dict, np.ndarray]) -> pd.DataFrame:
        """Ensures input is a clean DataFrame with canonical 21 column names."""
        if isinstance(X, dict):
            return pd.DataFrame([X])[self.feature_names]
        elif isinstance(X, pd.Series):
            return pd.DataFrame([X.to_dict()])[self.feature_names]
        elif isinstance(X, np.ndarray):
            if X.ndim == 1:
                return pd.DataFrame([X], columns=self.feature_names)
            return pd.DataFrame(X, columns=self.feature_names)
        elif isinstance(X, pd.DataFrame):
            return X[self.feature_names].copy()
        else:
            raise TypeError(f"Unsupported input type for SHAP: {type(X)}")

    def explain_global(self, X_sample: pd.DataFrame) -> Tuple[shap.Explanation, pd.DataFrame]:
        """
        Computes SHAP values across an evaluation sample.
        Returns:
        - shap_values Explanation object.
        - DataFrame of global mean absolute SHAP feature importances.
        """
        X_clean = self._prepare_input(X_sample)
        shap_values = self.explainer(X_clean)

        # Calculate mean absolute SHAP values
        mean_abs_shap = np.mean(np.abs(shap_values.values), axis=0)
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Mean_Abs_SHAP": mean_abs_shap,
            "Relative_Importance_Pct": (mean_abs_shap / np.sum(mean_abs_shap)) * 100
        }).sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

        return shap_values, importance_df

    def plot_summary_beeswarm(self, shap_values: shap.Explanation, save_path: str, max_display: int = 15) -> None:
        """Generates and saves the publication-quality SHAP beeswarm summary plot."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(11, 8), dpi=300)
        shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
        plt.title("DiaPredict-X (CDC): Global SHAP Beeswarm Plot (Impact on Log-Odds Risk)", fontsize=13, fontweight="bold", pad=12)
        plt.xlabel("SHAP Value (Impact on Model Log-Odds Output)", fontsize=11, fontweight="semibold")
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    def plot_importance_bar(self, shap_values: shap.Explanation, save_path: str, max_display: int = 15) -> None:
        """Generates and saves the global mean absolute SHAP feature importance bar plot."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(10, 7), dpi=300)
        shap.plots.bar(shap_values, max_display=max_display, show=False)
        plt.title("DiaPredict-X (CDC): Global Feature Importance (Mean |SHAP Value|)", fontsize=13, fontweight="bold", pad=12)
        plt.xlabel("Mean |SHAP Value| (Average Impact on Log-Odds Output)", fontsize=11, fontweight="semibold")
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    def plot_dependence(
        self,
        shap_values: shap.Explanation,
        feature_name: str,
        save_path: str,
        interaction_feature: Optional[str] = "auto"
    ) -> None:
        """Generates and saves a SHAP dependence plot for a specific health indicator."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(9, 6), dpi=300)
        shap.plots.scatter(
            shap_values[:, feature_name],
            color=shap_values[:, interaction_feature] if interaction_feature != "auto" else None,
            show=False
        )
        plt.title(f"DiaPredict-X (CDC): SHAP Dependence Plot — {feature_name}", fontsize=13, fontweight="bold", pad=12)
        plt.xlabel(f"{feature_name} Value", fontsize=11, fontweight="semibold")
        plt.ylabel(f"SHAP Value for {feature_name}", fontsize=11, fontweight="semibold")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    def analyze_interactions(self, X_sample: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """
        Computes pairwise SHAP interaction matrices across an evaluation cohort.
        Returns top pairwise interaction pairs by mean absolute interaction strength.
        """
        X_clean = self._prepare_input(X_sample)
        # Compute interaction values
        inter_vals = self.explainer.shap_interaction_values(X_clean)
        # Mean absolute interaction strength
        mean_abs_inter = np.mean(np.abs(inter_vals), axis=0)

        pairs = []
        n_feats = len(self.feature_names)
        for i in range(n_feats):
            for j in range(i + 1, n_feats):
                pairs.append({
                    "Feature_1": self.feature_names[i],
                    "Feature_2": self.feature_names[j],
                    "Interaction_Strength": float(mean_abs_inter[i, j] * 2) # Off-diagonal total
                })

        inter_df = pd.DataFrame(pairs).sort_values(by="Interaction_Strength", ascending=False).reset_index(drop=True)
        return inter_df.head(top_k)

    def explain_local(self, x_row: Union[pd.Series, pd.DataFrame, dict]) -> Dict[str, Any]:
        """
        Generates individual patient-level explanation:
        - Baseline model output (expected margin and base probability).
        - Individual model margin output f(x).
        - Individual model risk probability P(Y=1|x).
        - Exact efficiency check: sum(phi_j) + phi_0 == f(x).
        - Positive contributors (elevating diabetes/prediabetes risk).
        - Negative contributors (protective / reducing risk).
        - Complete ranked feature attributions.
        """
        x_clean = self._prepare_input(x_row)
        shap_exp = self.explainer(x_clean)
        shap_vals = shap_exp.values[0]
        base_val = float(np.ravel(shap_exp.base_values)[0])

        # Model margin and predicted probability
        margin = float(self.clf.predict(x_clean, output_margin=True)[0])
        prob = float(self.pipeline.predict_proba(x_clean)[0, 1])

        # Exact efficiency additivity verification
        shap_sum = float(np.sum(shap_vals))
        reconstructed_margin = base_val + shap_sum
        additivity_error = abs(reconstructed_margin - margin)

        # Feature decomposition
        positive_factors = []
        negative_factors = []
        all_attributions = []

        for feat_name, val, phi in zip(self.feature_names, x_clean.iloc[0].values, shap_vals):
            item = {
                "feature": feat_name,
                "value": float(val),
                "shap_value": float(phi),
                "abs_shap": float(abs(phi))
            }
            all_attributions.append(item)
            if phi > 0:
                positive_factors.append(item)
            elif phi < 0:
                negative_factors.append(item)

        # Sort factors
        positive_factors = sorted(positive_factors, key=lambda x: x["shap_value"], reverse=True)
        negative_factors = sorted(negative_factors, key=lambda x: x["shap_value"]) # most negative first
        all_attributions = sorted(all_attributions, key=lambda x: x["abs_shap"], reverse=True)

        return {
            "input_features": x_clean.iloc[0].to_dict(),
            "expected_value_margin": base_val,
            "base_probability": float(1.0 / (1.0 + np.exp(-base_val))),
            "prediction_margin": margin,
            "predicted_probability": prob,
            "additivity_sum": reconstructed_margin,
            "additivity_error": additivity_error,
            "additivity_verified": bool(additivity_error < 1e-4),
            "shap_values_raw": shap_vals,
            "shap_explanation_object": shap_exp[0],
            "positive_contributors": positive_factors,
            "negative_contributors": negative_factors,
            "ranked_attributions": all_attributions,
            "top_risk_driver": positive_factors[0]["feature"] if positive_factors else "None",
            "top_protective_factor": negative_factors[0]["feature"] if negative_factors else "None"
        }

    def plot_local_waterfall(self, local_explanation: Dict[str, Any], save_path: str, max_display: int = 12) -> None:
        """Generates and saves the SHAP waterfall plot for an individual patient instance."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(10, 6), dpi=300)
        shap.plots.waterfall(local_explanation["shap_explanation_object"], max_display=max_display, show=False)

        prob = local_explanation["predicted_probability"]
        plt.title(
            f"DiaPredict-X (CDC): Local SHAP Waterfall Plot\nPredicted Risk P(Y=1) = {prob*100:.1f}% | Margin f(x) = {local_explanation['prediction_margin']:.2f}",
            fontsize=12,
            fontweight="bold",
            pad=14
        )
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
