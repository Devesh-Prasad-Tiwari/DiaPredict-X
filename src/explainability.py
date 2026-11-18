"""
DiaPredict-X: SHAP Explainability Engine
Module: src/explainability.py

Implements TreeExplainer for the champion Random Forest Classifier:
- Global feature attribution: Summary plot, Bar plot, Beeswarm plot, Dependence plots.
- Local patient-level explanations: Waterfall plots, feature contribution decomposition.
- Exact efficiency axiom verification (sum of SHAP values + base value == predict_proba).
- Dual-input support (accepts raw clinical questionnaire strings or numeric matrices).
"""

import os
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

FEATURE_COLUMNS = [
    "Age", "Gender", "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
    "Polyphagia", "Genital thrush", "visual blurring", "Itching",
    "Irritability", "delayed healing", "partial paresis", "muscle stiffness",
    "Alopecia", "Obesity"
]

GENDER_MAP = {"Male": 0, "Female": 1}
SYMPTOM_MAP = {"No": 0, "Yes": 1}


class DiaPredictSHAPExplainer:
    """
    Unified SHAP Explainer for DiaPredict-X.
    Wraps the trained Random Forest pipeline with TreeExplainer.
    """

    def __init__(self, model_pipeline: Any):
        """
        Initializes TreeExplainer using the underlying Random Forest classifier.
        """
        self.pipeline = model_pipeline
        self.encoder = model_pipeline.named_steps["encoder"]
        self.clf = model_pipeline.named_steps["clf"]
        self.feature_names = FEATURE_COLUMNS
        
        # Initialize TreeExplainer on the fitted RandomForestClassifier
        self.explainer = shap.TreeExplainer(self.clf)

    def _prepare_input(self, X: Union[pd.DataFrame, pd.Series, dict, np.ndarray]) -> pd.DataFrame:
        """Standardizes input into an encoded DataFrame with consistent feature names."""
        if isinstance(X, dict):
            X_df = pd.DataFrame([X])
        elif isinstance(X, pd.Series):
            X_df = pd.DataFrame([X])
        elif isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X, columns=self.feature_names[:X.shape[1]])
        else:
            X_df = X.copy()

        # Reorder to match canonical feature list
        X_df = X_df[self.feature_names]
        X_encoded = self.encoder.transform(X_df)
        return X_encoded

    def compute_global_shap(self, X: pd.DataFrame) -> Tuple[shap.Explanation, pd.DataFrame, float]:
        """
        Computes SHAP values across the entire cohort.
        Extracts the Positive class slice (Class 1 = Diabetes Risk).

        Returns:
          - exp_pos: shap.Explanation object for the positive class.
          - importance_df: DataFrame ranking features by mean absolute SHAP value.
          - base_value: Expected baseline positive probability across background.
        """
        X_encoded = self._prepare_input(X)
        exp = self.explainer(X_encoded)

        # Slice positive class explanation (Index 1)
        exp_pos = exp[:, :, 1]
        exp_pos.feature_names = self.feature_names

        # Mean absolute SHAP value calculation
        mean_abs_shap = np.abs(exp_pos.values).mean(axis=0)
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Mean_Abs_SHAP": mean_abs_shap.round(4)
        }).sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

        base_value = float(exp_pos.base_values[0])
        return exp_pos, importance_df, base_value

    def explain_patient(
        self,
        patient_data: Union[pd.DataFrame, pd.Series, dict]
    ) -> Dict[str, Any]:
        """
        Generates individual patient-level SHAP explanation:
        - Actual model prediction and positive risk probability.
        - Baseline risk probability (base_value).
        - Feature-level additive contributions (positive/risk-increasing vs negative/risk-decreasing).
        - Mathematical efficiency verification.
        """
        if isinstance(patient_data, dict):
            p_df = pd.DataFrame([patient_data])
        elif isinstance(patient_data, pd.Series):
            p_df = pd.DataFrame([patient_data])
        else:
            p_df = patient_data.copy()

        p_df = p_df[self.feature_names]

        # Model prediction and probabilities
        pred_binary = int(self.pipeline.predict(p_df)[0])
        pred_label = "Positive" if pred_binary == 1 else "Negative"
        pred_probs = self.pipeline.predict_proba(p_df)[0]
        pos_prob = float(pred_probs[1])

        # Compute SHAP
        X_encoded = self._prepare_input(p_df)
        exp = self.explainer(X_encoded)
        exp_pos_sample = exp[0, :, 1]
        exp_pos_sample.feature_names = self.feature_names

        base_val = float(exp_pos_sample.base_values)
        shap_vals = exp_pos_sample.values

        # Strict efficiency axiom verification: sum(shap) + base == prob
        reconstructed_prob = base_val + float(np.sum(shap_vals))
        diff = abs(pos_prob - reconstructed_prob)
        if diff > 1e-5:
            raise ValueError(f"SHAP Efficiency Axiom violation: prob={pos_prob:.6f}, reconstructed={reconstructed_prob:.6f}")

        # Decompose features into positive and negative risk contributors
        contributions = []
        for feat, raw_val, shap_v in zip(self.feature_names, p_df.iloc[0], shap_vals):
            effect = "Increases Risk" if shap_v > 0 else "Decreases Risk" if shap_v < 0 else "Neutral"
            contributions.append({
                "feature": feat,
                "input_value": raw_val,
                "shap_value": round(float(shap_v), 4),
                "abs_shap": abs(round(float(shap_v), 4)),
                "direction": effect
            })

        contributions_sorted = sorted(contributions, key=lambda x: x["abs_shap"], reverse=True)
        risk_increasing = [c for c in contributions_sorted if c["shap_value"] > 0]
        risk_decreasing = [c for c in contributions_sorted if c["shap_value"] < 0]

        return {
            "prediction_binary": pred_binary,
            "prediction_label": pred_label,
            "positive_probability": round(pos_prob, 4),
            "negative_probability": round(float(pred_probs[0]), 4),
            "base_value": round(base_val, 4),
            "reconstructed_probability": round(reconstructed_prob, 4),
            "all_contributions": contributions_sorted,
            "risk_increasing_features": risk_increasing,
            "risk_decreasing_features": risk_decreasing,
            "shap_explanation_object": exp_pos_sample,
            "raw_input_df": p_df
        }

    # -------------------------------------------------------------------------
    # Visualization Methods
    # -------------------------------------------------------------------------
    def plot_summary(self, exp_pos: shap.Explanation, X_df: pd.DataFrame, output_path: str):
        """Generates global SHAP summary plot (dots colored by feature value)."""
        X_encoded = self._prepare_input(X_df)
        plt.figure(figsize=(11, 7))
        shap.summary_plot(exp_pos, X_encoded, show=False)
        plt.title("DiaPredict-X: Global SHAP Summary Plot (Impact on Positive Risk)", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()

    def plot_feature_importance(self, exp_pos: shap.Explanation, output_path: str):
        """Generates global SHAP mean absolute importance bar plot."""
        plt.figure(figsize=(10, 6))
        shap.plots.bar(exp_pos, show=False, max_display=16)
        plt.title("DiaPredict-X: Global Feature Importance (Mean |SHAP Value|)", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()

    def plot_beeswarm(self, exp_pos: shap.Explanation, output_path: str):
        """Generates global SHAP beeswarm plot."""
        plt.figure(figsize=(11, 7))
        shap.plots.beeswarm(exp_pos, show=False, max_display=16)
        plt.title("DiaPredict-X: SHAP Beeswarm Plot (Feature Impact Distribution)", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()

    def plot_dependence(self, exp_pos: shap.Explanation, feature_name: str, output_path: str):
        """Generates SHAP dependence scatter plot for a given feature."""
        plt.figure(figsize=(9, 6))
        shap.plots.scatter(exp_pos[:, feature_name], show=False)
        plt.title(f"DiaPredict-X: SHAP Dependence Plot for '{feature_name}'", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()

    def plot_waterfall(self, local_exp: shap.Explanation, output_path: str, title: str = "Local Patient Risk Explanation"):
        """Generates SHAP waterfall plot for an individual patient."""
        plt.figure(figsize=(10, 7))
        shap.plots.waterfall(local_exp, show=False, max_display=12)
        plt.title(f"DiaPredict-X: {title}", fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()

