"""
DiaPredict-X: LIME Explainability Engine
Module: src/lime_explainer.py

Implements LimeTabularExplainer for the champion Random Forest Classifier:
- Local interpretable surrogate model for individual patient risk predictions.
- Feature contribution decomposition into positive (risk-increasing) and negative (risk-decreasing) weights.
- Comparison with SHAP explanations.
- Publication-grade visualization of local LIME explanations.
"""

import os
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

FEATURE_COLUMNS = [
    "Age", "Gender", "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
    "Polyphagia", "Genital thrush", "visual blurring", "Itching",
    "Irritability", "delayed healing", "partial paresis", "muscle stiffness",
    "Alopecia", "Obesity"
]


class DiaPredictLIMEExplainer:
    """
    Unified LIME Explainer for DiaPredict-X.
    Wraps LimeTabularExplainer with automated data preparation and visualizers.
    """

    def __init__(self, model_pipeline: Any, background_df: pd.DataFrame, random_state: int = 42):
        """
        Initializes LimeTabularExplainer using background data distribution.
        """
        self.pipeline = model_pipeline
        self.encoder = model_pipeline.named_steps["encoder"]
        self.feature_names = FEATURE_COLUMNS
        
        # Prepare background data
        bg_features = background_df[self.feature_names].copy()
        self.bg_encoded = self.encoder.transform(bg_features)
        
        # Categorical feature indices (all features except Age at index 0)
        self.cat_indices = list(range(1, len(self.feature_names)))
        
        # Categorical names dictionary for clear interpretation
        cat_names = {
            1: ["Male (0)", "Female (1)"],
        }
        for idx in range(2, len(self.feature_names)):
            cat_names[idx] = ["No (0)", "Yes (1)"]

        self.explainer = LimeTabularExplainer(
            training_data=self.bg_encoded.values,
            feature_names=self.feature_names,
            class_names=["Negative", "Positive"],
            categorical_features=self.cat_indices,
            categorical_names=cat_names,
            mode="classification",
            random_state=random_state
        )

    def _predict_wrapper(self, x_array: np.ndarray) -> np.ndarray:
        """Prediction adapter ensuring 2D numpy arrays pass correctly to the pipeline."""
        df_in = pd.DataFrame(x_array, columns=self.feature_names)
        return self.pipeline.predict_proba(df_in)

    def explain_patient(
        self,
        patient_data: Union[pd.DataFrame, pd.Series, dict],
        num_features: int = 10
    ) -> Dict[str, Any]:
        """
        Generates individual patient-level LIME explanation.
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

        # Encode input row
        encoded_row = self.encoder.transform(p_df).iloc[0].values

        # Generate LIME explanation for positive class (label 1)
        lime_exp = self.explainer.explain_instance(
            data_row=encoded_row,
            predict_fn=self._predict_wrapper,
            num_features=num_features,
            labels=(1,)
        )

        weights = lime_exp.as_list(label=1)
        
        contributions = []
        for feat_rule, weight in weights:
            direction = "Increases Risk" if weight > 0 else "Decreases Risk"
            contributions.append({
                "rule": feat_rule,
                "weight": round(float(weight), 4),
                "abs_weight": abs(round(float(weight), 4)),
                "direction": direction
            })

        risk_increasing = [c for c in contributions if c["weight"] > 0]
        risk_decreasing = [c for c in contributions if c["weight"] < 0]

        return {
            "prediction_binary": pred_binary,
            "prediction_label": pred_label,
            "positive_probability": round(pos_prob, 4),
            "negative_probability": round(float(pred_probs[0]), 4),
            "lime_explanation_object": lime_exp,
            "contributions": contributions,
            "risk_increasing_features": risk_increasing,
            "risk_decreasing_features": risk_decreasing,
            "raw_input_df": p_df
        }

    def plot_explanation(
        self,
        lime_res: Dict[str, Any],
        output_path: str,
        title: str = "Local LIME Feature Attribution (Positive Class)"
    ):
        """Generates clean, professional horizontal bar plot of LIME feature weights."""
        contribs = lime_res["contributions"]
        # Sort by weight ascending for horizontal plotting
        sorted_contribs = sorted(contribs, key=lambda x: x["weight"])

        rules = [c["rule"] for c in sorted_contribs]
        weights = [c["weight"] for c in sorted_contribs]
        colors = ["#e74c3c" if w > 0 else "#3498db" for w in weights]

        plt.figure(figsize=(10, 6))
        bars = plt.barh(rules, weights, color=colors, edgecolor="black", alpha=0.85)
        plt.axvline(0, color="black", linestyle="-", linewidth=0.8)
        plt.xlabel("LIME Feature Weight (Contribution to Positive Risk)", fontsize=11, fontweight="bold")
        plt.title(f"DiaPredict-X: {title}\nPred: {lime_res['prediction_label']} (Prob = {lime_res['positive_probability']:.1%})",
                  fontsize=12, fontweight="bold", pad=12)

        for bar in bars:
            w = bar.get_width()
            offset = 0.01 if w >= 0 else -0.01
            ha = "left" if w >= 0 else "right"
            plt.text(w + offset, bar.get_y() + bar.get_height() / 2, f"{w:+.3f}",
                     va="center", ha=ha, fontsize=9, fontweight="bold")

        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()

