"""
DiaPredict-X: Personalized What-If Assessment & Prevention Simulation Engine
Module: src/simulation_engine.py

Provides:
- What-If scenario simulation comparing baseline and modified patient inputs.
- Absolute probability-point and percentage-point difference calculations.
- SHAP attribution shift decomposition (identifying which features drove the model shift).
- Integration with educational recommendations and assessment history storage.
- Publication-grade comparison visualizations.

Strict Non-Causal Guardrail:
What-If simulation is an algorithmic sensitivity analysis showing how the trained
classifier responds to hypothetical feature vectors. It DOES NOT represent longitudinal
clinical intervention outcomes, guaranteed disease prevention, or advice to suppress symptoms.
"""

import os
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from src.explainability import DiaPredictSHAPExplainer, FEATURE_COLUMNS
from src.recommendation_engine import generate_educational_recommendations
from src.assessment_history import save_assessment, BASE_DIR

DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest.pkl")

SIMULATION_DISCLAIMER = (
    "WHAT-IF SIMULATION SENSITIVITY NOTICE: The What-If simulator modifies selected input features "
    "and calculates how the model's predicted probability changes. These results describe model sensitivity "
    "to hypothetical input changes. They do not establish that making the corresponding real-world changes "
    "will produce the displayed reduction in diabetes risk. It does not represent a clinical trial, "
    "longitudinal intervention, or guaranteed biological risk reduction. A lower model score under hypothetical "
    "inputs does not guarantee disease prevention in real life. Never hide, suppress, or ignore medical symptoms."
)


class DiaPredictSimulationEngine:
    """
    Core engine for What-If scenario simulation, comparative explainability,
    and personalized educational assessment.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        """Loads the trained Random Forest pipeline and initializes the SHAP explainer."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model not found at: {model_path}")

        self.pipeline = joblib.load(model_path)
        self.shap_explainer = DiaPredictSHAPExplainer(self.pipeline)
        self.feature_names = FEATURE_COLUMNS

    def validate_input(self, inputs: Dict[str, Any]) -> pd.DataFrame:
        """
        Validates input schema, boundary conditions, and categorical choices.
        Raises ValueError if invalid data is detected.
        """
        if not isinstance(inputs, dict):
            raise TypeError("Inputs must be provided as a dictionary.")

        missing_features = [f for f in self.feature_names if f not in inputs]
        if missing_features:
            raise ValueError(f"Missing required input features: {missing_features}")

        # Validate Age
        try:
            age = float(inputs["Age"])
        except (ValueError, TypeError):
            raise ValueError(f"Invalid Age value: {inputs.get('Age')}. Must be a valid number.")

        if age < 1 or age > 120 or np.isnan(age):
            raise ValueError(f"Age {age} is outside valid clinical physiological bounds [1, 120].")

        # Validate Gender
        gender = str(inputs["Gender"]).capitalize()
        if gender not in ["Male", "Female"]:
            raise ValueError(f"Invalid Gender '{inputs['Gender']}'. Must be 'Male' or 'Female'.")

        # Validate Symptoms
        validated_dict = {"Age": int(round(age)), "Gender": gender}
        for sym in self.feature_names[2:]:
            val = str(inputs[sym]).capitalize()
            if val not in ["Yes", "No"]:
                raise ValueError(f"Invalid value '{inputs[sym]}' for symptom '{sym}'. Must be 'Yes' or 'No'.")
            validated_dict[sym] = val

        return pd.DataFrame([validated_dict])[self.feature_names]

    def run_simulation(
        self,
        baseline_inputs: Dict[str, Any],
        modified_inputs: Dict[str, Any],
        save_to_history: bool = False,
        notes: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes a complete What-If simulation comparing baseline vs modified scenario:
        1. Validates both feature sets.
        2. Computes baseline and modified predictions & probabilities.
        3. Identifies changed features and probability deltas.
        4. Computes SHAP explanation shifts for each changed feature.
        5. Generates evidence-based educational recommendations.
        6. Optionally persists assessment record to SQLite.
        """
        df_base = self.validate_input(baseline_inputs)
        df_mod = self.validate_input(modified_inputs)

        # 1. Model inference
        base_pred_bin = int(self.pipeline.predict(df_base)[0])
        base_pred_label = "Positive" if base_pred_bin == 1 else "Negative"
        base_prob = float(self.pipeline.predict_proba(df_base)[0, 1])

        mod_pred_bin = int(self.pipeline.predict(df_mod)[0])
        mod_pred_label = "Positive" if mod_pred_bin == 1 else "Negative"
        mod_prob = float(self.pipeline.predict_proba(df_mod)[0, 1])

        # 2. Probability deltas
        prob_diff_raw = mod_prob - base_prob
        percentage_point_change = round(prob_diff_raw * 100, 2)
        
        if base_prob > 0:
            relative_change_pct = round(((mod_prob - base_prob) / base_prob) * 100, 2)
        else:
            relative_change_pct = 0.0 if mod_prob == 0 else 100.0

        # 3. Detect changed features
        changed_features = {}
        for col in self.feature_names:
            val_base = df_base[col].iloc[0]
            val_mod = df_mod[col].iloc[0]
            # Convert numpy types to native Python
            if isinstance(val_base, (np.integer, int)):
                val_base = int(val_base)
            if isinstance(val_mod, (np.integer, int)):
                val_mod = int(val_mod)
            if val_base != val_mod:
                changed_features[col] = {
                    "baseline": val_base,
                    "modified": val_mod
                }

        # 4. SHAP comparative analysis
        base_shap = self.shap_explainer.explain_patient(df_base)
        mod_shap = self.shap_explainer.explain_patient(df_mod)

        # Decompose attribution shifts for each feature
        shap_base_dict = {c["feature"]: c["shap_value"] for c in base_shap["all_contributions"]}
        shap_mod_dict = {c["feature"]: c["shap_value"] for c in mod_shap["all_contributions"]}

        feature_shifts = []
        for feat in self.feature_names:
            s_base = shap_base_dict[feat]
            s_mod = shap_mod_dict[feat]
            s_delta = round(s_mod - s_base, 4)
            feature_shifts.append({
                "feature": feat,
                "is_changed": feat in changed_features,
                "baseline_value": df_base[feat].iloc[0],
                "modified_value": df_mod[feat].iloc[0],
                "shap_baseline": s_base,
                "shap_modified": s_mod,
                "shap_shift": s_delta
            })

        # Sort features by absolute SHAP shift
        feature_shifts_sorted = sorted(feature_shifts, key=lambda x: abs(x["shap_shift"]), reverse=True)

        # 5. Educational recommendations
        recs_base = generate_educational_recommendations(baseline_inputs, base_prob, base_pred_label)
        recs_mod = generate_educational_recommendations(modified_inputs, mod_prob, mod_pred_label)

        # 6. Optional persistence
        assessment_id = None
        if save_to_history:
            assessment_id = save_assessment(
                baseline_inputs=baseline_inputs,
                baseline_probability=base_prob,
                baseline_prediction=base_pred_label,
                modified_inputs=modified_inputs,
                modified_probability=mod_prob,
                modified_prediction=mod_pred_label,
                changed_features=changed_features,
                notes=notes
            )

        return {
            "assessment_id": assessment_id,
            "baseline": {
                "inputs": df_base.iloc[0].to_dict(),
                "prediction": base_pred_label,
                "probability": round(base_prob, 4),
                "probability_pct": round(base_prob * 100, 2),
                "shap_contributions": base_shap["all_contributions"],
                "recommendations": recs_base
            },
            "modified": {
                "inputs": df_mod.iloc[0].to_dict(),
                "prediction": mod_pred_label,
                "probability": round(mod_prob, 4),
                "probability_pct": round(mod_prob * 100, 2),
                "shap_contributions": mod_shap["all_contributions"],
                "recommendations": recs_mod
            },
            "comparison": {
                "absolute_probability_diff": round(prob_diff_raw, 4),
                "percentage_point_change": percentage_point_change,
                "relative_change_pct": relative_change_pct,
                "direction": "Decreased Risk Score" if prob_diff_raw < 0 else "Increased Risk Score" if prob_diff_raw > 0 else "No Change",
                "changed_features": changed_features,
                "n_changed_features": len(changed_features),
                "feature_shifts": feature_shifts_sorted
            },
            "disclaimer": SIMULATION_DISCLAIMER
        }

    # -------------------------------------------------------------------------
    # Visualization Methods
    # -------------------------------------------------------------------------
    def plot_scenario_comparison(self, sim_res: Dict[str, Any], output_path: str):
        """
        Generates a 2-panel comparative visualization:
        - Panel 1: Baseline vs Modified Risk Probability Bar Chart.
        - Panel 2: SHAP Attribution Shifts for Changed Features.
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Panel 1: Probability Comparison Bar
        base_p = sim_res["baseline"]["probability_pct"]
        mod_p = sim_res["modified"]["probability_pct"]
        scenarios = ["Baseline Assessment", "What-If Scenario"]
        probs = [base_p, mod_p]
        colors = ["#d9534f" if base_p >= 50 else "#428bca",
                  "#d9534f" if mod_p >= 50 else "#428bca"]

        bars = axes[0].bar(scenarios, probs, color=colors, width=0.45, edgecolor="black", alpha=0.85)
        axes[0].set_ylim(0, 110)
        axes[0].set_ylabel("Estimated Positive Risk Probability (%)", fontsize=11, fontweight="bold")
        axes[0].axhline(50, color="gray", linestyle="--", label="Decision Threshold (50%)")
        axes[0].legend(loc="upper right")

        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}%",
                         ha="center", va="bottom", fontsize=12, fontweight="bold")

        delta_pp = sim_res["comparison"]["percentage_point_change"]
        sign_str = f"+{delta_pp:.1f}" if delta_pp > 0 else f"{delta_pp:.1f}"
        axes[0].set_title(f"Scenario Probability Comparison (Shift: {sign_str} pp)",
                          fontsize=12, fontweight="bold", pad=12)

        # Panel 2: SHAP Shift Decomposition (Top changed or shifted features)
        shifts = sim_res["comparison"]["feature_shifts"]
        # Filter features with non-zero shift
        active_shifts = [s for s in shifts if abs(s["shap_shift"]) > 0.001][:8]
        if not active_shifts:
            active_shifts = shifts[:5]

        feat_labels = [
            f"{s['feature']}\n({s['baseline_value']} -> {s['modified_value']})" if s['is_changed'] else s['feature']
            for s in active_shifts
        ]
        shift_vals = [s["shap_shift"] * 100 for s in active_shifts]
        bar_colors = ["#e74c3c" if v > 0 else "#27ae60" for v in shift_vals]

        y_pos = np.arange(len(active_shifts))
        axes[1].barh(y_pos, shift_vals, color=bar_colors, edgecolor="black", alpha=0.85)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(feat_labels, fontsize=9)
        axes[1].axvline(0, color="black", linestyle="-", linewidth=0.8)
        axes[1].set_xlabel("SHAP Impact Shift (Percentage Points)", fontsize=11, fontweight="bold")
        axes[1].set_title("Attribution Shift for Modified Features (Positive Class)",
                          fontsize=12, fontweight="bold", pad=12)

        for idx, val in enumerate(shift_vals):
            offset = 0.5 if val >= 0 else -0.5
            ha = "left" if val >= 0 else "right"
            axes[1].text(val + offset, idx, f"{val:+.1f} pp", va="center", ha=ha, fontsize=9, fontweight="bold")

        plt.suptitle("DiaPredict-X: What-If Assessment Sensitivity & Attribution Decomposition",
                     fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close()
