"""
DiaPredict-X: CDC What-If Simulation Engine & Assessment History
Module: src/cdc/simulation_engine.py

Provides:
- Rigorous validation for all 21 CDC BRFSS health indicators.
- Baseline risk assessment and What-If counterfactual scenario generation.
- Absolute probability-point difference (Delta P in percentage points) and safe relative change.
- SHAP attribution shift decomposition (Delta phi_j for all 21 features).
- SQLite assessment history storage under `cdc_assessment_history` table without modifying existing symptom records.
- Publication-quality comparative visualizations.

Strict Non-Causal Guardrail:
What-If simulation is an algorithmic sensitivity evaluation of the trained model.
It illustrates model response to hypothetical feature modifications and DOES NOT represent
guaranteed prospective biological disease reduction or longitudinal clinical trial interventions.
"""

import os
import json
import sqlite3
import uuid
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.cdc.preprocessing import (
    CDC_INPUT_FEATURES,
    BINARY_FEATURES,
    ORDINAL_FEATURES,
    CONTINUOUS_FEATURES,
    TARGET_COLUMN
)
from src.cdc.explainability import CDC_SHAPExplainer
from src.cdc.recommendation_engine import generate_cdc_recommendations, CDC_RECOMMENDATION_DISCLAIMER

DEFAULT_CDC_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "cdc", "champion_cdc_model.pkl"))
DEFAULT_DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "assessment_history.db"))

SIMULATION_DISCLAIMER = (
    "WHAT-IF SIMULATION SENSITIVITY NOTICE: The What-If simulator modifies selected input features "
    "and calculates how the model's predicted probability changes. These results describe model sensitivity "
    "to hypothetical input changes. They do not establish that making the corresponding real-world changes "
    "will produce the displayed reduction in diabetes risk. It does not represent a clinical trial, "
    "longitudinal intervention, or guaranteed biological risk reduction. A lower model score under hypothetical "
    "inputs does not guarantee disease prevention in real life. Never hide, suppress, or ignore medical symptoms."
)

OPTIMAL_SCREENING_THRESHOLD = 0.1450


class CDC_SimulationEngine:
    """
    Unified What-If Simulation Engine for CDC Lifestyle-Based Risk Assessments.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_CDC_MODEL_PATH,
        db_path: str = DEFAULT_DB_PATH
    ):
        """Loads champion pipeline and initializes SHAP explainability engine."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"CDC champion model not found at: {model_path}")

        self.model_path = model_path
        self.db_path = db_path
        self.pipeline = joblib.load(model_path)
        self.shap_explainer = CDC_SHAPExplainer(self.pipeline)
        self.feature_names = CDC_INPUT_FEATURES

        # Initialize SQLite table for CDC assessments
        self._init_database()

    def _init_database(self) -> None:
        """Ensures cdc_assessment_history table exists without disturbing existing tables."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS cdc_assessment_history (
                assessment_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                cdc_inputs TEXT NOT NULL,
                model_probability REAL NOT NULL,
                predicted_class TEXT NOT NULL,
                is_simulation INTEGER NOT NULL DEFAULT 0,
                baseline_inputs TEXT,
                modified_inputs TEXT,
                probability_delta REAL,
                changed_features TEXT,
                notes TEXT
            );
        """)
        conn.commit()
        conn.close()

    def validate_input(self, inputs: Dict[str, Any]) -> pd.DataFrame:
        """
        Validates all 21 CDC input features against official BRFSS codebook specifications:
        - Rejects missing features.
        - Rejects invalid values or out-of-range boundaries.
        Returns a single-row DataFrame with canonical column layout.
        """
        if not isinstance(inputs, dict):
            raise TypeError(f"Expected dictionary of inputs, got {type(inputs)}")

        # 1. Check for missing features
        missing_feats = [f for f in self.feature_names if f not in inputs]
        if missing_feats:
            raise KeyError(f"Missing required CDC feature(s): {missing_feats}")

        cleaned_dict = {}

        # 2. Validate Binary Features {0, 1}
        for bf in BINARY_FEATURES:
            raw_v = inputs[bf]
            try:
                v = int(raw_v)
            except (ValueError, TypeError):
                raise ValueError(f"Feature '{bf}' must be integer 0 or 1, got {raw_v}")
            if v not in (0, 1):
                raise ValueError(f"Feature '{bf}' must be strictly 0 or 1, got {v}")
            cleaned_dict[bf] = v

        # 3. Validate BMI (Continuous: 12.0 - 98.0)
        raw_bmi = inputs["BMI"]
        try:
            bmi_v = float(raw_bmi)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'BMI' must be a numeric value, got {raw_bmi}")
        if not (12.0 <= bmi_v <= 98.0):
            raise ValueError(f"Feature 'BMI' must be between 12.0 and 98.0 (official BRFSS range), got {bmi_v}")
        cleaned_dict["BMI"] = float(round(bmi_v, 1))

        # 4. Validate General Health (GenHlth: 1 - 5)
        raw_gh = inputs["GenHlth"]
        try:
            gh_v = int(raw_gh)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'GenHlth' must be an integer, got {raw_gh}")
        if gh_v not in (1, 2, 3, 4, 5):
            raise ValueError(f"Feature 'GenHlth' must be an integer between 1 and 5 (1=Excellent to 5=Poor), got {gh_v}")
        cleaned_dict["GenHlth"] = gh_v

        # 5. Validate Mental Health Days (MentHlth: 0 - 30)
        raw_mh = inputs["MentHlth"]
        try:
            mh_v = int(raw_mh)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'MentHlth' must be an integer, got {raw_mh}")
        if not (0 <= mh_v <= 30):
            raise ValueError(f"Feature 'MentHlth' must be between 0 and 30 days, got {mh_v}")
        cleaned_dict["MentHlth"] = mh_v

        # 6. Validate Physical Health Days (PhysHlth: 0 - 30)
        raw_ph = inputs["PhysHlth"]
        try:
            ph_v = int(raw_ph)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'PhysHlth' must be an integer, got {raw_ph}")
        if not (0 <= ph_v <= 30):
            raise ValueError(f"Feature 'PhysHlth' must be between 0 and 30 days, got {ph_v}")
        cleaned_dict["PhysHlth"] = ph_v

        # 7. Validate Age Bracket (Age: 1 - 13)
        raw_age = inputs["Age"]
        try:
            age_v = int(raw_age)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'Age' must be an integer, got {raw_age}")
        if not (1 <= age_v <= 13):
            raise ValueError(f"Feature 'Age' must be an integer category between 1 and 13 (1=18-24 to 13=80+), got {age_v}")
        cleaned_dict["Age"] = age_v

        # 8. Validate Education Bracket (Education: 1 - 6)
        raw_edu = inputs["Education"]
        try:
            edu_v = int(raw_edu)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'Education' must be an integer, got {raw_edu}")
        if not (1 <= edu_v <= 6):
            raise ValueError(f"Feature 'Education' must be an integer between 1 and 6, got {edu_v}")
        cleaned_dict["Education"] = edu_v

        # 9. Validate Income Bracket (Income: 1 - 8)
        raw_inc = inputs["Income"]
        try:
            inc_v = int(raw_inc)
        except (ValueError, TypeError):
            raise ValueError(f"Feature 'Income' must be an integer, got {raw_inc}")
        if not (1 <= inc_v <= 8):
            raise ValueError(f"Feature 'Income' must be an integer between 1 and 8, got {inc_v}")
        cleaned_dict["Income"] = inc_v

        # Return standardized DataFrame
        return pd.DataFrame([cleaned_dict])[self.feature_names]

    def assess_profile(self, inputs: Dict[str, Any], notes: Optional[str] = None) -> Dict[str, Any]:
        """
        Evaluates a baseline CDC profile:
        - Computes probability and binary classifications.
        - Generates local SHAP explanation.
        - Generates personalized educational guidance.
        - Stores record in assessment history database.
        """
        df = self.validate_input(inputs)
        prob = float(self.pipeline.predict_proba(df)[0, 1])

        # Classification thresholds
        pred_screen = "Prediabetes or Diabetes" if prob >= OPTIMAL_SCREENING_THRESHOLD else "No Diabetes"
        pred_diag = "Prediabetes or Diabetes" if prob >= 0.50 else "No Diabetes"

        # Local SHAP
        shap_res = self.shap_explainer.explain_local(df)

        # Educational recommendations
        recs = generate_cdc_recommendations(df.iloc[0].to_dict(), prob, threshold=OPTIMAL_SCREENING_THRESHOLD)

        # Save to database
        assessment_id = self._save_record({
            "is_simulation": 0,
            "cdc_inputs": df.iloc[0].to_dict(),
            "model_probability": prob,
            "predicted_class": pred_screen,
            "notes": notes or "Baseline CDC Assessment"
        })

        return {
            "assessment_id": assessment_id,
            "inputs": df.iloc[0].to_dict(),
            "probability": prob,
            "probability_pct": round(prob * 100, 2),
            "screening_prediction": pred_screen,
            "diagnostic_prediction": pred_diag,
            "screening_threshold": OPTIMAL_SCREENING_THRESHOLD,
            "shap_explanation": shap_res,
            "recommendations": recs,
            "disclaimer": SIMULATION_DISCLAIMER
        }

    def simulate_what_if(
        self,
        baseline_inputs: Dict[str, Any],
        modified_inputs: Dict[str, Any],
        notes: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Conducts a What-If sensitivity simulation:
        1. Validates both baseline and modified inputs.
        2. Computes baseline probability P_base and modified probability P_mod.
        3. Identifies changed features.
        4. Calculates Delta P in percentage points.
        5. Calculates SHAP attribution shifts (Delta phi_j).
        6. Generates recommendations and persists simulation history.
        """
        df_base = self.validate_input(baseline_inputs)
        df_mod = self.validate_input(modified_inputs)

        # Probabilities
        p_base = float(self.pipeline.predict_proba(df_base)[0, 1])
        p_mod = float(self.pipeline.predict_proba(df_mod)[0, 1])

        # Delta calculations
        delta_p = p_mod - p_base
        delta_p_pp = delta_p * 100.0 # percentage points
        rel_change_pct = (delta_p / p_base * 100.0) if p_base > 1e-6 else 0.0

        # Class predictions at optimal screening threshold
        pred_base = "Prediabetes or Diabetes" if p_base >= OPTIMAL_SCREENING_THRESHOLD else "No Diabetes"
        pred_mod = "Prediabetes or Diabetes" if p_mod >= OPTIMAL_SCREENING_THRESHOLD else "No Diabetes"

        # Identify changed features
        changed_features = {}
        base_dict = df_base.iloc[0].to_dict()
        mod_dict = df_mod.iloc[0].to_dict()

        for f in self.feature_names:
            vb = base_dict[f]
            vm = mod_dict[f]
            if vb != vm:
                changed_features[f] = {
                    "baseline": vb,
                    "modified": vm,
                    "diff": vm - vb
                }

        # SHAP attribution shifts
        shap_base = self.shap_explainer.explain_local(df_base)
        shap_mod = self.shap_explainer.explain_local(df_mod)

        shap_base_map = {item["feature"]: item["shap_value"] for item in shap_base["ranked_attributions"]}
        shap_mod_map = {item["feature"]: item["shap_value"] for item in shap_mod["ranked_attributions"]}

        attribution_shifts = []
        for f in self.feature_names:
            phi_b = shap_base_map.get(f, 0.0)
            phi_m = shap_mod_map.get(f, 0.0)
            shift = phi_m - phi_b
            attribution_shifts.append({
                "feature": f,
                "is_changed": (f in changed_features),
                "shap_baseline": phi_b,
                "shap_modified": phi_m,
                "shap_delta": shift,
                "abs_shift": abs(shift)
            })

        attribution_shifts = sorted(attribution_shifts, key=lambda x: x["abs_shift"], reverse=True)

        # Recommendations for modified scenario
        recs = generate_cdc_recommendations(mod_dict, p_mod, threshold=OPTIMAL_SCREENING_THRESHOLD)

        # Store simulation in database
        sim_id = self._save_record({
            "is_simulation": 1,
            "cdc_inputs": mod_dict,
            "model_probability": p_mod,
            "predicted_class": pred_mod,
            "baseline_inputs": base_dict,
            "modified_inputs": mod_dict,
            "probability_delta": round(delta_p_pp, 4),
            "changed_features": changed_features,
            "notes": notes or f"What-If Simulation ({len(changed_features)} features modified)"
        })

        return {
            "simulation_id": sim_id,
            "baseline_probability": p_base,
            "baseline_probability_pct": round(p_base * 100, 2),
            "baseline_prediction": pred_base,
            "modified_probability": p_mod,
            "modified_probability_pct": round(p_mod * 100, 2),
            "modified_prediction": pred_mod,
            "delta_probability_pp": round(delta_p_pp, 2),
            "relative_change_pct": round(rel_change_pct, 2),
            "changed_features": changed_features,
            "num_changed_features": len(changed_features),
            "shap_attribution_shifts": attribution_shifts,
            "shap_baseline": shap_base,
            "shap_modified": shap_mod,
            "recommendations": recs,
            "disclaimer": SIMULATION_DISCLAIMER
        }

    def _save_record(self, data: Dict[str, Any]) -> str:
        """Persists assessment/simulation record into SQLite cdc_assessment_history."""
        record_id = f"CDC-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
        created_at = datetime.now().isoformat()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO cdc_assessment_history (
                assessment_id, created_at, cdc_inputs, model_probability,
                predicted_class, is_simulation, baseline_inputs,
                modified_inputs, probability_delta, changed_features, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record_id,
            created_at,
            json.dumps(data.get("cdc_inputs", {})),
            float(data.get("model_probability", 0.0)),
            str(data.get("predicted_class", "Unknown")),
            int(data.get("is_simulation", 0)),
            json.dumps(data.get("baseline_inputs")) if data.get("baseline_inputs") else None,
            json.dumps(data.get("modified_inputs")) if data.get("modified_inputs") else None,
            float(data.get("probability_delta")) if data.get("probability_delta") is not None else None,
            json.dumps(data.get("changed_features")) if data.get("changed_features") else None,
            str(data.get("notes", ""))
        ))
        conn.commit()
        conn.close()
        return record_id

    def get_assessment_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves recent CDC assessment and simulation records."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM cdc_assessment_history
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        conn.close()

        records = []
        for r in rows:
            prob = float(r["model_probability"]) if r["model_probability"] is not None else 0.0
            records.append({
                "assessment_id": r["assessment_id"],
                "created_at": r["created_at"],
                "is_simulation": int(r["is_simulation"]),
                "model_probability": prob,
                "probability": prob,
                "probability_pct": round(prob * 100.0, 2),
                "predicted_class": r["predicted_class"],
                "probability_delta": r["probability_delta"],
                "notes": r["notes"]
            })
        return records

    def plot_scenario_comparison(self, sim_result: Dict[str, Any], save_path: str) -> None:
        """Visualizes baseline vs modified probability comparison."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(8, 6), dpi=300)
        sns.set_theme(style="whitegrid")

        scenarios = ["Baseline Scenario", "Modified Scenario"]
        probs = [sim_result["baseline_probability_pct"], sim_result["modified_probability_pct"]]
        colors = ["#0284c7", "#10b981" if sim_result["delta_probability_pp"] <= 0 else "#ef4444"]

        bars = plt.bar(scenarios, probs, color=colors, width=0.45, edgecolor="#cbd5e1")
        plt.axhline(y=OPTIMAL_SCREENING_THRESHOLD * 100, color="#dc2626", linestyle="--", lw=1.5,
                    label=f"Screening Threshold ({OPTIMAL_SCREENING_THRESHOLD*100:.1f}%)")

        # Annotate bars
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=12, fontweight="bold")

        delta_sign = "+" if sim_result["delta_probability_pp"] > 0 else ""
        delta_text = f"ΔP = {delta_sign}{sim_result['delta_probability_pp']:.1f} percentage points"
        plt.title(f"DiaPredict-X (CDC): What-If Simulation Comparison\n{delta_text}", fontsize=13, fontweight="bold", pad=12)
        plt.ylabel("Estimated Risk Probability (%)", fontsize=11, fontweight="semibold")
        plt.ylim(0, max(probs) + 15)
        plt.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    def plot_shap_shift(self, sim_result: Dict[str, Any], save_path: str, top_n: int = 8) -> None:
        """Visualizes SHAP attribution shifts (Delta phi) for modified and top influenced features."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        shifts = sim_result["shap_attribution_shifts"][:top_n]
        feats = [s["feature"] for s in shifts][::-1]
        delta_vals = [s["shap_delta"] for s in shifts][::-1]

        colors = ["#ef4444" if d > 0 else "#10b981" for d in delta_vals]

        plt.figure(figsize=(10, 6), dpi=300)
        sns.set_theme(style="whitegrid")

        y_pos = np.arange(len(feats))
        plt.barh(y_pos, delta_vals, color=colors, edgecolor="#cbd5e1")
        plt.yticks(y_pos, feats, fontsize=10, fontweight="semibold")
        plt.axvline(x=0, color="#64748b", lw=1.2)

        plt.xlabel("SHAP Attribution Shift Δφ (Log-Odds Impact)", fontsize=11, fontweight="semibold")
        plt.title("DiaPredict-X (CDC): What-If SHAP Attribution Shifts\n(Negative Δφ reduces model risk score)", fontsize=13, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

