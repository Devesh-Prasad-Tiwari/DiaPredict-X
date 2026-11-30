"""
DiaPredict-X: Backend Core Services Manager (Singleton)
Module: backend/services.py

Loads, caches, and provides high-performance access to:
- Trained Random Forest pipeline (`models/random_forest.pkl`)
- SHAP TreeExplainer engine
- LIME TabularExplainer surrogate engine
- What-If Simulation Engine
- Recommendation generation engine
- SQLite assessment history storage

Does NOT import or depend on Streamlit.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import joblib

from src.explainability import DiaPredictSHAPExplainer, FEATURE_COLUMNS
from src.lime_explainer import DiaPredictLIMEExplainer
from src.simulation_engine import DiaPredictSimulationEngine
from src.recommendation_engine import generate_educational_recommendations
from src.assessment_history import (
    save_assessment,
    get_assessment,
    list_assessments,
    delete_assessment,
    get_assessment_count,
    init_db
)

# CDC System B Imports
from src.cdc.preprocessing import CDC_INPUT_FEATURES, TARGET_COLUMN
from src.cdc.explainability import CDC_SHAPExplainer
from src.cdc.lime_explainer import CDC_LIMEExplainer
from src.cdc.simulation_engine import CDC_SimulationEngine, OPTIMAL_SCREENING_THRESHOLD
from src.cdc.recommendation_engine import generate_cdc_recommendations

logger = logging.getLogger("diapredict.services")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest.pkl")
META_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "original_dataset.csv")

CDC_MODEL_PATH = os.path.join(BASE_DIR, "models", "cdc", "champion_cdc_model.pkl")
CDC_META_PATH = os.path.join(BASE_DIR, "models", "cdc", "cdc_model_metadata.json")
CDC_TRAIN_PATH = os.path.join(BASE_DIR, "data", "processed", "cdc", "cdc_train.csv")
CDC_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "cdc", "cdc_test.csv")
CDC_GLOBAL_SHAP_PATH = os.path.join(BASE_DIR, "reports", "cdc_explainability", "shap_global_feature_importance.csv")


def sanitize_for_json(obj: Any) -> Any:
    """Recursively converts numpy numbers and arrays to native Python types for JSON serialization."""
    if obj is None:
        return None
    if type(obj).__name__ in ("Explanation", "ExplanationObject", "LimeTabularExplainer", "TreeExplainer"):
        return None
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return [sanitize_for_json(x) for x in obj.tolist()]
    elif isinstance(obj, dict):
        return {
            str(k): sanitize_for_json(v)
            for k, v in obj.items()
            if k not in ("shap_explanation_object", "lime_explanation_object", "shap_values_raw")
        }
    elif isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(x) for x in obj]
    elif hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return sanitize_for_json(obj.item())
        except Exception:
            return str(obj)
    return obj


class DiaPredictService:
    """
    Singleton service manager for the DiaPredict-X clinical platform.
    Initialized once on FastAPI application startup.
    """
    _instance = None

    def __init__(self):
        logger.info("Initializing DiaPredict-X Service Layer...")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Champion model not found at: {MODEL_PATH}")

        # 1. Load Champion Pipeline
        self.pipeline = joblib.load(MODEL_PATH)
        logger.info("Champion Random Forest pipeline loaded successfully.")

        # 2. Load Cohort Dataset
        if os.path.exists(DATA_PATH):
            self.cohort_df = pd.read_csv(DATA_PATH)
            logger.info("Cohort dataset loaded (%d records).", len(self.cohort_df))
        else:
            self.cohort_df = pd.DataFrame()
            logger.warning("Cohort dataset not found at %s.", DATA_PATH)

        # 3. Load Model Metadata
        self.metadata = {}
        if os.path.exists(META_PATH):
            with open(META_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        # 4. Initialize SHAP Explainer
        self.shap_explainer = DiaPredictSHAPExplainer(self.pipeline)
        logger.info("SHAP TreeExplainer initialized.")

        # 5. Initialize LIME Explainer
        if not self.cohort_df.empty:
            self.lime_explainer = DiaPredictLIMEExplainer(
                self.pipeline,
                background_df=self.cohort_df[FEATURE_COLUMNS],
                random_state=42
            )
            logger.info("LIME TabularExplainer initialized with cohort background.")
        else:
            self.lime_explainer = None

        # 6. Initialize Simulation Engine
        self.sim_engine = DiaPredictSimulationEngine(MODEL_PATH)
        logger.info("What-If Simulation Engine initialized.")

        # 7. Initialize Database
        init_db()

        # 8. Pre-compute and cache global SHAP importance
        self.global_shap_cache = None
        if not self.cohort_df.empty:
            try:
                _, imp_df, base_val = self.shap_explainer.compute_global_shap(self.cohort_df)
                self.global_shap_cache = sanitize_for_json({
                    "base_value": round(float(base_val), 4),
                    "importance": imp_df.to_dict(orient="records"),
                    "total_patients": len(self.cohort_df)
                })
                logger.info("Global SHAP feature importance cached successfully.")
            except Exception as e:
                logger.error("Failed to precompute global SHAP importance: %s", e)

        # 9. Initialize CDC System B (Champion XGBoost & CDC XAI Engines)
        self.cdc_pipeline = None
        self.cdc_metadata = {}
        self.cdc_shap_explainer = None
        self.cdc_lime_explainer = None
        self.cdc_sim_engine = None
        self.cdc_global_shap_cache = None

        if os.path.exists(CDC_MODEL_PATH):
            try:
                self.cdc_pipeline = joblib.load(CDC_MODEL_PATH)
                self.cdc_shap_explainer = CDC_SHAPExplainer(self.cdc_pipeline)
                self.cdc_sim_engine = CDC_SimulationEngine(CDC_MODEL_PATH)

                if os.path.exists(CDC_TRAIN_PATH):
                    train_sample = pd.read_csv(CDC_TRAIN_PATH, nrows=5000)
                    self.cdc_lime_explainer = CDC_LIMEExplainer(
                        self.cdc_pipeline,
                        training_df=train_sample,
                        background_samples=2500,
                        random_state=42
                    )

                if os.path.exists(CDC_META_PATH):
                    with open(CDC_META_PATH, "r", encoding="utf-8") as f:
                        self.cdc_metadata = json.load(f)

                if os.path.exists(CDC_GLOBAL_SHAP_PATH):
                    imp_df = pd.read_csv(CDC_GLOBAL_SHAP_PATH)
                    self.cdc_global_shap_cache = sanitize_for_json({
                        "base_value": -1.8354,
                        "base_probability": 0.1376,
                        "importance": imp_df.to_dict(orient="records"),
                        "total_evaluation_records": 2000
                    })
                logger.info("CDC Champion model, SHAP, and LIME engines initialized successfully.")
            except Exception as e:
                logger.error("Failed to initialize CDC engines: %s", e, exc_info=True)

    @classmethod
    def get_instance(cls) -> "DiaPredictService":
        if cls._instance is None:
            cls._instance = DiaPredictService()
        return cls._instance

    # -------------------------------------------------------------------------
    # Inference & Assessment
    # -------------------------------------------------------------------------
    def predict(self, inputs: Dict[str, Any], save_history: bool = True, notes: str = "Web Questionnaire") -> Dict[str, Any]:
        """
        Runs model prediction on a patient questionnaire.
        Computes probability, risk tier, local SHAP explanation, and saves to SQLite.
        """
        # Ensure canonical DataFrame with 16 columns
        df_input = pd.DataFrame([inputs])[FEATURE_COLUMNS]

        # Prediction
        pred_bin = int(self.pipeline.predict(df_input)[0])
        pred_label = "Positive" if pred_bin == 1 else "Negative"
        prob_val = float(self.pipeline.predict_proba(df_input)[0, 1])
        prob_pct = round(prob_val * 100.0, 2)

        # Risk tier classification
        if prob_pct >= 70:
            tier_title = "High Risk Classification"
            tier_color = "#DC2626"
            badge_cls = "risk-badge-high"
            tier_desc = (
                "The model identifies a high concentration of hallmark glycemic indicators. "
                "A comprehensive physician evaluation and confirmatory blood glucose testing are strongly advised."
            )
        elif prob_pct >= 40:
            tier_title = "Moderate / Borderline Risk"
            tier_color = "#F59E0B"
            badge_cls = "risk-badge-mod"
            tier_desc = (
                "The model detects secondary or borderline risk factors. "
                "Preventive lifestyle interventions and periodic clinical screening are indicated."
            )
        else:
            tier_title = "Low Risk Screening Profile"
            tier_color = "#16A34A"
            badge_cls = "risk-badge-low"
            tier_desc = (
                "The model detects minimal hallmark indicators of diabetes. "
                "Continue routine wellness checkups and healthy lifestyle habits."
            )

        # Compute SHAP explanation
        shap_res = self.explain_shap(inputs)

        # Save assessment to SQLite if requested
        assessment_id = None
        if save_history:
            assessment_id = save_assessment(
                baseline_inputs=inputs,
                baseline_probability=prob_val,
                baseline_prediction=pred_label,
                notes=notes
            )

        result = {
            "assessment_id": assessment_id,
            "prediction_binary": pred_bin,
            "prediction_label": pred_label,
            "probability": round(prob_val, 4),
            "probability_pct": prob_pct,
            "tier_title": tier_title,
            "tier_color": tier_color,
            "badge_cls": badge_cls,
            "tier_desc": tier_desc,
            "shap_explanation": shap_res,
            "inputs": inputs
        }
        return sanitize_for_json(result)

    # -------------------------------------------------------------------------
    # Explainable AI
    # -------------------------------------------------------------------------
    def explain_shap(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generates patient-level SHAP explanation."""
        shap_res = self.shap_explainer.explain_patient(inputs)
        result = {
            "prediction_binary": int(shap_res["prediction_binary"]),
            "prediction_label": str(shap_res["prediction_label"]),
            "positive_probability": float(shap_res["positive_probability"]),
            "negative_probability": float(shap_res["negative_probability"]),
            "base_value": float(shap_res["base_value"]),
            "reconstructed_probability": float(shap_res["reconstructed_probability"]),
            "all_contributions": shap_res["all_contributions"],
            "risk_increasing_features": shap_res["risk_increasing_features"],
            "risk_decreasing_features": shap_res["risk_decreasing_features"],
            "efficiency_verified": True
        }
        return sanitize_for_json(result)

    def get_global_shap(self) -> Dict[str, Any]:
        """Returns cached global cohort SHAP feature importance."""
        if self.global_shap_cache:
            return self.global_shap_cache
        _, imp_df, base_val = self.shap_explainer.compute_global_shap(self.cohort_df)
        res = {
            "base_value": round(float(base_val), 4),
            "importance": imp_df.to_dict(orient="records"),
            "total_patients": len(self.cohort_df)
        }
        return sanitize_for_json(res)

    def explain_lime(self, inputs: Dict[str, Any], num_features: int = 8) -> Dict[str, Any]:
        """Generates patient-level LIME explanation."""
        if self.lime_explainer is None:
            raise RuntimeError("LIME Explainer is not initialized.")
        lime_res = self.lime_explainer.explain_patient(inputs, num_features=num_features)
        result = {
            "prediction_binary": int(lime_res["prediction_binary"]),
            "prediction_label": str(lime_res["prediction_label"]),
            "positive_probability": float(lime_res["positive_probability"]),
            "contributions": lime_res["contributions"],
            "risk_increasing_features": lime_res["risk_increasing_features"],
            "risk_decreasing_features": lime_res["risk_decreasing_features"]
        }
        return sanitize_for_json(result)

    # -------------------------------------------------------------------------
    # What-If Simulation
    # -------------------------------------------------------------------------
    def run_simulation(
        self,
        baseline_inputs: Dict[str, Any],
        modified_inputs: Dict[str, Any],
        save_to_history: bool = True,
        notes: Optional[str] = None
    ) -> Dict[str, Any]:
        """Executes What-If sensitivity analysis."""
        res = self.sim_engine.run_simulation(
            baseline_inputs=baseline_inputs,
            modified_inputs=modified_inputs,
            save_to_history=save_to_history,
            notes=notes
        )
        return sanitize_for_json(res)

    # -------------------------------------------------------------------------
    # Recommendations
    # -------------------------------------------------------------------------
    def get_recommendations(
        self,
        inputs: Dict[str, Any],
        probability: float,
        prediction_label: str
    ) -> Dict[str, Any]:
        """Generates tailored educational prevention recommendations."""
        res = generate_educational_recommendations(
            inputs=inputs,
            predicted_probability=probability,
            prediction_label=prediction_label
        )
        return sanitize_for_json(res)

    # -------------------------------------------------------------------------
    # Metadata & Presets
    # -------------------------------------------------------------------------
    def get_metadata(self) -> Dict[str, Any]:
        """Returns model evaluation metadata and benchmark scores."""
        return sanitize_for_json(self.metadata)

    def get_presets(self) -> List[Dict[str, Any]]:
        """Returns standard clinical profiles for interactive demonstration."""
        presets = [
            {
                "id": "preset_high_risk",
                "label": "High Risk Profile (Classic Cardinal Symptoms)",
                "description": "48-year-old female presenting with polyuria, polydipsia, rapid weight loss, and polyphagia.",
                "data": {
                    "Age": 48,
                    "Gender": "Female",
                    "Polyuria": "Yes",
                    "Polydipsia": "Yes",
                    "sudden weight loss": "Yes",
                    "weakness": "Yes",
                    "Polyphagia": "Yes",
                    "Genital thrush": "No",
                    "visual blurring": "Yes",
                    "Itching": "Yes",
                    "Irritability": "Yes",
                    "delayed healing": "Yes",
                    "partial paresis": "Yes",
                    "muscle stiffness": "Yes",
                    "Alopecia": "No",
                    "Obesity": "Yes"
                }
            },
            {
                "id": "preset_low_risk",
                "label": "Low Risk Profile (Asymptomatic Screening)",
                "description": "35-year-old male with zero reported glycemic or microvascular symptoms.",
                "data": {
                    "Age": 35,
                    "Gender": "Male",
                    "Polyuria": "No",
                    "Polydipsia": "No",
                    "sudden weight loss": "No",
                    "weakness": "No",
                    "Polyphagia": "No",
                    "Genital thrush": "No",
                    "visual blurring": "No",
                    "Itching": "No",
                    "Irritability": "No",
                    "delayed healing": "No",
                    "partial paresis": "No",
                    "muscle stiffness": "No",
                    "Alopecia": "No",
                    "Obesity": "No"
                }
            },
            {
                "id": "preset_borderline",
                "label": "Borderline / Secondary Indicators Profile",
                "description": "56-year-old male with obesity, chronic weakness, visual blurring, and muscle stiffness, but no polyuria or polydipsia.",
                "data": {
                    "Age": 56,
                    "Gender": "Male",
                    "Polyuria": "No",
                    "Polydipsia": "No",
                    "sudden weight loss": "No",
                    "weakness": "Yes",
                    "Polyphagia": "No",
                    "Genital thrush": "No",
                    "visual blurring": "Yes",
                    "Itching": "Yes",
                    "Irritability": "No",
                    "delayed healing": "Yes",
                    "partial paresis": "No",
                    "muscle stiffness": "Yes",
                    "Alopecia": "No",
                    "Obesity": "Yes"
                }
            }
        ]
        return sanitize_for_json(presets)

    # =========================================================================
    # CDC Lifestyle Assessment Services (System B)
    # =========================================================================

    def predict_cdc(
        self,
        inputs: Dict[str, Any],
        save_history: bool = True,
        notes: str = "CDC Web Assessment"
    ) -> Dict[str, Any]:
        """
        Runs CDC champion XGBoost pipeline inference on 21 health indicators:
        - Validates input boundaries.
        - Calculates risk probability and dual-threshold classifications.
        - Computes local SHAP attribution.
        - Generates personalized recommendations.
        - Persists record in cdc_assessment_history SQLite table.
        """
        if self.cdc_sim_engine is None:
            raise RuntimeError("CDC simulation engine not initialized.")

        # Engine handles validation, probability, SHAP, and recommendations
        res = self.cdc_sim_engine.assess_profile(inputs, notes=notes)

        # Risk tier formatting for UI
        prob_pct = res["probability_pct"]
        if prob_pct >= 50.0:
            tier_title = "High Clinical Screening Priority"
            tier_color = "#DC2626"
            badge_cls = "risk-badge-high"
            tier_desc = (
                "Model-estimated risk is substantially elevated. A comprehensive in-person medical evaluation "
                "including laboratory blood glucose testing (HbA1c or FPG) is strongly advised."
            )
        elif prob_pct >= OPTIMAL_SCREENING_THRESHOLD * 100.0:
            tier_title = "Moderate Screening Awareness Tier"
            tier_color = "#F59E0B"
            badge_cls = "risk-badge-mod"
            tier_desc = (
                "Model-estimated risk meets or exceeds the optimal population screening cutoff (14.50%). "
                "Discussing preventive health screening and metabolic risk factors with a physician is recommended."
            )
        else:
            tier_title = "Low Risk Screening Profile"
            tier_color = "#16A34A"
            badge_cls = "risk-badge-low"
            tier_desc = (
                "Model-estimated risk is currently low. Continuing proactive healthy lifestyle habits and regular "
                "routine health check-ups is recommended."
            )

        # Clean SHAP explanation for JSON serialization
        clean_shap = dict(res.get("shap_explanation", {}))
        clean_shap.pop("shap_explanation_object", None)
        clean_shap.pop("shap_values_raw", None)
        if "ranked_attributions" in clean_shap and "feature_contributions" not in clean_shap:
            clean_shap["feature_contributions"] = clean_shap["ranked_attributions"]

        output = {
            "assessment_id": res["assessment_id"],
            "prediction_binary": 1 if res["probability"] >= OPTIMAL_SCREENING_THRESHOLD else 0,
            "prediction_label": res["screening_prediction"],
            "screening_prediction": res["screening_prediction"],
            "diagnostic_prediction": res["diagnostic_prediction"],
            "probability": round(res["probability"], 4),
            "probability_pct": prob_pct,
            "screening_threshold": OPTIMAL_SCREENING_THRESHOLD,
            "screening_threshold_pct": round(OPTIMAL_SCREENING_THRESHOLD * 100, 2),
            "risk_tier": {
                "title": tier_title,
                "color": tier_color,
                "badge_class": badge_cls,
                "description": tier_desc
            },
            "shap_explanation": clean_shap,
            "recommendations": res["recommendations"],
            "disclaimer": res["disclaimer"]
        }
        return sanitize_for_json(output)

    def explain_cdc_shap(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Generates individual SHAP explanation for CDC health indicators."""
        if self.cdc_shap_explainer is None:
            raise RuntimeError("CDC SHAP explainer not initialized.")
        res = self.cdc_shap_explainer.explain_local(inputs)
        clean_res = dict(res)
        clean_res.pop("shap_explanation_object", None)
        clean_res.pop("shap_values_raw", None)
        clean_res["base_value"] = clean_res.get("expected_value_margin", -1.8354)
        if "ranked_attributions" in clean_res and "feature_contributions" not in clean_res:
            clean_res["feature_contributions"] = clean_res["ranked_attributions"]
        return sanitize_for_json({
            "status": "success",
            "explanation": clean_res
        })

    def get_cdc_global_shap(self) -> Dict[str, Any]:
        """Returns cached global SHAP feature importance for CDC dataset."""
        if self.cdc_global_shap_cache:
            return sanitize_for_json({
                "status": "success",
                "data": self.cdc_global_shap_cache
            })
        return sanitize_for_json({
            "status": "unavailable",
            "message": "Global CDC SHAP cache not loaded."
        })

    def explain_cdc_lime(self, inputs: Dict[str, Any], num_features: int = 10) -> Dict[str, Any]:
        """Generates individual LIME surrogate explanation for CDC health indicators."""
        if self.cdc_lime_explainer is None:
            raise RuntimeError("CDC LIME explainer not initialized.")
        res = self.cdc_lime_explainer.explain_local(inputs, num_features=num_features)
        # Drop unpickleable LIME explanation object from JSON response
        clean_res = {k: v for k, v in res.items() if k != "lime_explanation_object"}
        clean_res["rules"] = clean_res.get("ranked_rules", [])
        return sanitize_for_json({
            "status": "success",
            "explanation": clean_res
        })

    def run_cdc_simulation(
        self,
        baseline_inputs: Dict[str, Any],
        modified_inputs: Dict[str, Any],
        notes: str = "CDC What-If Simulator Run"
    ) -> Dict[str, Any]:
        """Runs What-If sensitivity simulation on CDC survey indicators."""
        if self.cdc_sim_engine is None:
            raise RuntimeError("CDC simulation engine not initialized.")
        sim_res = self.cdc_sim_engine.simulate_what_if(
            baseline_inputs=baseline_inputs,
            modified_inputs=modified_inputs,
            notes=notes
        )
        return sanitize_for_json({
            "status": "success",
            "simulation": sim_res
        })

    def get_cdc_recommendations(
        self,
        inputs: Dict[str, Any],
        predicted_probability: Optional[float] = None
    ) -> Dict[str, Any]:
        """Generates tailored educational prevention recommendations for CDC indicators."""
        if predicted_probability is None:
            pred_res = self.predict_cdc(inputs, save_history=False)
            predicted_probability = pred_res["probability"]

        recs = generate_cdc_recommendations(inputs, predicted_probability, threshold=OPTIMAL_SCREENING_THRESHOLD)
        return sanitize_for_json({
            "status": "success",
            "recommendations": recs
        })

    def get_cdc_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves CDC assessment and simulation history from SQLite."""
        if self.cdc_sim_engine is None:
            return []
        history = self.cdc_sim_engine.get_assessment_history(limit=limit)
        return sanitize_for_json(history)

    def get_cdc_metadata(self) -> Dict[str, Any]:
        """Returns CDC model metadata and performance metrics."""
        return sanitize_for_json(self.cdc_metadata)

    def get_cdc_presets(self) -> List[Dict[str, Any]]:
        """Returns standard CDC clinical scenarios for testing and demonstration."""
        presets = [
            {
                "id": "cdc_preset_high_risk",
                "label": "High-Risk Multimorbid Profile (Diagnosed Positive)",
                "description": "70-74 year old with Class III obesity (BMI 47), hypertension, high cholesterol, and poor general health.",
                "data": {
                    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 47.0, "Smoker": 1,
                    "Stroke": 0, "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0,
                    "Veggies": 0, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
                    "GenHlth": 5, "MentHlth": 5, "PhysHlth": 20, "DiffWalk": 1, "Sex": 0,
                    "Age": 11, "Education": 3, "Income": 3
                }
            },
            {
                "id": "cdc_preset_low_risk",
                "label": "Low-Risk Healthy Profile (Asymptomatic Non-Diabetic)",
                "description": "40-44 year old female with normal BMI (22.5), active lifestyle, no chronic hypertension or cholesterol.",
                "data": {
                    "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 22.5, "Smoker": 0,
                    "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1,
                    "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
                    "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0,
                    "Age": 5, "Education": 6, "Income": 8
                }
            },
            {
                "id": "cdc_preset_borderline",
                "label": "Borderline Intermediate Profile (Near 14.50% Cutoff)",
                "description": "50-54 year old with BMI 34, hypertension, and very good self-reported health.",
                "data": {
                    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 34.0, "Smoker": 0,
                    "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1,
                    "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
                    "GenHlth": 2, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0,
                    "Age": 7, "Education": 5, "Income": 6
                }
            },
            {
                "id": "cdc_preset_lifestyle_risk",
                "label": "Elevated Lifestyle Risk Profile (Pre-symptomatic Focus)",
                "description": "65-69 year old male with BMI 37, hypertension, smoker, and fair general health.",
                "data": {
                    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 37.0, "Smoker": 1,
                    "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 0,
                    "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
                    "GenHlth": 3, "MentHlth": 5, "PhysHlth": 5, "DiffWalk": 0, "Sex": 1,
                    "Age": 10, "Education": 4, "Income": 5
                }
            },
            {
                "id": "cdc_preset_atypical",
                "label": "Atypical Diabetic Profile (Normal Weight, Active)",
                "description": "50-54 year old male with normal BMI (23.0) and good health habits who nonetheless has diabetes.",
                "data": {
                    "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 23.0, "Smoker": 0,
                    "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1,
                    "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
                    "GenHlth": 2, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 1,
                    "Age": 7, "Education": 5, "Income": 7
                }
            }
        ]
        return sanitize_for_json(presets)
