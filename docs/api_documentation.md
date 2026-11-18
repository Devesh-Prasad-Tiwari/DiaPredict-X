# DiaPredict-X: REST API Reference Documentation

> [!IMPORTANT]
> **Academic Prototype & Research Scope:**
> *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
>
> *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*

## 1. Overview & Service Architecture

DiaPredict-X exposes a comprehensive, RESTful API built on **FastAPI**. All endpoints accept and return `application/json` payloads, with automated validation enforced via Pydantic schemas.

- **Base URL:** `http://127.0.0.1:8000`
- **Interactive Documentation:** Available at `http://127.0.0.1:8000/docs` (Swagger UI) and `http://127.0.0.1:8000/redoc`.
- **CORS Support:** Permissive CORS enabled for cross-origin integration.

---

## 2. Common System Endpoints

### 2.1. Server & Model Health Check
`GET /api/health`

Returns operational status of the server and verifies that both machine learning pipelines and XAI engines are pre-cached and ready for inference.

**Response (200 OK):**
```json
{
  "status": "healthy",
  "models": {
    "system_a_symptoms": {
      "status": "loaded",
      "model_type": "RandomForestClassifier",
      "features_count": 16
    },
    "system_b_cdc": {
      "status": "loaded",
      "model_type": "XGBClassifier",
      "features_count": 21
    }
  },
  "symptom_model_loaded": true,
  "symptom_shap_ready": true,
  "symptom_lime_ready": true,
  "cdc_model_loaded": true,
  "cdc_shap_ready": true,
  "cdc_lime_ready": true,
  "cohort_patients": 520
}
```

---

## 3. System A: Symptom-Based Screening Endpoints

### 3.1. Model Metadata
`GET /api/metadata`

Returns metadata describing System A's Random Forest classifier, feature list, and evaluation metrics.

### 3.2. Symptom Risk Inference
`POST /api/assessment/predict`

Evaluates 16 clinical symptoms and demographics, assigns risk tier, and persists the record into SQLite `assessment_history`.

**Request Body:**
```json
{
  "patient_inputs": {
    "Age": 55,
    "Gender": "Male",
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
  },
  "notes": "Clinical Intake Assessment"
}
```

**Response (200 OK):**
```json
{
  "status": "success",
  "data": {
    "assessment_id": "c1f7a8b2-3e4d-4a1b-9c8f-2d3e4f5a6b7c",
    "prediction_binary": 1,
    "prediction_label": "Positive",
    "probability": 0.94,
    "probability_pct": 94.0,
    "tier_title": "High Risk Tier",
    "tier_color": "#dc2626",
    "badge_cls": "badge-high",
    "tier_desc": "Substantial clinical risk factors present. Immediate laboratory screening advised.",
    "shap_explanation": { ... },
    "inputs": { ... }
  }
}
```

### 3.3. Symptom SHAP Local Attribution
`POST /api/explainability/shap`

Computes exact TreeSHAP attributions for the 16 symptom inputs.

### 3.4. Symptom LIME Local Surrogate
`POST /api/explainability/lime`

Generates sparse linear surrogate explanation rules (`inputs`, `num_features`).

### 3.5. Symptom What-If Scenario Simulation
`POST /api/simulation/run`

Compares baseline vs modified symptom profiles and returns percentage-point shift.

### 3.6. Symptom Clinical Recommendations
`POST /api/recommendations/generate`

Generates 5-domain clinical guidance and physician consultation recommendations.

### 3.7. Symptom Assessment History
`GET /api/history?limit=50&offset=0`

Retrieves audit history of System A assessments from `assessment_history`.

---

## 4. System B: CDC Population Assessment Endpoints

### 4.1. CDC Pre-configured Evaluation Presets
`GET /api/cdc/presets`

Returns 5 curated benchmark diverse patient profiles (e.g., High-Risk Multimorbid, Healthy Low-Risk, Intermediate Borderline).

### 4.2. CDC Model Metadata
`GET /api/cdc/metadata`

Returns champion XGBoost model performance metrics, cross-validation parameters, and held-out test set benchmarks.

### 4.3. CDC Global Feature Importance
`GET /api/cdc/global-shap`

Returns precomputed global mean absolute SHAP values and relative importance rankings for all 21 BRFSS health indicators.

### 4.4. CDC Risk Inference
`POST /api/cdc/assessment/predict`

Evaluates 21 CDC health indicators, evaluates dual thresholds (Screening-Oriented Model Threshold $T^*=0.1450$ and Default Model Classification Threshold $T=0.5000$), logs record into `cdc_assessment_history`, and returns full risk breakdown.

*Note on Response Fields:*
- `screening_prediction`: Classification evaluated against the Screening-Oriented Model Threshold ($T^* = 0.1450$).
- `diagnostic_prediction`: Classification evaluated against the Default Model Classification Threshold ($T = 0.5000$). Note: retained with this key name for backward API compatibility; this output represents standard machine-learning classification and does not confirm a medical diagnosis.

**Request Body:**
```json
{
  "patient_inputs": {
    "HighBP": 1.0,
    "HighChol": 1.0,
    "CholCheck": 1.0,
    "BMI": 34.0,
    "Smoker": 0.0,
    "Stroke": 0.0,
    "HeartDiseaseorAttack": 0.0,
    "PhysActivity": 0.0,
    "Fruits": 0.0,
    "Veggies": 1.0,
    "HvyAlcoholConsump": 0.0,
    "AnyHealthcare": 1.0,
    "NoDocbcCost": 0.0,
    "GenHlth": 4.0,
    "MentHlth": 2.0,
    "PhysHlth": 5.0,
    "DiffWalk": 1.0,
    "Sex": 1.0,
    "Age": 9.0,
    "Education": 4.0,
    "Income": 5.0
  },
  "notes": "CDC Population Screening Run"
}
```

**Response (200 OK):**
```json
{
  "status": "success",
  "data": {
    "assessment_id": "CDC-20261116-A1B2C3D4",
    "prediction_binary": 1,
    "prediction_label": "Prediabetes or Diabetes",
    "screening_prediction": "Prediabetes or Diabetes",
    "diagnostic_prediction": "No Diabetes",
    "probability": 0.3842,
    "probability_pct": 38.42,
    "screening_threshold": 0.145,
    "screening_threshold_pct": 14.5,
    "risk_tier": "Moderate Screening Awareness Tier",
    "shap_explanation": { ... },
    "recommendations": { ... },
    "disclaimer": "EDUCATIONAL DISCLAIMER: ..."
  }
}
```

### 4.5. CDC SHAP Local Attribution
`POST /api/cdc/explainability/shap`

Computes margin-space and probability-space TreeSHAP attributions across all 21 BRFSS features.

### 4.6. CDC LIME Local Surrogate
`POST /api/cdc/explainability/lime`

Computes local linear surrogate rules from 2,500 perturbed survey profiles.

### 4.7. CDC What-If Sensitivity Simulation
`POST /api/cdc/simulation/run`

Compares baseline vs counterfactual CDC scenarios, computing $\Delta P_{\text{pp}}$, relative change, changed features count, and individual SHAP attribution shifts.

### 4.8. CDC 6-Domain Educational Recommendations
`POST /api/cdc/recommendations/generate`

Generates personalized lifestyle and metabolic guidance across 6 domains (Physical Activity, Nutrition, Weight Management, Cardiovascular Care, Preventive Screening, Substance Moderation).

### 4.9. CDC Assessment History
`GET /api/cdc/history?limit=50&offset=0`

Retrieves audit history of System B assessments from `cdc_assessment_history`.

---

## 5. HTTP Status Codes & Error Handling

| Code | Status | Description |
| :---: | :--- | :--- |
| **200** | OK | Request executed successfully. |
| **400** | Bad Request | Logical or validation failure (e.g., missing parameter). |
| **422** | Unprocessable Entity | Pydantic schema validation error (malformed JSON or invalid data types). |
| **404** | Not Found | Requested endpoint or resource does not exist. |
| **500** | Internal Server Error | Unhandled server exception (logged with stack trace in backend log). |

