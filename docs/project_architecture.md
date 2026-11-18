# DiaPredict-X: Technical Architecture Specification

> [!IMPORTANT]
> **Academic Prototype & Research Scope:**
> *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
>
> *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*

## 1. System Overview

**DiaPredict-X** (*Explainable AI-Based Early Diabetes Risk Assessment and Personalized Prevention Simulation System*) is an academic dual-cohort machine learning risk stratification and interactive health literacy platform. It integrates two independent, complementary machine learning architectures:

1. **System A: Symptom-Based Clinical Screening**
   - **Target Population:** Outpatient hospital presentations / clinical triage.
   - **Data Modality:** 16 self-reported symptoms and demographic parameters.
   - **Core Engine:** Random Forest Classifier trained with 5-fold `StratifiedGroupKFold` cross-validation (0% patient profile leakage).
   - **Screening Objective:** Rapid symptom recognition and triage priority stratification.

2. **System B: CDC Lifestyle-Based Population Health Assessment**
   - **Target Population:** General adult survey respondents (CDC Behavioral Risk Factor Surveillance System - BRFSS 2015, 253,680 records).
   - **Data Modality:** 21 modifiable lifestyle factors, chronic condition histories, and sociodemographic indicators.
   - **Core Engine:** Calibrated XGBoost Gradient Boosted Classifier evaluated under strict group-aware splits.
   - **Screening Objective:** Population-level metabolic risk stratification with dual decision thresholds (Screening-Oriented Model Threshold $T^* = 0.1450$ and Default Model Classification Threshold $T = 0.5000$) and What-If lifestyle risk sensitivity simulation.

---

## 2. Decoupled Dual-Engine Architecture

DiaPredict-X is designed with complete structural decoupling between System A and System B:

```
                      +------------------------------------------+
                      |        FastAPI Unified Backend           |
                      |            (backend/main.py)             |
                      +--------------------+---------------------+
                                           |
             +-----------------------------+-----------------------------+
             |                                                           |
+------------v-------------+                               +-------------v------------+
| System A Service Layer   |                               | System B Service Layer   |
| (Outpatient Symptoms)    |                               | (CDC BRFSS Population)   |
+--------------------------+                               +--------------------------+
| - Preprocessor Pipeline  |                               | - Preprocessor Pipeline  |
| - Random Forest Model    |                               | - XGBoost Champion Model |
| - TreeExplainer (SHAP)   |                               | - TreeExplainer (SHAP)   |
| - LIME Surrogate         |                               | - LIME Surrogate         |
| - What-If Sim Engine     |                               | - What-If Sim Engine     |
| - Clinical Guidance      |                               | - Lifestyle Guidance     |
+------------+-------------+                               +-------------+------------+
             |                                                           |
             |                                                           |
+------------v-----------------------------------------------------------v------------+
|                                SQLite Audit Database                                |
|                           (data/assessment_history.db)                              |
|   +------------------------------------+   +------------------------------------+   |
|   | Table: assessment_history          |   | Table: cdc_assessment_history      |   |
|   | (Prefix: DIA- or UUID4)            |   | (Prefix: CDC- exclusively)         |   |
|   +------------------------------------+   +------------------------------------+   |
+-------------------------------------------------------------------------------------+
```

---

## 3. Technology Stack & Component Decomposition

### 3.1. Frontend Presentation Layer
- **Tech Stack:** HTML5, Modern CSS3 (CSS Variables, Flexbox/Grid), Vanilla JavaScript (ES6+ Modules).
- **Design System:** Healthcare Clinical Blue & White Palette:
  - Primary Clinical Navy: `#1e3a8a` / `#0284c7`
  - Neutral Backgrounds: `#f8fafc` / `#ffffff`
  - High Risk / Alert: `#dc2626`
  - Moderate Warning: `#f59e0b`
  - Healthy Low Risk: `#10b981`
- **Visualization:** Plotly.js for interactive gauges, sensitivity charts, and waterfall graphs; Canvas-rendered gauge fallbacks.
- **Routing:** 13 server-rendered HTML routes mapped directly to FastAPI endpoints.

### 3.2. Backend Application Server
- **Framework:** FastAPI with Uvicorn ASGI server.
- **Design Pattern:** Singleton Lifespan Pattern (`DiaPredictService.get_instance()`).
  - Pre-loads all models, preprocessors, cohort backgrounds, and global SHAP matrices on server boot.
  - Zero warm-up latency during client inference requests.
- **Middleware:** CORS Middleware with explicit header exposure, Structured Logging (`diapredict.server`).

### 3.3. Machine Learning & XAI Subsystems
- **System A:**
  - `models/random_forest.pkl`: Scikit-learn Pipeline with `OneHotEncoder(handle_unknown='ignore')` and `RandomForestClassifier(n_estimators=100, random_state=42)`.
  - `shap.TreeExplainer`: Evaluates tree paths for exact local feature attribution ($f(x) = \phi_0 + \sum \phi_i$).
  - `lime.lime_tabular.LimeTabularExplainer`: Local linear surrogate perturbed around training distribution.
- **System B:**
  - `models/cdc/champion_cdc_model.pkl`: Scikit-learn Pipeline with `ColumnTransformer` (StandardScaler on continuous/ordinal features, passthrough on binary flags) and `XGBClassifier`.
  - `shap.TreeExplainer`: Margin-space and probability-space tree attribution on 21 BRFSS health indicators.
  - `src/cdc/lime_explainer.py`: Specialized 2,500-instance perturbation surrogate for tabular survey data.

### 3.4. Persistence & Security Layer
- **Engine:** Embedded SQLite (`data/assessment_history.db`).
- **Data Segregation:** Strictly segregated physical tables:
  - `assessment_history`: Outpatient symptoms, UUID / DIA- IDs.
  - `cdc_assessment_history`: Population survey records, `CDC-` prefixed IDs.
- **Privacy & Compliance:**
  - Zero PII (Personally Identifiable Information) stored.
  - No client names, IP addresses, dates of birth, or email addresses collected.
  - Purely anonymous assessment tokens for research reproducibility.

---

## 4. End-to-End Data Flow

1. **User Request:** User navigates to `/` and selects either **System A: Symptom Screening** or **System B: CDC Lifestyle Assessment**.
2. **Form Interaction:**
   - Client validates input ranges client-side before transmission.
   - For CDC, user can load 5 validated clinical presets or manually tune 21 sliders/selectors.
3. **Inference Execution:**
   - POST to `/api/assessment/predict` or `/api/cdc/assessment/predict`.
   - FastAPI validates Pydantic model schema (`patient_inputs`).
   - Preprocessing pipeline applies scaling and encoding.
   - Model outputs probability $P \in [0.0, 1.0]$.
   - For CDC, dual cutoffs applied: Screening-Oriented Model Threshold ($T^* = 0.1450$) and Default Model Classification Threshold ($T = 0.5000$).
4. **Explainability Generation:**
   - Local TreeExplainer computes exact SHAP attributions for the instance.
   - Directional flags assigned (Risk-Increasing vs Risk-Decreasing).
   - Local LIME computes linear surrogate weights for top features.
5. **Guidance & Education:**
   - Personalized educational recommendations assembled across 5 or 6 domains.
   - Mandatory non-diagnostic and non-prescriptive disclaimers appended.
6. **Persistence & Return:**
   - Record logged to SQLite table with unique ID.
   - JSON response returned to frontend and rendered in Clinical Blue and White interface.

