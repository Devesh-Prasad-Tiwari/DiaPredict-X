# 🩺 DiaPredict-X
### Explainable AI-Based Early Diabetes Risk Assessment and Personalized Prevention Simulation System

> [!IMPORTANT]
> **Academic Prototype & Research Scope:**
> *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
>
> *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*

**DiaPredict-X** is an academic machine learning and Explainable Artificial Intelligence (XAI) screening and simulation platform. Designed for early diabetes risk stratification and preventive health education, DiaPredict-X integrates **two independent, complementary clinical AI architectures**:

1. **System A (Symptom-Based Clinical Screening):**
   - High-sensitivity triage engine trained on 520 outpatient hospital records (Sylhet Diabetes Hospital).
   - Powered by a champion **Random Forest Classifier** (**0.9850 ROC-AUC**, **95.31% Sensitivity**).
   - Target Definition: Clinical classification based on presentation of hallmark diabetic symptoms at time of visit.
   - Features 16 clinical symptoms & demographics with local SHAP waterfall & LIME linear surrogates.

2. **System B (CDC Lifestyle-Based Population Screening):**
   - Population health screening engine trained on 253,680 survey records from the CDC Behavioral Risk Factor Surveillance System (BRFSS 2015).
   - Powered by a calibrated champion **XGBoost Classifier** (**0.8302 Held-Out ROC-AUC**, **0.4421 PR-AUC**).
   - Target Definition: Survey classification where the positive class indicates self-reported prediabetes or diagnosed diabetes.
   - Employs a **Dual Decision Threshold** framework: **Screening-Oriented Model Threshold** ($T^* = 0.1450$, yielding **77.82% Sensitivity**) and **Default Model Classification Threshold** ($T = 0.5000$).
   - Evaluates 21 modifiable lifestyle factors, chronic conditions, and socioeconomic indicators.

Both systems are unified under a modern **HTML5, CSS3, Vanilla JavaScript, and FastAPI** web application adhering strictly to a **Clinical Blue and White** healthcare design system.

---

## 🌟 Key Platform Capabilities

- **Dual-Model Clinical Architecture:** Seamlessly toggles between acute outpatient symptom triage (System A) and large-scale epidemiological lifestyle screening (System B).
- **Game-Theoretic Explainability (SHAP):** Exact polynomial-time TreeSHAP evaluations satisfying the Efficiency Axiom ($f(x) = \phi_0 + \sum \phi_i$) for both models, with global beeswarm rankings and local waterfall decompositions.
- **Sparse Linear Surrogates (LIME):** Perturbed neighborhood sampling generating human-interpretable decision rules. LIME explanations were evaluated using representative test profiles. Directional concordance was not independently quantified as a formal percentage across the entire cohort.
- **Interactive What-If Simulation Engine:** Allows users to explore hypothetical scenarios, computing percentage-point probability shifts ($\Delta P_{\text{pp}}$), relative changes, and individual SHAP attribution deltas ($\Delta \phi_j$) with safe zero-baseline handling. Results describe model sensitivity to hypothetical input changes and do not establish that making corresponding real-world changes will produce the displayed reduction in diabetes risk.
- **Evidence-Conscious Prevention Education:** Dynamic, non-prescriptive, non-diagnostic guidance across 5 clinical domains (System A) and 6 lifestyle domains (System B) referencing **ADA**, **CDC**, **USPSTF**, and **WHO** standards of care.
- **Anonymous Audit Logging & Table Segregation:** Embedded SQLite database (`data/assessment_history.db`) with completely segregated physical tables (`assessment_history` vs `cdc_assessment_history`), zero namespace collision, zero PII, and CSV export.
- **100% Automated Test Coverage:** Comprehensive pytest verification suite with 76 discrete tests passing across all components, backed by automated SHA-256 baseline asset hashing.

---

## 🏗️ System Architecture & Directory Layout

```text
DiaPredict-X/
├── backend/                         # FastAPI Application Backend Server
│   ├── main.py                      # Server entry point, CORS, static mounting, 13 HTML routes
│   ├── services.py                  # Singleton service layer (DiaPredictService)
│   ├── schemas.py                   # Pydantic validation schemas for requests & responses
│   └── api/                         # REST API Routers
│       ├── assessment.py            # System A Inference endpoints
│       ├── explainability.py        # System A SHAP & LIME endpoints
│       ├── simulation.py            # System A What-If Simulation endpoint
│       ├── recommendations.py       # System A Recommendations endpoint
│       ├── history.py               # System A History endpoints
│       └── cdc.py                   # System B Unified CDC router (/api/cdc/...)
│
├── frontend/                        # Modern Web Interface (HTML5, CSS3, Vanilla JS)
│   ├── index.html                   # Dual-Card Portal Landing Page
│   ├── pages/                       # Multi-page application views
│   │   ├── assessment.html          # System A 16-symptom questionnaire
│   │   ├── results.html             # System A risk gauge & clinical next steps
│   │   ├── explainability.html      # System A SHAP waterfall & LIME surrogate
│   │   ├── simulator.html           # System A counterfactual scenario simulator
│   │   ├── recommendations.html     # System A clinical screening education
│   │   ├── history.html             # Tabbed dual-model audit history & CSV export
│   │   ├── about.html               # Technical architecture, benchmarks & disclaimers
│   │   ├── cdc_assessment.html      # System B 21-parameter CDC lifestyle questionnaire
│   │   ├── cdc_results.html         # System B dual-threshold screening results
│   │   ├── cdc_explainability.html  # System B TreeSHAP attribution & LIME rules
│   │   ├── cdc_simulator.html       # System B What-If sensitivity simulator & shifts
│   │   └── cdc_recommendations.html # System B 6-domain lifestyle recommendations
│   ├── css/                         # Clinical Blue & White design system
│   │   ├── style.css                # Base clinical tokens, typography & layout
│   │   ├── dashboard.css            # Medical cards, gauges, segmented controls
│   │   └── responsive.css           # Desktop, tablet & mobile viewports
│   └── js/                          # Vanilla JavaScript modular controllers
│       ├── api.js                   # Unified REST API client
│       ├── app.js                   # State manager & UI helpers
│       ├── assessment.js            # System A form handler
│       ├── results.js               # System A Plotly gauge renderer
│       ├── explainability.js        # System A waterfall visualizer
│       ├── simulator.js             # System A scenario engine
│       ├── recommendations.js       # System A guidance engine
│       ├── history.js               # Tabbed audit history table & export
│       ├── cdc_assessment.js        # System B form handler & preset loader
│       ├── cdc_results.js           # System B dual-cutoff card renderer
│       ├── cdc_explainability.js    # System B SHAP & LIME interactive charts
│       ├── cdc_simulator.js         # System B counterfactual sensitivity runner
│       └── cdc_recommendations.js   # System B 6-domain guidance renderer
│
├── src/                             # Core Python ML & XAI Implementations
│   ├── preprocessing.py             # System A schema validation & encoding
│   ├── validation.py                # StratifiedGroupKFold cross-validation
│   ├── train.py                     # System A training routines
│   ├── evaluate.py                  # System A evaluation metrics
│   ├── explainability.py            # System A SHAP TreeExplainer
│   ├── lime_explainer.py            # System A LIME surrogate
│   ├── simulation_engine.py         # System A What-If simulation engine
│   ├── recommendation_engine.py     # System A educational guidance
│   ├── assessment_history.py        # System A SQLite database persistence
│   └── cdc/                         # System B CDC Dedicated Modules
│       ├── preprocessing.py         # CDC group-aware splitting & pipelines
│       ├── train.py                 # CDC 6-algorithm benchmark trainer
│       ├── evaluate.py              # CDC metrics & dual-threshold evaluation
│       ├── explainability.py        # CDC SHAP TreeExplainer & margin math
│       ├── lime_explainer.py        # CDC LIME 2500-instance surrogate
│       ├── simulation_engine.py     # CDC What-If simulation & attribution shifts
│       └── recommendation_engine.py # CDC 6-domain evidence-based guidance
│
├── models/                          # Persisted Model Artifacts (Strictly Preserved)
│   ├── random_forest.pkl            # System A champion pipeline (SHA-256 verified)
│   ├── xgboost_model.pkl            # System A benchmark model
│   ├── svm_model.pkl                # System A benchmark model
│   ├── logistic_regression.pkl      # System A benchmark model
│   ├── knn_model.pkl                # System A benchmark model
│   └── cdc/                         # System B CDC Model Artifacts
│       ├── champion_cdc_model.pkl   # System B champion pipeline (SHA-256 verified)
│       ├── cdc_logistic_regression.pkl # CDC benchmark model
│       ├── cdc_random_forest.pkl    # CDC benchmark model
│       ├── cdc_decision_tree.pkl    # CDC benchmark model
│       ├── cdc_knn.pkl              # CDC benchmark model
│       └── cdc_model_metadata.json  # Comprehensive cross-validation metadata
│
├── data/                            # Preserved Datasets & Persistence
│   ├── raw/                         # Raw baseline datasets (SHA-256 verified)
│   │   ├── diabetes_data_upload.csv # System A 520 hospital records
│   │   └── diabetes_binary_health_indicators_BRFSS2015.csv # System B 253,680 CDC records
│   ├── processed/cdc/               # Leakage-safe train (202,943) & test (50,737) sets
│   └── assessment_history.db        # SQLite database (assessment_history & cdc_assessment_history)
│
├── tests/                           # Automated Verification Suite (Pytest)
│   ├── test_symptom_assessment.py   # System A model, 16 features, risk tiers
│   ├── test_cdc_assessment.py       # System B model, 21 indicators, dual thresholds
│   ├── test_explainability.py       # SHAP additivity axiom, LIME surrogate, concordance
│   ├── test_simulation.py           # 10 formal What-If simulation audit conditions
│   ├── test_recommendations.py      # Non-prescriptive, non-diagnostic guardrails
│   ├── test_database.py             # SQLite schema, table segregation, zero PII
│   └── test_api.py                  # 14 REST endpoints, 13 HTML routes, CORS, errors
│
├── docs/                            # Comprehensive Technical Documentation
│   ├── project_architecture.md      # Detailed system architecture & data flows
│   ├── dataset_documentation.md     # Cohort provenance, feature dictionaries, encodings
│   ├── model_evaluation.md          # Complete benchmarking tables & dual cutoffs
│   ├── explainable_ai.md            # SHAP & LIME mathematical grounding
│   ├── simulation_methodology.md    # What-If sensitivity mechanics & formulas
│   ├── api_documentation.md         # Full REST API endpoint reference
│   ├── limitations.md               # Academic, clinical, and survey limitations
│   └── testing_guide.md             # Testing execution & browser verification guide
│
├── reports/                         # Generated Audit Reports & Verification Artifacts
│   ├── final_project_audit.txt      # Master comprehensive project audit report
│   ├── final_test_results.txt       # Master automated test execution report (76/76 passed)
│   ├── final_integrity_report.txt   # SHA-256 file preservation & leakage report
│   ├── final_feature_checklist.md   # Implementation verification matrix
│   └── final_screenshots/           # High-resolution screenshots of all 10 application pages
│
├── scripts/                         # Executable Audit & Operational Scripts
│   ├── run_final_audit.py           # Master audit runner (Pytest + Hashes + DB)
│   ├── capture_final_screenshots.py # Headless WebDriver visual capture suite
│   ├── test_phase16_integration.py  # Phase 16 end-to-end integration suite
│   └── run_cdc_training.py          # CDC benchmark training pipeline
│
├── requirements.txt                 # Pinned project dependencies
└── README.md                        # Project documentation
```

---

## 📊 Model Performance Benchmarks

### System A: Outpatient Symptom Screening (520 Records)
*5-Fold Stratified Group K-Fold Cross-Validation (251 unique profile hashes, 0% leakage):*

| Model Family | ROC-AUC | Recall (Sensitivity) | Specificity | F1-Score | Brier Score | Decision Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Champion)** | **0.9850** | **0.9531** | **0.9650** | **0.9570** | **0.0412** | **1 (Selected)** |
| **XGBoost Classifier** | 0.9818 | 0.9406 | 0.9600 | 0.9468 | 0.0448 | 2 |
| **Support Vector Machine (RBF)** | 0.9786 | 0.9250 | 0.9500 | 0.9324 | 0.0521 | 3 |
| **Logistic Regression (L2)** | 0.9723 | 0.8969 | 0.9350 | 0.9067 | 0.0683 | 4 |
| **K-Nearest Neighbors (k=5)** | 0.9612 | 0.8812 | 0.9050 | 0.8840 | 0.0815 | 5 |

### System B: CDC Population Health Screening (253,680 Records)
*Evaluated on independent, held-out test partition (50,737 records, zero profile overlap):*

| Model Family | Held-Out ROC-AUC | Held-Out PR-AUC | Brier Score | Log-Loss | Decision Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Champion)** | **0.8302** | **0.4421** | **0.0924** | **0.3152** | **1 (Selected)** |
| **Logistic Regression** | 0.8258 | 0.4335 | 0.0938 | 0.3204 | 2 |
| **Random Forest** | 0.8211 | 0.4240 | 0.0957 | 0.3281 | 3 |
| **Linear SVM** | 0.8210 | 0.4215 | 0.0955 | 0.3220 | 4 |
| **Decision Tree (Pruned)** | 0.7410 | 0.3250 | 0.1082 | 0.4120 | 5 |
| **K-Nearest Neighbors** | 0.7180 | 0.2890 | 0.1195 | 0.4530 | 6 |

### System B Dual Decision Thresholds
- **Screening-Oriented Model Threshold ($T^* = 0.1450$):** **Sensitivity: 77.82%** | **Specificity: 72.91%** | **Balanced Accuracy: 75.36%**
- **Default Model Classification Threshold ($T = 0.5000$):** **Specificity: 97.43%** | **Precision: 54.12%** | **Sensitivity: 20.31%**

---

## 🚀 Quickstart & Execution

### 1. Installation
Clone or navigate to the workspace and install requirements:
```bash
cd C:\DiaPredict-X
pip install -r requirements.txt
```

### 2. Launch the Application Server
Run the FastAPI application via Uvicorn:
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Access the Web Application
- **Portal Landing Page:** [http://localhost:8000/](http://localhost:8000/)
- **System A (Symptom Assessment):** [http://localhost:8000/assessment](http://localhost:8000/assessment)
- **System B (CDC Lifestyle Assessment):** [http://localhost:8000/cdc/assessment](http://localhost:8000/cdc/assessment)
- **Tabbed Assessment History:** [http://localhost:8000/history](http://localhost:8000/history)
- **Interactive REST API Documentation (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

### 4. Run the Master Automated Audit
```bash
python scripts/run_final_audit.py
```
*(Executes SHA-256 integrity checks, database audits, and all 76 pytest test cases, outputting to `reports/final_test_results.txt`).*

---

## ⚖️ Academic Prototype Declaration, Clinical Disclaimers & Regulatory Notice

1. **Academic Prototype Status:**
   *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
2. **Cross-Sectional Dataset Limitation:**
   *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*
3. **Non-Diagnostic Research Designation:**
   *These results represent machine-learning classifications based on survey data. They do not diagnose diabetes or confirm a medical condition. Consult a qualified healthcare professional for appropriate testing and interpretation.*
4. **Definitive Clinical Testing:** Only a licensed physician or healthcare professional can diagnose diabetes. Any individual with elevated risk or persistent symptoms must undergo formal venous laboratory testing (**HbA1c**, **Fasting Plasma Glucose**, or **Oral Glucose Tolerance Test**).
5. **What-If Simulation Sensitivity:**
   *The What-If simulator modifies selected input features and calculates how the model's predicted probability changes. These results describe model sensitivity to hypothetical input changes. They do not establish that making the corresponding real-world changes will produce the displayed reduction in diabetes risk.*
