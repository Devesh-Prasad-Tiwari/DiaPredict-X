# DiaPredict-X: Verification & Testing Execution Guide

## 1. Overview of the Testing Suite

DiaPredict-X includes a multi-tiered verification framework designed to guarantee software reliability, numerical reproducibility, mathematical explainability, and database integrity:

1. **Automated Unit & Integration Tests (Pytest):** 7 dedicated test modules covering 76 discrete test cases across all system components.
2. **Master Audit Runner (`scripts/run_final_audit.py`):** Unites SHA-256 baseline hashing, database isolation, and test execution into an audit report.
3. **Phase 16 Dual-Model Integration Suite (`scripts/test_phase16_integration.py`):** End-to-end HTTP integration tests against live FastAPI endpoints.
4. **Visual UI Capture Suite (`scripts/capture_final_screenshots.py`):** Headless WebDriver automation capturing visual proof of application pages.

---

## 2. Prerequisites & Environment Setup

Ensure Python 3.10+ (tested on Python 3.14) is installed with project dependencies:

```bash
cd c:\DiaPredict-X
pip install -r requirements.txt
```

Verify installed packages:
```bash
python -c "import fastapi, uvicorn, sklearn, xgboost, shap, lime, pytest; print('Environment Ready')"
```

---

## 3. Running the Automated Pytest Suite

### 3.1. Complete Test Suite
To run all 76 tests across all 7 modules:
```bash
pytest tests -v
```

Expected output:
```
======================= 76 passed, 4 warnings in ~7.1s =======================
```

### 3.2. Running Individual Test Modules

| Module | Scope | Command |
| :--- | :--- | :--- |
| **System A Symptoms** | Model loading, 16 symptoms, risk tiers, persistence | `pytest tests/test_symptom_assessment.py -v` |
| **System B CDC** | 21 indicators, dual cutoffs ($T^*=0.145$, $T=0.5$), presets | `pytest tests/test_cdc_assessment.py -v` |
| **Explainable AI** | SHAP additivity axiom, LIME surrogate rules, concordance | `pytest tests/test_explainability.py -v` |
| **What-If Simulation**| 10 simulation test conditions, attribution deltas | `pytest tests/test_simulation.py -v` |
| **Recommendations** | 5 System A / 6 System B domains, non-prescriptive guardrails| `pytest tests/test_recommendations.py -v` |
| **Database & Privacy**| SQLite schema, table segregation, zero PII | `pytest tests/test_database.py -v` |
| **FastAPI REST API** | 14 API endpoints, 13 HTML routes, error handling, CORS | `pytest tests/test_api.py -v` |

---

## 4. Running the Final Master Project Audit

Execute the master audit script:
```bash
python scripts/run_final_audit.py
```

This script automatically:
1. Computes and verifies SHA-256 hashes for all 4 baseline files:
   - `data/raw/diabetes_data_upload.csv`
   - `models/random_forest.pkl`
   - `data/raw/diabetes_binary_health_indicators_BRFSS2015.csv`
   - `models/cdc/champion_cdc_model.pkl`
2. Audits SQLite `data/assessment_history.db` for complete table isolation (zero cross-table namespace leakage).
3. Executes the full `pytest` suite and captures all logs.
4. Writes the master report to `reports/final_test_results.txt`.

---

## 5. Capturing Final UI Screenshots

To regenerate all 10 high-resolution application screenshots in `reports/final_screenshots/`:

1. Ensure the backend server is running:
   ```bash
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. Execute the headless screenshot capturer:
   ```bash
   python scripts/capture_final_screenshots.py
   ```
3. Verify output files in `reports/final_screenshots/`:
   - `01_homepage.png`
   - `02_symptom_assessment.png`
   - `03_symptom_results.png`
   - `04_cdc_assessment.png`
   - `05_cdc_results.png`
   - `06_shap_explanations.png`
   - `07_lime_explanations.png`
   - `08_what_if_simulator.png`
   - `09_recommendations_dashboard.png`
   - `10_assessment_history.png`

---

## 6. Manual Browser Verification Guide

1. Open your web browser and navigate to `http://localhost:8000/`.
2. **Homepage:** Observe the Clinical Blue and White theme, dual model selection cards, and system statistics.
3. **System A Workflow:**
   - Click **Launch Symptom Assessment** (`/assessment`).
   - Toggle Polyuria=Yes, Polydipsia=Yes, sudden weight loss=Yes.
   - Click **Run AI Risk Evaluation**.
   - Verify the gauge displays High Risk Tier ($\ge 70\%$) on `/results`.
   - Click **Explore Explainability** (`/explainability`) to view SHAP waterfall and LIME rules.
   - Click **What-If Simulator** (`/simulator`) to toggle cardinal symptoms to "No" and observe risk decrease.
4. **System B CDC Workflow:**
   - Click **System B: CDC Population Screening** in sidebar or navigate to `/cdc/assessment`.
   - Select **High-Risk Multimorbid Profile** from the preset dropdown to auto-populate the 21 health indicators.
   - Click **Run CDC Population Risk Evaluation**.
   - Review `/cdc/results`: observe Dual Cutoff display (Screening vs Diagnostic predictions).
   - Navigate to `/cdc/explainability` to view SHAP feature attributions and LIME local surrogate rules.
   - Navigate to `/cdc/simulator` to test counterfactual scenarios (e.g., lowering BMI from 47 to 28, normalizing HighBP).
   - Navigate to `/cdc/recommendations` to inspect evidence-conscious guidance across all 6 lifestyle domains.
5. **Audit History:**
   - Navigate to `/history`.
   - Switch between **System A: Symptom Screening** and **System B: CDC Population Assessment** tabs to verify table segregation.

