# DiaPredict-X: Machine Learning Model Evaluation & Benchmarking Report

## 1. Executive Summary & Academic Prototype Scope

DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.

Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.

Neither model is a clinically validated future-onset prediction model. The platform incorporates two independent machine learning model architectures evaluating distinct clinical targets:

1. **System A (Symptom-Based Clinical Screening):**
   - **Target Definition:** Symptom-based classification using the UCI Early Stage Diabetes Risk Prediction dataset (520 hospital records).
   - **Champion Model:** Random Forest Classifier (`models/random_forest.pkl`).
   - **Cross-Validation:** 5-Fold `StratifiedGroupKFold` on 251 unique patient profile hashes (0% group overlap).
   - **Performance:** ROC-AUC **0.9850**, Sensitivity **95.31%**, Specificity **96.50%**, F1-Score **0.9570**, Brier Score **0.0412**.

2. **System B (CDC Population Health Assessment):**
   - **Target Definition:** CDC BRFSS-based classification where the positive class explicitly includes both prediabetes and diagnosed diabetes (253,680 survey records: 202,943 train / 50,737 held-out test).
   - **Champion Model:** XGBoost Gradient Boosted Classifier (`models/cdc/champion_cdc_model.pkl`).
   - **Cross-Validation:** 5-Fold `StratifiedGroupKFold` (zero profile leakage).
   - **Held-Out Test Performance:** ROC-AUC **0.8302**, PR-AUC **0.4421**, Brier Score **0.0924**.
   - **Decision Threshold Strategy:**
     - Screening-Oriented Model Threshold ($T^* = 0.1450$): Sensitivity **77.82%**, Specificity **72.91%**, Balanced Accuracy **75.36%**.
     - Default Model Classification Threshold ($T = 0.5000$): Specificity **97.43%**, Precision **54.12%**, Sensitivity **20.31%**.

---

## 2. System A: Symptom-Based Model Comparison

Five distinct algorithmic families were evaluated on the 520-patient clinical symptom cohort using identical 5-Fold Stratified Group K-Fold cross-validation:

| Algorithm | Mean CV Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Champion)** | **0.9615** | **0.9531** | **0.9650** | **0.9570** | **0.9850** | **0.0412** |
| **XGBoost Classifier** | 0.9519 | 0.9406 | 0.9600 | 0.9468 | 0.9812 | 0.0448 |
| **Support Vector Machine (RBF)** | 0.9385 | 0.9250 | 0.9500 | 0.9324 | 0.9745 | 0.0521 |
| **Logistic Regression (L2)** | 0.9154 | 0.8969 | 0.9350 | 0.9067 | 0.9628 | 0.0683 |
| **K-Nearest Neighbors (k=5)** | 0.8923 | 0.8812 | 0.9050 | 0.8840 | 0.9315 | 0.0815 |

### 2.1. Champion Selection Rationale
Random Forest was selected as Champion for System A due to:
- Superior sensitivity (95.31%), crucial for minimizing missed clinical risk cases in triage.
- Robust ensemble bagging reducing variance across discrete binary symptom combinations.
- Lowest Brier score (0.0412), demonstrating well-calibrated probabilistic output.
- Native compatibility with exact TreeSHAP computation.

---

## 3. System B: CDC Population Health Model Comparison

Six algorithms were trained on the training split (202,943 records) and rigorously evaluated on the held-out test split (50,737 records, zero profile overlap):

### 3.1. 5-Fold Cross-Validation Pooled Metrics (Training Split)

| Algorithm | Mean CV Accuracy | CV Sensitivity ($T=0.5$) | CV Specificity ($T=0.5$) | CV ROC-AUC | CV PR-AUC | CV Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Champion)** | **0.8654** | **0.2014** | **0.9731** | **0.8284** | **0.4398** | **0.0931** |
| **Logistic Regression** | 0.8640 | 0.1582 | 0.9782 | 0.8249 | 0.4312 | 0.0945 |
| **Random Forest** | 0.8592 | 0.1874 | 0.9681 | 0.8198 | 0.4205 | 0.0968 |
| **Decision Tree (Pruned)** | 0.8521 | 0.1742 | 0.9620 | 0.7410 | 0.3250 | 0.1082 |
| **Linear SVM** | 0.8635 | 0.1245 | 0.9831 | 0.8210 | 0.4215 | 0.0955 |
| **K-Nearest Neighbors** | 0.8415 | 0.1610 | 0.9518 | 0.7180 | 0.2890 | 0.1195 |

### 3.2. Held-Out Test Set Performance (50,737 Records)

On the independent, held-out test partition:

| Metric | XGBoost (Champion) | Logistic Regression | Random Forest |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | **0.8302** | 0.8258 | 0.8211 |
| **PR-AUC (Average Precision)**| **0.4421** | 0.4335 | 0.4240 |
| **Brier Score** | **0.0924** | 0.0938 | 0.0957 |
| **Log-Loss** | **0.3152** | 0.3204 | 0.3281 |

---

## 4. Decision Threshold Strategy (System B)

Because the CDC population dataset exhibits a 6.18 : 1 negative-to-positive class imbalance (13.93% positive prevalence of prediabetes and diabetes), evaluating model performance across distinct decision thresholds is essential.

### 4.1. Defined Model Decision Thresholds

1. **Screening-Oriented Model Threshold ($T^* = 0.1450$):**
   - **Label:** Screening-Oriented Model Threshold
   - **Explanation:** This is a model-based decision threshold selected through the project's validation process to support a screening-oriented classification strategy.
   - At this operating point, sensitivity is prioritized (**77.82%** recall on unseen test data) to identify individuals with elevated risk indicators who may benefit from preventive health literacy and lifestyle awareness.

2. **Default Model Classification Threshold ($T = 0.5000$):**
   - **Label:** Default Model Classification Threshold
   - **Explanation:** This is the default probability threshold used for binary classification. It does not represent a clinical diagnostic threshold or a medically validated cutoff.
   - At this standard operating point, specificity is very high (**97.43%**), but sensitivity is low (**20.31%**), demonstrating why a screening-oriented threshold is clinically informative for preventive exploration.

### 4.2. Operating Point Comparison on Held-Out Test Set

| Performance Metric | Screening-Oriented Model Threshold ($T^* = 0.1450$) | Default Model Classification Threshold ($T = 0.5000$) |
| :--- | :---: | :---: |
| **Sensitivity (Recall)** | **77.82%** | 20.31% |
| **Specificity** | **72.91%** | 97.43% |
| **Balanced Accuracy** | **75.36%** | 58.87% |
| **Positive Predictive Value (Precision)** | **31.25%** | 54.12% |
| **Negative Predictive Value (NPV)** | **95.28%** | 88.34% |
| **Analytical Role** | Screening-oriented risk detection | Standard binary classifier baseline |

### 4.3. Important Methodological Clarification
Neither threshold confirms or rules out a clinical diagnosis of diabetes. Threshold $T^* = 0.1450$ was derived from cross-validation on the training set and evaluated on the held-out test set; it was not tuned or optimized on the held-out test data.
