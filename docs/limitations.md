# DiaPredict-X: Academic, Clinical & Ethical Limitations

## 1. Regulatory Status & Academic Prototype Designation

### 1.1. Formal Academic Designation
**DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.**

It is NOT a cleared or approved medical device (such as FDA 510(k), De Novo, or CE mark) and must NEVER be used as a standalone diagnostic system or substitute for professional medical judgment.

### 1.2. Cross-Sectional Nature & Lack of Longitudinal Prognosis
**Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.**

Neither model is a clinically validated future-onset prediction model. The machine learning outputs reflect statistical associations within observational cross-sectional cohorts, not prospective clinical trajectories.

### 1.3. Distinct Target Definitions
The two systems evaluate fundamentally different clinical targets:
- **System A:** Symptom-based classification using the UCI Early Stage Diabetes Risk Prediction dataset (520 hospital presentations from Sylhet Diabetes Hospital, Bangladesh), predicting presence of clinical diabetes symptoms.
- **System B:** CDC BRFSS-based classification (253,680 survey records from the 2015 BRFSS), where the positive class (`Diabetes_binary = 1`) explicitly includes both **prediabetes and diagnosed diabetes**.

### 1.4. Gold-Standard Clinical Diagnostic Criteria
No machine learning model can establish a definitive diagnosis of Type 2 Diabetes Mellitus. According to the **American Diabetes Association (ADA) Standards of Care in Diabetes**, definitive clinical diagnosis requires verified venous blood laboratory assays:
- **Fasting Plasma Glucose (FPG):** $\ge 126\text{ mg/dL}$ ($7.0\text{ mmol/L}$) following an 8-hour fast.
- **2-Hour Oral Glucose Tolerance Test (OGTT):** $\ge 200\text{ mg/dL}$ ($11.1\text{ mmol/L}$) using 75g anhydrous glucose.
- **Glycated Hemoglobin (HbA1c):** $\ge 6.5\%$ ($48\text{ mmol/mol}$) performed in an NGSP-certified laboratory.
- **Random Plasma Glucose:** $\ge 200\text{ mg/dL}$ ($11.1\text{ mmol/L}$) in a patient with classic symptoms of hyperglycemia.

DiaPredict-X provides statistical probability stratification for screening awareness, which must always be confirmed by laboratory testing.

---

## 2. Dataset Provenance & Epidemiological Limitations

### 2.1. System A (520 Clinical Symptom Cohort)
- **Hospital Presentation Bias:** The dataset originates from Sylhet Diabetes Hospital in Bangladesh. Patients presenting to a specialized diabetes center are inherently symptomatic and seek care due to acute distress.
- **Limited Sample Size:** 520 records represent a relatively small sample size, which, while exhibiting high sensitivity (95.31%), may not generalize to asymptomatic populations in primary care or community screening settings.
- **Geographic & Demographic Homogeneity:** The cohort reflects specific South Asian genetic, dietary, and lifestyle demographics. Transferability to Western or other ethnic populations cannot be assumed without local re-calibration.

### 2.2. System B (253,680 CDC BRFSS Cohort)
- **Cross-Sectional Survey Design:** The CDC Behavioral Risk Factor Surveillance System (BRFSS) is a cross-sectional telephone survey. Cross-sectional data captures **prevalence at a single time snapshot**, making it fundamentally incapable of demonstrating temporal etiology, longitudinal disease progression, or prospective incidence.
- **Self-Report Measurement Error:** All 21 features in the BRFSS dataset are self-reported by telephone respondents:
  - **Height & Weight (BMI):** Systematic bias often results in self-reported height overestimation and weight underestimation, leading to deflated BMI classifications.
  - **Social Desirability Bias:** Over-reporting of physical activity, fruit, and vegetable consumption, alongside under-reporting of smoking and heavy alcohol consumption, is well-documented in epidemiological survey literature.
  - **Subjective Ordinal Scales:** Features like `GenHlth` (General Health 1-5) and `MentHlth` / `PhysHlth` (days feeling unwell) are inherently subjective and influenced by cultural, socioeconomic, and psychological factors.
- **Sampling Exclusions:** BRFSS excludes institutionalized populations (e.g., nursing homes, correctional facilities), individuals lacking cellular or landline telephone access, and individuals unable to complete interviews in English or Spanish.

---

## 3. Explainability & Counterfactual Simulation Guardrails

### 3.1. Association vs Causality in Explainable AI
- **Statistical Sensitivity:** SHAP and LIME values quantify how perturbing feature values alters the model's numerical output across its learned decision surface.
- **Risk of Reification:** Clinicians and patients must avoid reifying statistical attributions as physical causes. For example, while `GenHlth = 5` (Poor) receives a substantial positive SHAP contribution, this reflects an associative risk marker rather than a direct biological mechanism.
- **LIME Directional Evaluation:** LIME explanations were evaluated using representative test profiles. Directional concordance was not independently quantified as a formal percentage across the entire cohort.

### 3.2. What-If Simulation Limitations & Guardrails
- **Hypothetical Sensitivity Analysis:** The What-If simulator modifies selected input features and calculates how the model's predicted probability changes. These results describe model sensitivity to hypothetical input changes. They do not establish that making the corresponding real-world changes will produce the displayed reduction in diabetes risk.
- **No Guarantee of Physical Disease Prevention:** A 12 percentage-point reduction in model-estimated risk from toggling hypertension or BMI does NOT imply that a patient will definitively avoid diabetes. Disease prevention is multi-factorial, dependent on genetics, medication adherence, environmental determinants, and sustained lifestyle changes.

---

## 4. Class Imbalance & Model Decision Thresholds

### 4.1. Screening-Oriented Model Threshold ($T^* = 0.1450$)
- **Label:** Screening-Oriented Model Threshold
- **Explanation:** This is a model-based decision threshold selected through the project's validation process to support a screening-oriented classification strategy (Sensitivity: 77.82%, Specificity: 72.91%).
- **Precision-Recall Trade-off:** In the CDC cohort, positive cases (prediabetes + diabetes) account for only 13.93% of respondents. At $T^* = 0.1450$, the positive predictive value (precision) is 31.25%.
- **Screening Implication:** Approximately 68% of individuals flagged under the screening-oriented threshold will test negative upon definitive diagnostic blood testing. This false-positive burden is expected in initial screening to avoid missing at-risk individuals, but underscores that model scores cannot confirm disease.

### 4.2. Default Model Classification Threshold ($T = 0.5000$)
- **Label:** Default Model Classification Threshold
- **Explanation:** This is the default probability threshold used for binary classification. It does not represent a clinical diagnostic threshold or a medically validated cutoff.
- At $T = 0.5000$, specificity is 97.43% and precision is 54.12%, but sensitivity drops to 20.31%, missing nearly 80% of individuals with prediabetes or diabetes.
