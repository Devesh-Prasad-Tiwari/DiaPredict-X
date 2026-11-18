# DiaPredict-X: Explainable Artificial Intelligence (XAI) Methodology

> [!IMPORTANT]
> **Academic Prototype & Research Scope:**
> *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
>
> *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*

## 1. Theoretical Grounding & Explainability Framework

In clinical and public health applications, machine learning models cannot operate as "black boxes." Clinicians and patients require transparent, faithful explanations of how individual risk scores are calculated.

DiaPredict-X implements a **Dual-Framework Explainability Architecture** combining two foundational interpretability paradigms:
1. **SHAP (SHapley Additive exPlanations):** Cooperative game-theoretic feature attribution providing global and local mathematical faithfulness.
2. **LIME (Local Interpretable Model-agnostic Explanations):** Local sparse linear surrogate modeling producing intuitive, human-interpretable decision rules.

---

## 2. SHAP Implementation & Axiomatic Guarantees

### 2.1. The Efficiency (Additivity) Axiom
According to cooperative game theory (Shapley, 1953; Lundberg & Lee, 2017), the unique attribution method satisfying Efficiency, Symmetry, Dummy (Null Effect), and Additivity distributes the payout (model score) as:

$$f(x) = \phi_0 + \sum_{j=1}^{M} \phi_j(x)$$

Where:
- $f(x)$ is the model prediction for patient input vector $x$.
- $\phi_0 = \mathbb{E}[f(X)]$ is the expected baseline prediction across the reference background distribution.
- $\phi_j(x)$ is the exact Shapley contribution of feature $j$.

In DiaPredict-X:
- **System A (Random Forest):** Additivity is verified on the probability scale: $\phi_0 \approx 0.6154$, and $\left| ( \phi_0 + \sum \phi_j ) - P(y=1|x) \right| < 10^{-5}$.
- **System B (XGBoost):** Additivity is computed in margin space (log-odds scale): $\phi_0 \approx -1.8354$ (corresponding to baseline probability 13.76%), where $\sum \phi_j$ reconstructs the exact ensemble margin output before logistic sigmoid transformation.

### 2.2. TreeSHAP Computation
Both System A and System B leverage **TreeSHAP** (Lundberg et al., *Nature Machine Intelligence*, 2020), which computes exact Shapley values in $O(TLD^2)$ time rather than exponential $O(2^M)$ time, where $T$ is the number of trees, $L$ is maximum leaves, and $D$ is maximum tree depth.

### 2.3. CDC Global Feature Importance
Evaluated across a stratified representative cohort of the BRFSS dataset, the top 10 global risk factors determined by mean absolute SHAP value are:

| Rank | Feature | Description | Mean Absolute SHAP | Relative Importance |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `GenHlth` | General Self-Rated Health (1-5) | 0.6019 | 23.32% |
| 2 | `HighBP` | History of Hypertension | 0.4647 | 18.00% |
| 3 | `BMI` | Body Mass Index ($\text{kg}/\text{m}^2$) | 0.3806 | 14.75% |
| 4 | `Age` | Age Category (1-13) | 0.2845 | 11.03% |
| 5 | `HighChol` | History of Hypercholesterolemia | 0.2214 | 8.58% |
| 6 | `CholCheck` | Cholesterol Check in past 5 years | 0.1432 | 5.55% |
| 7 | `PhysHlth` | Days of Poor Physical Health (0-30)| 0.1189 | 4.61% |
| 8 | `DiffWalk` | Difficulty Walking / Climbing Stairs | 0.1042 | 4.04% |
| 9 | `HeartDiseaseorAttack` | History of CHD or Myocardial Infarction | 0.0895 | 3.47% |
| 10 | `Income` | Household Income Tier (1-8) | 0.0712 | 2.76% |

---

## 3. LIME Implementation & Local Surrogate Rules

### 3.1. Local Surrogate Optimization
LIME (Ribeiro, Singh, & Guestrin, KDD 2016) builds an interpretable linear surrogate model $g \in G$ in the local neighborhood of input $x$:

$$\xi(x) = \arg\min_{g \in G} \mathcal{L}(f, g, \pi_x) + \Omega(g)$$

Where:
- $\pi_x(z) = \exp\left(-\frac{D(x,z)^2}{\sigma^2}\right)$ defines an exponential distance kernel weighting perturbed instances $z$.
- $\Omega(g)$ penalizes surrogate model complexity (constrained to $K \le 8$ features).
- In System B, 2,500 perturbed instances are generated around the patient's continuous, ordinal, and binary indicator profile.

### 3.2. Directional Concordance Verification
DiaPredict-X cross-audits SHAP and LIME to evaluate directional alignment between game-theoretic global/local attribution and local linear surrogate rules.

**Definition & Evaluation Protocol:**
- A feature is defined as directionally concordant between SHAP and LIME if its primary attribution direction aligns: $\text{sign}(\phi_j) = \text{sign}(w_j)$, where $\phi_j$ is the SHAP attribution value and $w_j$ is the local linear surrogate weight from LIME.
- Concordance was evaluated across representative test profiles:
  - **System A (Symptom-Based):** Evaluated across 5 representative patient symptom profiles (Polyuria/Polydipsia presentation, Moderate Risk, Atypical presentation, Low Risk, and Male/Obese). Directional concordance on the primary top driver was observed in 4 out of 5 profiles (**80.0%**). Minor divergence can occur when non-linear interactions across discrete symptom flags yield flat or localized linear boundaries under small perturbation radii.
  - **System B (CDC Population):** Evaluated across 5 validated clinical presets (High-Risk Multimorbid, Healthy Low-Risk, Intermediate Borderline, Senior Non-Smoker, and Young Active Sedentary). Directional concordance on the primary risk driver was observed in 5 out of 5 presets (**100.0%**).

**Formal Qualification Statement:**
> **Important Methodological Note:** *LIME explanations were evaluated using representative test profiles. Directional concordance was not independently quantified as a formal percentage across the entire cohort.*

Discrepancies in magnitude and ranking between SHAP and LIME reflect their differing mathematical foundations (additive cooperative game-theoretic marginal contribution across tree paths versus local linear surrogate regression on perturbed samples). They provide complementary perspectives rather than identical mathematical guarantees.

---

## 4. Ethical & Non-Causal Disclaimers

### 4.1. Statistical Attribution vs Physical Causation
Both SHAP and LIME measure **algorithmic sensitivity and conditional association**, NOT physical or biological causality:
- A high positive SHAP value for `GenHlth = 5` indicates that the model heavily relies on poor self-rated health to estimate high diabetes probability. It does NOT prove that improving subjective perception alone reverses glycemic pathophysiology.
- Observational survey data (BRFSS) is inherently cross-sectional; confounding variables and reverse causation (e.g., undiagnosed diabetes causing fatigue, rather than fatigue causing diabetes) must be explicitly recognized.

### 4.2. Embedded Disclaimers
Every explanation rendered in the application UI prominently displays:
> **Non-Causal Interpretability Notice:** Feature attributions represent mathematical contributions to the algorithmic decision boundary based on cross-sectional survey correlations. They do not establish clinical causation, physical etiology, or deterministic prognosis. Always consult a licensed healthcare professional for medical diagnostic evaluation.

