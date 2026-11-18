# DiaPredict-X: What-If Simulation Methodology & Sensitivity Analysis

> [!IMPORTANT]
> **Academic Prototype & Research Scope:**
> *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
>
> *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*

## 1. Simulation Concept & Educational Purpose

The DiaPredict-X **What-If Simulation Engine** empowers users, clinicians, and researchers to explore how hypothetical modifications in individual risk factors affect the machine learning model's estimated diabetes risk.

### 1.1. Core Principle & Sensitivity Notice
> **Important Simulation Limitation:**
> *The What-If simulator modifies selected input features and calculates how the model's predicted probability changes. These results describe model sensitivity to hypothetical input changes. They do not establish that making the corresponding real-world changes will produce the displayed reduction in diabetes risk.*

The simulation evaluates the **algorithmic sensitivity** of the trained model to counterfactual input perturbations:
- Users establish a **Baseline Scenario** ($x_{\text{base}}$).
- Users perturb one or more modifiable features to create a **Counterfactual Scenario** ($x_{\text{mod}}$).
- The engine computes the difference in predicted probability, decomposes the risk trajectory, and tracks shifts in SHAP feature attributions.

### 1.2. Standard Interface Metric Terminology
Across both backend calculation payloads and user-facing frontend interfaces, the simulation metrics are strictly standardized using three canonical labels:
1. **`Baseline Model Probability`**: The initial model-estimated risk output for the patient's baseline profile ($P_{\text{base}} = f(x_{\text{base}})$).
2. **`Modified Scenario Model Probability`**: The model-estimated risk output resulting from the counterfactual input scenario ($P_{\text{mod}} = f(x_{\text{mod}})$).
3. **`Difference in Predicted Probability`**: The directional shift in predicted probability expressed strictly in **percentage points** ($\Delta P_{\text{pp}} = [P_{\text{mod}} - P_{\text{base}}] \times 100$). Relative percentage change is reported independently to prevent confounding percentage-point differences with relative risk reductions.

---

## 2. Mathematical Formulation

### 2.1. Absolute & Percentage-Point Probability Shift
Let $f: \mathcal{X} \to [0, 1]$ represent the calibrated machine learning prediction pipeline.

The absolute risk shift is defined as:
$$\Delta P = f(x_{\text{mod}}) - f(x_{\text{base}})$$

To prevent user misinterpretation of probabilities, the primary difference is explicitly presented in **percentage points (pp)**:
$$\Delta P_{\text{pp}} = \Delta P \times 100 = \left[ f(x_{\text{mod}}) - f(x_{\text{base}}) \right] \times 100$$

- If $\Delta P_{\text{pp}} < 0$, the modified scenario achieves an **algorithmic risk reduction**.
- If $\Delta P_{\text{pp}} > 0$, the modified scenario reflects an **algorithmic risk increase**.
- If $\Delta P_{\text{pp}} = 0$, the perturbation has **neutral effect** on the decision boundary.

> **Critical Distinction: Percentage Points ($\Delta P_{\text{pp}}$) vs Relative Percentage Change:**
> A decrease from 40% to 30% predicted probability represents a **-10.0 percentage-point difference** ($\Delta P_{\text{pp}} = -10.0\text{ pp}$), but a **-25.0% relative reduction** ($\frac{30 - 40}{40} \times 100$). Reporting relative percentage without clarifying the baseline can mislead users; thus, DiaPredict-X mandates that the primary metric is always labeled **`Difference in Predicted Probability`** in percentage points.

### 2.2. Relative Percentage Change & Safe Zero Handling
The relative percentage change compares the magnitude of shift relative to the initial risk:

$$\text{Relative Change (\%)} = \begin{cases} 
\frac{f(x_{\text{mod}}) - f(x_{\text{base}})}{f(x_{\text{base}})} \times 100 & \text{if } f(x_{\text{base}}) \ge \epsilon \\
0.0 & \text{if } f(x_{\text{base}}) < \epsilon 
\end{cases}$$

Where $\epsilon = 10^{-6}$ is a numerical floor preventing `ZeroDivisionError` or asymptotic distortion when baseline probability approaches zero.

### 2.3. SHAP Attribution Delta Tracking
Beyond aggregate probability, the simulation decomposes the underlying drivers of change by calculating feature attribution shifts:

$$\Delta \phi_j = \phi_j(x_{\text{mod}}) - \phi_j(x_{\text{base}})$$

Where:
- $\phi_j(x_{\text{base}})$ is the Shapley value of feature $j$ in the baseline scenario.
- $\phi_j(x_{\text{mod}})$ is the Shapley value of feature $j$ in the counterfactual scenario.
- Features with negative $\Delta \phi_j$ represent specific protective shifts induced by the user's modifications (e.g., normalizing blood pressure or reducing BMI).

---

## 3. Feature Categorization & Modifiability

The CDC BRFSS feature set is categorized into modifiable lifestyle factors, clinical indicators, and non-modifiable demographics:

| Domain | Feature | Modifiability | Simulation Range |
| :--- | :--- | :---: | :---: |
| **Lifestyle** | `PhysActivity` | Modifiable | 0 (Inactive) $\leftrightarrow$ 1 (Active) |
| **Lifestyle** | `Fruits` | Modifiable | 0 (<1/day) $\leftrightarrow$ 1 ($\ge$1/day) |
| **Lifestyle** | `Veggies` | Modifiable | 0 (<1/day) $\leftrightarrow$ 1 ($\ge$1/day) |
| **Lifestyle** | `HvyAlcoholConsump` | Modifiable | 0 (No) $\leftrightarrow$ 1 (Yes) |
| **Lifestyle** | `Smoker` | Modifiable | 0 (No) $\leftrightarrow$ 1 (Yes) |
| **Anthropometric** | `BMI` | Modifiable | 12.0 to 70.0 $\text{kg}/\text{m}^2$ |
| **Clinical Indicator**| `HighBP` | Modifiable / Clinical | 0 (Controlled/Normal) $\leftrightarrow$ 1 (Hypertensive) |
| **Clinical Indicator**| `HighChol` | Modifiable / Clinical | 0 (Controlled/Normal) $\leftrightarrow$ 1 (Hypercholesterolemic)|
| **Clinical Indicator**| `GenHlth` | Subjective / Modifiable | 1 (Excellent) to 5 (Poor) |
| **Demographics** | `Age` | Non-Modifiable | 1 (18-24) to 13 (80+) |
| **Demographics** | `Sex` | Non-Modifiable | 0 (Female), 1 (Male) |
| **Chronic History** | `Stroke` | Non-Modifiable Event | 0 (No) $\leftrightarrow$ 1 (Yes) |
| **Chronic History** | `HeartDiseaseorAttack`| Non-Modifiable Event | 0 (No) $\leftrightarrow$ 1 (Yes) |

---

## 4. Formal Simulation Test Verification

The simulation engine was audited across 10 rigorous test conditions:

1. **Zero Change Condition:** Baseline == Modified inputs $\implies \Delta P_{\text{pp}} = 0.0$ and 0 changed features.
2. **Single Modifiable Improvement:** Normalizing HighBP (1 $\to$ 0) yields significant risk reduction ($\Delta P_{\text{pp}} = -13.11\text{ pp}$).
3. **Single Modifiable Degradation:** Removing vegetable consumption on healthy baseline increases risk ($\Delta P_{\text{pp}} \ge -0.1\text{ pp}$).
4. **Multi-Feature Improvement:** Combined optimization (HighBP 0, BMI 26, PhysActivity 1, Veggies 1) yields compound risk reduction ($\Delta P_{\text{pp}} < -2.0\text{ pp}$).
5. **Non-Modifiable Demographic Aging:** Simulating advancing age (Category 3 $\to$ Category 9) increases risk ($\Delta P_{\text{pp}} > 0\text{ pp}$).
6. **Boundary Limit Testing:** Simulation evaluates safely at extreme valid bounds (BMI 12.0 and 70.0; PhysHlth 0 and 30).
7. **Safe Division by Zero:** Low risk baseline ($P \approx 0.0036$) handles relative change without division overflow.
8. **Ordinal Shift:** Subjective health improvement (`GenHlth` 4 Poor $\to$ 1 Excellent) produces strong reduction.
9. **Attribution Delta Tracking:** Verified that $\Delta \phi_j$ is computed for each perturbed parameter.
10. **Input Validation:** Missing keys or out-of-range numerical values are cleanly rejected with `ValueError` or `KeyError`.

---

## 5. Critical Ethical Guardrails

### 5.1. Non-Causal Nature of What-If Scenarios
- **Important Distinction:** Adjusting slider inputs in an interactive web application demonstrates **model response sensitivity**, NOT biological prognosis.
- A simulated drop of 10 percentage points from modifying survey responses does not guarantee physical prevention of type 2 diabetes.
- Real biological risk reduction requires sustained clinical, nutritional, and medical interventions guided by licensed healthcare providers.
- Every simulation screen in DiaPredict-X includes clear disclaimers preventing misinterpretation of simulation outputs as medical guarantees.

