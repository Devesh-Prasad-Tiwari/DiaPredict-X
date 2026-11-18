# DiaPredict-X: Dataset Documentation & Provenance

> [!IMPORTANT]
> **Academic Prototype & Research Scope:**
> *DiaPredict-X is a completed academic prototype suitable for B.Tech capstone demonstration, academic evaluation and controlled research presentation. It is not a clinically validated diagnostic system and is not approved for real-world medical decision-making.*
>
> *Both datasets are cross-sectional. Consequently, the system performs dataset-based classification and model sensitivity analysis. It does not establish an individual's future diabetes onset.*

## 1. Overview of Cohorts & Target Definitions

DiaPredict-X incorporates two distinct datasets representing different clinical contexts and specific target definitions:

| Attribute | System A: Symptom Dataset | System B: CDC Population Dataset |
| :--- | :--- | :--- |
| **Source** | Sylhet Diabetes Hospital (Bangladesh) | CDC BRFSS 2015 Survey (USA) |
| **File Location** | `data/raw/diabetes_data_upload.csv` | `data/raw/diabetes_binary_health_indicators_BRFSS2015.csv` |
| **Total Records** | 520 patients | 253,680 survey respondents |
| **Target Variable** | `class` (`Positive` / `Negative`) | `Diabetes_binary` (`0`: No Diabetes, `1`: Prediabetes/Diabetes) |
| **Target Definition** | Outpatient clinical symptom-based classification at time of hospital presentation | Self-reported survey response: ever told by a health professional you have prediabetes or diabetes |
| **Positive Class Prevalence** | 320 / 520 (61.54%) | 35,346 / 253,680 (13.93%) |
| **Input Features** | 16 clinical symptoms & demographics | 21 lifestyle, chronic conditions, socioeconomic indicators |
| **Primary Use Case** | Acute outpatient triage & symptom recognition | Large-scale population health screening & prevention |
| **Designation** | Academic research prototype | Academic research prototype |

---

## 2. System A: Early Stage Diabetes Risk Prediction Dataset

### 2.1. Provenance & Clinical Setting
- **Origin:** Collected at the Sylhet Diabetes Hospital in Sylhet, Bangladesh.
- **Publication:** Islam, M. M. F., et al. (2020). *Likelihood prediction of diabetes at early stage using data mining techniques.* Computer Methods and Programs in Biomedicine.
- **Format:** CSV, 520 records, 17 columns (16 features + 1 target).

### 2.2. Feature Dictionary
1. **Age:** Integer (16 to 90 years). Patient chronological age.
2. **Gender:** Categorical (`Male`, `Female`). Biological sex.
3. **Polyuria:** Binary (`Yes`, `No`). Frequent, excessive urination (hallmark osmotic diuresis).
4. **Polydipsia:** Binary (`Yes`, `No`). Intense, persistent thirst.
5. **sudden weight loss:** Binary (`Yes`, `No`). Rapid unintentional loss of body mass.
6. **weakness:** Binary (`Yes`, `No`). Generalized fatigue and lethargy.
7. **Polyphagia:** Binary (`Yes`, `No`). Excessive hunger / unquenched appetite.
8. **Genital thrush:** Binary (`Yes`, `No`). Candidiasis / fungal infections.
9. **visual blurring:** Binary (`Yes`, `No`). Osmotic swelling of the lens causing refractive changes.
10. **Itching:** Binary (`Yes`, `No`). Pruritus associated with xerosis or hyperglycemia.
11. **Irritability:** Binary (`Yes`, `No`). Mood alterations and emotional volatility.
12. **delayed healing:** Binary (`Yes`, `No`). Impaired wound repair and prolonged recovery.
13. **partial paresis:** Binary (`Yes`, `No`). Peripheral neuropathic muscle weakness.
14. **muscle stiffness:** Binary (`Yes`, `No`). Musculoskeletal rigidity.
15. **Alopecia:** Binary (`Yes`, `No`). Hair loss.
16. **Obesity:** Binary (`Yes`, `No`). Self-reported clinical obesity.
17. **class (Target):** Categorical (`Positive`, `Negative`). Verified clinical diagnosis.

### 2.3. Preprocessing & Integrity Verification
- **Duplicate Profiles:** Analysis revealed 269 duplicate rows corresponding to identical symptom presentations. To prevent data leakage, a **Stratified Group K-Fold** splitting strategy on unique symptom hashes was mandated (251 unique profiles, 0% cross-fold leakage).
- **SHA-256 Checksum:** `7889d9d0beb7dd1ccc58da99f72763f16afb259b5dbbaa086f8195366ff66137` (verified 100% intact).

---

## 3. System B: CDC BRFSS 2015 Diabetes Health Indicators Dataset

### 3.1. Provenance & Epidemiological Context
- **Origin:** Centers for Disease Control and Prevention (CDC) Behavioral Risk Factor Surveillance System (BRFSS) 2015.
- **Dimensions:** 253,680 records $\times$ 22 columns (21 input features + 1 target).
- **Target Variable:** `Diabetes_binary`:
  - `0`: No diabetes diagnosis (218,334 records, 86.07%).
  - `1`: Diagnosed prediabetes or diabetes (35,346 records, 13.93%).
- **Class Imbalance:** Approximately 6.18 : 1 negative-to-positive ratio.

### 3.2. Feature Dictionary & Encoding Standards

| Feature Name | Type | Value Range | BRFSS Description |
| :--- | :--- | :--- | :--- |
| `HighBP` | Binary | 0 or 1 | 1 = Ever told by health professional you have high blood pressure |
| `HighChol` | Binary | 0 or 1 | 1 = Ever told by health professional you have high blood cholesterol |
| `CholCheck` | Binary | 0 or 1 | 1 = Cholesterol check within past five years |
| `BMI` | Continuous | 12.0 - 98.0 | Body Mass Index ($\text{kg}/\text{m}^2$) |
| `Smoker` | Binary | 0 or 1 | 1 = Smoked at least 100 cigarettes in entire life |
| `Stroke` | Binary | 0 or 1 | 1 = Ever told you had a stroke |
| `HeartDiseaseorAttack`| Binary | 0 or 1 | 1 = Reported coronary heart disease (CHD) or myocardial infarction (MI) |
| `PhysActivity` | Binary | 0 or 1 | 1 = Physical activity in past 30 days other than regular job |
| `Fruits` | Binary | 0 or 1 | 1 = Consumes fruit 1 or more times per day |
| `Veggies` | Binary | 0 or 1 | 1 = Consumes vegetables 1 or more times per day |
| `HvyAlcoholConsump` | Binary | 0 or 1 | 1 = Heavy drinker (adult men >14 drinks/week; adult women >7 drinks/week) |
| `AnyHealthcare` | Binary | 0 or 1 | 1 = Any healthcare coverage (insurance, HMO, government plan) |
| `NoDocbcCost` | Binary | 0 or 1 | 1 = Was there a time in past 12 months needed doctor but couldn't due to cost |
| `GenHlth` | Ordinal | 1 to 5 | General health rating: 1=Excellent, 2=Very Good, 3=Good, 4=Fair, 5=Poor |
| `MentHlth` | Discrete | 0 to 30 | Days of poor mental health in past 30 days |
| `PhysHlth` | Discrete | 0 to 30 | Days of physical illness or injury in past 30 days |
| `DiffWalk` | Binary | 0 or 1 | 1 = Serious difficulty walking or climbing stairs |
| `Sex` | Binary | 0 or 1 | 0 = Female, 1 = Male |
| `Age` | Ordinal | 1 to 13 | 13 age categories: 1=(18-24), 2=(25-29), ..., 9=(60-64), ..., 13=(80+) |
| `Education` | Ordinal | 1 to 6 | Education level: 1=Never attended, 2=Elementary, ..., 6=College 4+ years |
| `Income` | Ordinal | 1 to 8 | Income scale: 1=<\$10k, 2=\$10k-\$15k, ..., 5=\$25k-\$35k, ..., 8=>\$75k |

### 3.3. Duplicate Profile Clustering & Group-Aware Partitioning
- **Identical Profiles:** Due to discrete survey categorizations across 253,680 records, 24,206 duplicate rows representing shared health demographic profiles exist.
- **Split Strategy:** Group-aware partitioning (`GroupShuffleSplit` on SHA-256 profile fingerprints) was conducted:
  - **Training Set (`cdc_train.csv`):** 202,943 records (80.0%).
  - **Held-Out Test Set (`cdc_test.csv`):** 50,737 records (20.0%).
  - **Profile Overlap:** 0.000% overlap between train and test splits, guaranteeing zero data leakage.
- **SHA-256 Checksum:** `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` (verified 100% intact).

