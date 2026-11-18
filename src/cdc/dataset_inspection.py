"""
DiaPredict-X: CDC Dataset Inspection Module
Module: src/cdc/dataset_inspection.py

Performs deep structural inspection of the CDC BRFSS 2015 dataset:
- File metadata, shape, dimensions, memory footprint.
- Target variable analysis (Diabetes_binary: 0 = No diabetes, 1 = Prediabetes or diabetes).
- Comprehensive feature profiling with official CDC BRFSS / UCI codebook definitions.
- Correlation analysis (feature-to-target and feature-to-feature).
"""

import os
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd

# Official CDC BRFSS 2015 / UCI Dataset Feature Metadata
CDC_FEATURE_METADATA = {
    "Diabetes_binary": {
        "description": "Diabetes status indicator (0 = No diabetes, 1 = Prediabetes or diabetes).",
        "type": "Binary Target",
        "values": "0: No diabetes (healthy/control), 1: Prediabetes or diabetes mellitus",
        "source_var": "_RFHYPE5 / DIABETE3 (Recoded)"
    },
    "HighBP": {
        "description": "High blood pressure diagnosis by healthcare professional.",
        "type": "Binary Feature",
        "values": "0: No high BP, 1: High BP diagnosed",
        "source_var": "_RFHYPE5"
    },
    "HighChol": {
        "description": "High blood cholesterol diagnosis by healthcare professional.",
        "type": "Binary Feature",
        "values": "0: No high cholesterol, 1: High cholesterol diagnosed",
        "source_var": "TOLDHI2"
    },
    "CholCheck": {
        "description": "Cholesterol check performed within past five years.",
        "type": "Binary Feature",
        "values": "0: No check in 5 years, 1: Checked within 5 years",
        "source_var": "_CHOLCHK"
    },
    "BMI": {
        "description": "Body Mass Index calculated as weight (kg) / [height (m)]^2.",
        "type": "Continuous / Integer",
        "values": "Range: 12.0 to 98.0 kg/m²",
        "source_var": "_BMI5"
    },
    "Smoker": {
        "description": "Have you smoked at least 100 cigarettes in your entire life? (~5 packs).",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "SMOKE100"
    },
    "Stroke": {
        "description": "Ever told you had a stroke by a medical professional.",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "CVDSTRK3"
    },
    "HeartDiseaseorAttack": {
        "description": "Ever told you had coronary heart disease (CHD) or myocardial infarction (MI).",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "_MICHD"
    },
    "PhysActivity": {
        "description": "Physical activity or exercise during the past 30 days other than regular job.",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "_TOTINDA"
    },
    "Fruits": {
        "description": "Consume fruit 1 or more times per day.",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "_FRTLT1"
    },
    "Veggies": {
        "description": "Consume dark green or other vegetables 1 or more times per day.",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "_VEGLT1"
    },
    "HvyAlcoholConsump": {
        "description": "Heavy alcohol consumption (Adult men >14 drinks/week, women >7 drinks/week).",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "_DRNKDY4"
    },
    "AnyHealthcare": {
        "description": "Have any kind of healthcare coverage (health insurance, HMO, Medicare, etc.).",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "HLTHPLN1"
    },
    "NoDocbcCost": {
        "description": "Needed to see a doctor in past 12 months but could not because of cost.",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "MEDCOST"
    },
    "GenHlth": {
        "description": "Self-rated general health status on an ordinal 5-point Likert scale.",
        "type": "Ordinal Scale (1-5)",
        "values": "1: Excellent, 2: Very Good, 3: Good, 4: Fair, 5: Poor",
        "source_var": "GENHLTH"
    },
    "MentHlth": {
        "description": "Number of days in past 30 days mental health was not good (stress, depression).",
        "type": "Discrete Count (0-30)",
        "values": "0 to 30 days",
        "source_var": "MENTHLTH"
    },
    "PhysHlth": {
        "description": "Number of days in past 30 days physical illness or injury occurred.",
        "type": "Discrete Count (0-30)",
        "values": "0 to 30 days",
        "source_var": "PHYSHLTH"
    },
    "DiffWalk": {
        "description": "Serious difficulty walking or climbing stairs.",
        "type": "Binary Feature",
        "values": "0: No, 1: Yes",
        "source_var": "DIFFWALK"
    },
    "Sex": {
        "description": "Biological sex of survey respondent.",
        "type": "Binary Feature",
        "values": "0: Female, 1: Male",
        "source_var": "SEX"
    },
    "Age": {
        "description": "13-level ordinal age category (binned in 5-year intervals).",
        "type": "Ordinal Category (1-13)",
        "values": "1: 18-24, 2: 25-29, 3: 30-34, 4: 35-39, 5: 40-44, 6: 45-49, 7: 50-54, 8: 55-59, 9: 60-64, 10: 65-69, 11: 70-74, 12: 75-79, 13: 80+",
        "source_var": "_AGEG5YR"
    },
    "Education": {
        "description": "Highest level of education completed on an ordinal 6-point scale.",
        "type": "Ordinal Category (1-6)",
        "values": "1: Never attended / KG, 2: Elementary (1-8), 3: Some high school (9-11), 4: High school graduate / GED, 5: Some college / Tech, 6: College graduate (4+ yrs)",
        "source_var": "_EDUCAG"
    },
    "Income": {
        "description": "Annual household income from all sources on an 8-point ordinal scale.",
        "type": "Ordinal Category (1-8)",
        "values": "1: <$10k, 2: $10k-<$15k, 3: $15k-<$20k, 4: $20k-<$25k, 5: $25k-<$35k, 6: $35k-<$50k, 7: $50k-<$75k, 8: $75k+",
        "source_var": "_INCOMG"
    }
}


class CDCDatasetInspector:
    """Performs deep structural inspection and metadata extraction on CDC BRFSS 2015 dataset."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"CDC dataset file not found at: {filepath}")

        self.file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        self.df: pd.DataFrame = pd.DataFrame()
        self.target_stats: Dict[str, Any] = {}
        self.feature_stats: pd.DataFrame = pd.DataFrame()
        self.correlations: pd.Series = pd.Series(dtype=float)

    def load_data(self) -> pd.DataFrame:
        """Loads dataset and records shape and memory footprint."""
        self.df = pd.read_csv(self.filepath)
        return self.df

    def inspect_target(self, target_col: str = "Diabetes_binary") -> Dict[str, Any]:
        """
        Analyzes the target variable:
        Class 0: No diabetes
        Class 1: Prediabetes or diabetes (IMPORTANT: Not confirmed diabetes only).
        """
        if self.df.empty:
            self.load_data()

        if target_col not in self.df.columns:
            raise KeyError(f"Target column '{target_col}' not found in dataset columns.")

        target_series = self.df[target_col]
        counts = target_series.value_counts().sort_index()
        proportions = target_series.value_counts(normalize=True).sort_index()

        c0 = int(counts.get(0.0, 0))
        c1 = int(counts.get(1.0, 0))
        total = c0 + c1

        pct0 = (c0 / total) * 100.0
        pct1 = (c1 / total) * 100.0
        imbalance_ratio = round(c0 / c1, 4) if c1 > 0 else 0.0

        self.target_stats = {
            "target_column": target_col,
            "total_records": total,
            "class_0_count": c0,
            "class_1_count": c1,
            "class_0_pct": round(pct0, 2),
            "class_1_pct": round(pct1, 2),
            "imbalance_ratio": imbalance_ratio,
            "unique_values": sorted(target_series.unique().tolist()),
            "class_0_label": "No diabetes",
            "class_1_label": "Prediabetes or diabetes"
        }
        return self.target_stats

    def inspect_features(self) -> pd.DataFrame:
        """Computes comprehensive descriptive statistics for all 22 columns."""
        if self.df.empty:
            self.load_data()

        rows = []
        for col in self.df.columns:
            series = self.df[col]
            meta = CDC_FEATURE_METADATA.get(col, {})
            u_vals = sorted(series.unique().tolist())
            n_unique = len(u_vals)

            row = {
                "Feature": col,
                "Description": meta.get("description", "N/A"),
                "Type": meta.get("type", str(series.dtype)),
                "Dtype": str(series.dtype),
                "N_Unique": n_unique,
                "Min": float(series.min()),
                "Max": float(series.max()),
                "Mean": round(float(series.mean()), 4),
                "Median": float(series.median()),
                "Std": round(float(series.std()), 4),
                "IQR": round(float(series.quantile(0.75) - series.quantile(0.25)), 4),
                "Source_Variable": meta.get("source_var", "N/A")
            }
            rows.append(row)

        self.feature_stats = pd.DataFrame(rows)
        return self.feature_stats

    def compute_correlations(self, target_col: str = "Diabetes_binary") -> Tuple[pd.Series, pd.DataFrame]:
        """Calculates Pearson correlation with target and full feature-to-feature correlation matrix."""
        if self.df.empty:
            self.load_data()

        corr_matrix = self.df.corr()
        target_corr = corr_matrix[target_col].drop(target_col).sort_values(ascending=False)
        self.correlations = target_corr
        return target_corr, corr_matrix

