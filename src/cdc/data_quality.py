"""
DiaPredict-X: CDC Dataset Data Quality & Integrity Auditor
Module: src/cdc/data_quality.py

Investigates:
- Missing, null, NaN, and infinite values.
- Exact duplicate rows (including target).
- Repeated feature profiles (excluding target).
- Target-label conflicts across identical feature combinations.
- Physiological bounds, unexpected categorical codes, and constant features.
- Outliers across BMI, Mental Health, and Physical Health.
- Potential data leakage risks under standard vs group cross-validation.
"""

from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd


class CDCDataQualityAuditor:
    """Audits data quality, consistency, duplicates, and leakage hazards in CDC BRFSS 2015."""

    def __init__(self, df: pd.DataFrame, target_col: str = "Diabetes_binary"):
        self.df = df
        self.target_col = target_col
        self.feature_cols = [c for c in df.columns if c != target_col]

    def audit_missing_values(self) -> Dict[str, Any]:
        """Checks for missing, null, or infinite values across all 22 columns."""
        null_counts = self.df.isnull().sum()
        total_nulls = int(null_counts.sum())
        nan_cols = null_counts[null_counts > 0].to_dict()

        inf_counts = np.isinf(self.df.select_dtypes(include=[np.number])).sum()
        total_infs = int(inf_counts.sum())

        return {
            "total_missing_values": total_nulls,
            "total_infinite_values": total_infs,
            "has_missing": total_nulls > 0,
            "columns_with_missing": nan_cols,
            "completeness_pct": round(100.0 * (1 - (total_nulls / (self.df.shape[0] * self.df.shape[1]))), 4)
        }

    def audit_duplicates(self) -> Dict[str, Any]:
        """
        Deep duplicate analysis:
        1. Exact duplicate rows (including target).
        2. Repeated feature profiles (excluding target).
        3. Identical feature combinations with conflicting target labels.
        4. Target distribution before and after theoretical deduplication.
        """
        n_total = len(self.df)

        # 1. Exact duplicates (including target)
        exact_dup_mask = self.df.duplicated()
        exact_dup_count = int(exact_dup_mask.sum())
        exact_dup_pct = round((exact_dup_count / n_total) * 100.0, 2)
        n_unique_rows = n_total - exact_dup_count

        # 2. Feature profiles (excluding target)
        profile_dup_mask = self.df.duplicated(subset=self.feature_cols, keep=False)
        profile_dup_rows = int(profile_dup_mask.sum())
        n_unique_profiles = int(self.df.drop_duplicates(subset=self.feature_cols).shape[0])

        # 3. Conflicting profiles (identical features with >1 unique target label)
        grouped = self.df.groupby(self.feature_cols)[self.target_col].agg(["nunique", "count"])
        conflicting_profiles = grouped[grouped["nunique"] > 1]
        n_conflicting_profiles = len(conflicting_profiles)
        n_rows_in_conflicts = int(conflicting_profiles["count"].sum())

        # Consistent repeated profiles
        consistent_profiles = grouped[(grouped["nunique"] == 1) & (grouped["count"] > 1)]
        n_consistent_profiles = len(consistent_profiles)
        n_rows_in_consistent = int(consistent_profiles["count"].sum())

        # 4. Target distribution before exact deduplication
        c0_orig = int((self.df[self.target_col] == 0.0).sum())
        c1_orig = int((self.df[self.target_col] == 1.0).sum())
        ratio_orig = round(c0_orig / c1_orig, 4)

        # Target distribution after exact deduplication
        dedup_df = self.df.drop_duplicates()
        c0_dedup = int((dedup_df[self.target_col] == 0.0).sum())
        c1_dedup = int((dedup_df[self.target_col] == 1.0).sum())
        ratio_dedup = round(c0_dedup / c1_dedup, 4)

        return {
            "total_records": n_total,
            "exact_duplicate_rows": exact_dup_count,
            "exact_duplicate_pct": exact_dup_pct,
            "unique_rows_count": n_unique_rows,
            "unique_feature_profiles": n_unique_profiles,
            "rows_sharing_profiles": profile_dup_rows,
            "conflicting_profiles_count": n_conflicting_profiles,
            "rows_in_conflicting_profiles": n_rows_in_conflicts,
            "consistent_repeated_profiles_count": n_consistent_profiles,
            "rows_in_consistent_profiles": n_rows_in_consistent,
            "target_before_dedup": {
                "class_0": c0_orig, "class_1": c1_orig,
                "pct_0": round(c0_orig / n_total * 100, 2),
                "pct_1": round(c1_orig / n_total * 100, 2),
                "imbalance_ratio": ratio_orig
            },
            "target_after_dedup": {
                "class_0": c0_dedup, "class_1": c1_dedup,
                "pct_0": round(c0_dedup / len(dedup_df) * 100, 2),
                "pct_1": round(c1_dedup / len(dedup_df) * 100, 2),
                "imbalance_ratio": ratio_dedup
            }
        }

    def audit_validity_and_bounds(self) -> Dict[str, Any]:
        """
        Validates physiological ranges and discrete codes for all 22 columns:
        - Binary features must be strictly {0.0, 1.0}.
        - GenHlth in [1.0, 5.0].
        - MentHlth, PhysHlth in [0.0, 30.0].
        - Age in [1.0, 13.0].
        - Education in [1.0, 6.0].
        - Income in [1.0, 8.0].
        - BMI in [12.0, 98.0].
        """
        bounds_spec = {
            "Diabetes_binary": (0.0, 1.0),
            "HighBP": (0.0, 1.0),
            "HighChol": (0.0, 1.0),
            "CholCheck": (0.0, 1.0),
            "BMI": (12.0, 98.0),
            "Smoker": (0.0, 1.0),
            "Stroke": (0.0, 1.0),
            "HeartDiseaseorAttack": (0.0, 1.0),
            "PhysActivity": (0.0, 1.0),
            "Fruits": (0.0, 1.0),
            "Veggies": (0.0, 1.0),
            "HvyAlcoholConsump": (0.0, 1.0),
            "AnyHealthcare": (0.0, 1.0),
            "NoDocbcCost": (0.0, 1.0),
            "GenHlth": (1.0, 5.0),
            "MentHlth": (0.0, 30.0),
            "PhysHlth": (0.0, 30.0),
            "DiffWalk": (0.0, 1.0),
            "Sex": (0.0, 1.0),
            "Age": (1.0, 13.0),
            "Education": (1.0, 6.0),
            "Income": (1.0, 8.0),
        }

        violations = {}
        constant_features = []

        for col, (b_min, b_max) in bounds_spec.items():
            s = self.df[col]
            if s.nunique() <= 1:
                constant_features.append(col)

            out_of_bounds = s[(s < b_min) | (s > b_max)]
            if len(out_of_bounds) > 0:
                violations[col] = {
                    "expected_range": [b_min, b_max],
                    "violating_rows": len(out_of_bounds),
                    "min_observed": float(s.min()),
                    "max_observed": float(s.max())
                }

        # BMI Outlier / Distribution Analysis
        bmi = self.df["BMI"]
        bmi_percentiles = {
            "p1": float(bmi.quantile(0.01)),
            "p5": float(bmi.quantile(0.05)),
            "p25": float(bmi.quantile(0.25)),
            "p50": float(bmi.quantile(0.50)),
            "p75": float(bmi.quantile(0.75)),
            "p95": float(bmi.quantile(0.95)),
            "p99": float(bmi.quantile(0.99))
        }

        extreme_bmi_count = int((bmi > 70.0).sum())
        underweight_count = int((bmi < 18.5).sum())
        normal_weight_count = int(((bmi >= 18.5) & (bmi < 25.0)).sum())
        overweight_count = int(((bmi >= 25.0) & (bmi < 30.0)).sum())
        obese_count = int((bmi >= 30.0).sum())

        return {
            "all_features_within_bounds": len(violations) == 0,
            "violations": violations,
            "constant_features": constant_features,
            "bmi_percentiles": bmi_percentiles,
            "bmi_clinical_categories": {
                "underweight_lt_18_5": underweight_count,
                "normal_18_5_to_24_9": normal_weight_count,
                "overweight_25_to_29_9": overweight_count,
                "obese_ge_30": obese_count,
                "extreme_obesity_gt_70": extreme_bmi_count
            },
            "zero_inflation": {
                "MentHlth_zero_days_count": int((self.df["MentHlth"] == 0.0).sum()),
                "MentHlth_zero_days_pct": round(float((self.df["MentHlth"] == 0.0).mean() * 100), 2),
                "PhysHlth_zero_days_count": int((self.df["PhysHlth"] == 0.0).sum()),
                "PhysHlth_zero_days_pct": round(float((self.df["PhysHlth"] == 0.0).mean() * 100), 2)
            }
        }

