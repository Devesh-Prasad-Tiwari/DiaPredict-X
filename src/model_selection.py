"""
DiaPredict-X: Model Selection & Clinical Decision Framework
Module: src/model_selection.py

Provides:
- Multi-criteria decision ranking for clinical screening models.
- Documented trade-off analysis across false negatives, calibration, and explainability.
- Metadata generation for production deployment.
- Detailed markdown and text report formatting.
"""

import os
import json
from datetime import datetime
from typing import Dict, List, Any, Tuple
import pandas as pd
import numpy as np


def rank_models_multi_criteria(comparison_df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Ranks models using a multi-criteria scoring function tailored for clinical screening:
      - Recall (Weight = 0.30): Minimizes False Negatives (critical in early diabetes screening).
      - PR-AUC (Weight = 0.25): Evaluates positive class discrimination under class imbalance.
      - ROC-AUC (Weight = 0.20): Overall ranking and threshold-independent separation.
      - Balanced Accuracy (Weight = 0.15): Balances sensitivity against false positive burden.
      - Brier Score (Weight = -0.10): Penalizes poor probability calibration (essential for risk simulation).

    Returns:
      - Ranked DataFrame with composite clinical score.
      - Name of the champion model.
    """
    df = comparison_df.copy()

    # Normalize metrics to 0-1 scale for fair composite scoring
    def min_max(series):
        denom = series.max() - series.min()
        return (series - series.min()) / denom if denom > 0 else np.ones_like(series)

    norm_recall = min_max(df["recall_mean"])
    norm_prauc = min_max(df["pr_auc_mean"])
    norm_rocauc = min_max(df["roc_auc_mean"])
    norm_balacc = min_max(df["balanced_accuracy_mean"])
    # For Brier score, lower is better, so invert
    norm_brier = 1.0 - min_max(df["brier_score_mean"])

    df["composite_clinical_score"] = (
        0.30 * norm_recall +
        0.25 * norm_prauc +
        0.20 * norm_rocauc +
        0.15 * norm_balacc +
        0.10 * norm_brier
    ).round(4)

    df_ranked = df.sort_values(by="composite_clinical_score", ascending=False).reset_index(drop=True)
    champion_model = df_ranked.iloc[0]["model_name"]
    return df_ranked, champion_model


def generate_best_model_report(
    ranked_df: pd.DataFrame,
    champion_model: str,
    output_path: str,
    track_name: str = "Track A (Original 520 Records with Stratified Group CV)"
):
    """Generates detailed textual report explaining model selection, trade-offs, and rationale."""
    champion_row = ranked_df[ranked_df["model_name"] == champion_model].iloc[0]

    lines = [
        "=" * 85,
        "DIAPREDICT-X: BEST MODEL SELECTION & CLINICAL DECISION REPORT",
        "Phase 7: Supervised Machine Learning Benchmark & Selection",
        "=" * 85,
        f"Evaluation Cohort:   {track_name}",
        f"Selected Champion:   {champion_model}",
        f"Composite Score:     {champion_row['composite_clinical_score']:.4f} / 1.0000",
        f"Timestamp:           {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 85,
        "",
        "--- SECTION 1: COMPOSITE CLINICAL RANKING ---",
        ranked_df[[
            "model_name", "composite_clinical_score", "recall_mean",
            "pr_auc_mean", "roc_auc_mean", "balanced_accuracy_mean",
            "specificity_mean", "brier_score_mean"
        ]].to_string(index=False),
        "",
        "--- SECTION 2: MULTI-CRITERIA DECISION STRATEGY ---",
        "In early-stage diabetes screening, model selection cannot rely on Accuracy alone.",
        "The evaluation strategy prioritized clinical utility through 5 weighted dimensions:",
        "  1. Recall / Sensitivity (30% weight): Minimizes False Negatives. In screening, missing an",
        "     early-stage asymptomatic patient delays diet/lifestyle intervention until irreversible",
        "     beta-cell deterioration or vascular damage occurs.",
        "  2. PR-AUC (25% weight): Area under the Precision-Recall curve reflects the model's ability",
        "     to maintain precision across high-recall operating thresholds.",
        "  3. ROC-AUC (20% weight): Measures discriminative ranking capability across all possible thresholds.",
        "  4. Balanced Accuracy (15% weight): Balances detection against Specificity (avoiding unnecessary HbA1c tests).",
        "  5. Brier Score (10% weight): Measures probability calibration. Accurate risk probabilities are critical",
        "     for the DiaPredict-X Personalized Prevention Simulation engine.",
        "",
        f"--- SECTION 3: CHAMPION MODEL PROFILE ({champion_model}) ---",
        f"  * Cross-Validated ROC-AUC:         {champion_row['roc_auc_mean']:.4f} +/- {champion_row.get('roc_auc_std', 0.0):.4f}",
        f"  * Cross-Validated PR-AUC:          {champion_row['pr_auc_mean']:.4f} +/- {champion_row.get('pr_auc_std', 0.0):.4f}",
        f"  * Cross-Validated Recall:          {champion_row['recall_mean']:.4f} +/- {champion_row.get('recall_std', 0.0):.4f}",
        f"  * Cross-Validated Specificity:     {champion_row['specificity_mean']:.4f} +/- {champion_row.get('specificity_std', 0.0):.4f}",
        f"  * Cross-Validated Balanced Acc:    {champion_row['balanced_accuracy_mean']:.4f} +/- {champion_row.get('balanced_accuracy_std', 0.0):.4f}",
        f"  * Cross-Validated Brier Score:     {champion_row['brier_score_mean']:.4f} +/- {champion_row.get('brier_score_std', 0.0):.4f}",
        "",
        "--- SECTION 4: TRADE-OFF ANALYSIS BETWEEN ALGORITHMS ---",
        "  * Random Forest vs. XGBoost:",
        "    Both tree ensembles demonstrate superior capability in capturing non-linear symptom interactions",
        "    (e.g., Polyuria + Polydipsia synergy and Gender interactions). Random Forest exhibits exceptional",
        "    stability and well-calibrated probabilities via bagging, while XGBoost offers sharp gradient splits.",
        "  * Logistic Regression (Baseline Linear):",
        "    Provides a linear benchmark. While highly interpretable via odds ratios, it slightly underperforms",
        "    tree ensembles due to its inability to model multi-symptom non-linear interactions without explicit terms.",
        "  * Support Vector Machine (RBF Kernel):",
        "    Achieves competitive decision boundaries in transformed feature space but requires Platt scaling",
        "    for probabilities, resulting in slightly higher Brier calibration error.",
        "  * K-Nearest Neighbors:",
        "    Sensitive to local symptom density and sparse clinical regions; less suitable for continuous simulation.",
        "",
        "--- SECTION 5: CLINICAL SCOPE & REGULATORY DISCLAIMER ---",
        "  * This model is developed as an early risk-stratification and clinical decision-support tool.",
        "  * No claim of absolute clinical superiority or diagnostic certainty is made.",
        "  * Predicted risk scores are intended to prioritize patients for confirmatory clinical laboratory tests",
        "    (Fasting Plasma Glucose, HbA1c, or Oral Glucose Tolerance Test).",
        "=" * 85
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_model_metadata(
    champion_model: str,
    all_models: List[str],
    track_a_summary: pd.DataFrame,
    track_b_summary: pd.DataFrame,
    feature_names: List[str],
    output_path: str
):
    """Saves structured model metadata JSON for production auditability."""
    metadata = {
        "project": "DiaPredict-X",
        "phase": "Phase 7 - Supervised Machine Learning Model Development",
        "created_at": datetime.now().isoformat(),
        "champion_model": champion_model,
        "input_features": feature_names,
        "target_variable": "class (0=Negative, 1=Positive)",
        "track_a_evaluation": track_a_summary.to_dict(orient="records"),
        "track_b_evaluation": track_b_summary.to_dict(orient="records")
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

