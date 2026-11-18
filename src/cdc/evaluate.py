"""
DiaPredict-X: CDC Model Evaluation and Visualization Framework
Module: src/cdc/evaluate.py

Calculates comprehensive classification metrics:
- Accuracy, Precision, Recall (Class 1 / Sensitivity), Specificity (Class 0 Recall),
  F1-Score, Balanced Accuracy, ROC-AUC, PR-AUC, Brier Score, and Confusion Matrix.
Generates publication-quality visualizations:
- Model comparison bar chart
- Side-by-side Confusion matrices
- Consolidated ROC curves
- Consolidated Precision-Recall curves
- Reliability / Calibration curves
- Feature importance visualization
- Class imbalance strategy comparison chart
"""

import os
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve


# Clinical Blue & White Palette Styling
PRIMARY_BLUE = "#1e3a8a"
SECONDARY_BLUE = "#0284c7"
ACCENT_CYAN = "#06b6d4"
NEUTRAL_DARK = "#1e293b"
NEUTRAL_LIGHT = "#f8fafc"
BORDER_COLOR = "#cbd5e1"
SUCCESS_GREEN = "#10b981"
WARNING_AMBER = "#f59e0b"
DANGER_RED = "#ef4444"

PALETTE = ["#1e3a8a", "#0284c7", "#0d9488", "#f59e0b", "#6366f1", "#ec4899"]


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Computes all 10 required evaluation metrics for binary classification.
    Target 1: Prediabetes/Diabetes (Minority Class).
    Target 0: No Diabetes (Majority Class).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Confusion matrix elements: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1-score": f1,
        "Balanced_Accuracy": bal_acc,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        try:
            metrics["ROC-AUC"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["ROC-AUC"] = 0.5
        try:
            metrics["PR-AUC"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            metrics["PR-AUC"] = float(np.mean(y_true))
        try:
            metrics["Brier_Score"] = float(brier_score_loss(y_true, y_prob))
        except Exception:
            metrics["Brier_Score"] = 1.0
    else:
        metrics["ROC-AUC"] = np.nan
        metrics["PR-AUC"] = np.nan
        metrics["Brier_Score"] = np.nan

    return metrics


def plot_model_comparison(
    metrics_df: pd.DataFrame,
    save_path: str,
    selected_metrics: Optional[List[str]] = None
) -> None:
    """
    Generates a grouped horizontal or vertical bar chart comparing candidate models.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if selected_metrics is None:
        selected_metrics = ["Recall", "Precision", "F1-score", "Balanced_Accuracy", "ROC-AUC", "PR-AUC"]

    plot_df = metrics_df[["Model"] + [m for m in selected_metrics if m in metrics_df.columns]].copy()
    plot_df_melted = pd.melt(plot_df, id_vars=["Model"], var_name="Metric", value_name="Score")

    plt.figure(figsize=(14, 7), dpi=300)
    sns.set_theme(style="whitegrid")

    ax = sns.barplot(
        data=plot_df_melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette="Blues_r"
    )

    plt.title("DiaPredict-X (CDC): Algorithm Performance Comparison across Clinical & Statistical Metrics", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Evaluation Metric", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylabel("Score (0.0 - 1.0)", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylim(0.0, 1.05)
    plt.legend(title="Algorithm", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(
    cm_dict: Dict[str, np.ndarray],
    save_path: str
) -> None:
    """
    Renders confusion matrix heatmaps in a 2x3 grid for the 6 candidate models.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    models = list(cm_dict.keys())
    n_models = len(models)
    cols = 3
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows), dpi=300)
    axes = axes.flatten()

    for idx, model_name in enumerate(models):
        cm = cm_dict[model_name]
        ax = axes[idx]
        # Calculate percentages
        cm_perc = cm.astype('float') / cm.sum() * 100

        # Annotations text: count and percentage
        annot = np.empty_like(cm).astype(str)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cm[i, j]:,}\n({cm_perc[i, j]:.1f}%)"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["No Diabetes (0)", "Prediabetes/Diabetes (1)"],
            yticklabels=["No Diabetes (0)", "Prediabetes/Diabetes (1)"],
            annot_kws={"fontsize": 11, "fontweight": "bold"}
        )
        ax.set_title(f"{model_name}", fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Label", fontsize=10, fontweight="semibold")
        ax.set_ylabel("True Label", fontsize=10, fontweight="semibold")

    # Hide unused subplots if any
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("DiaPredict-X (CDC): Confusion Matrices across Candidate Algorithms", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_roc_curves(
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: str
) -> None:
    """
    Plots consolidated ROC Curves for all algorithms.
    roc_data: dict of model_name -> (fpr, tpr, roc_auc)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 8), dpi=300)
    sns.set_theme(style="whitegrid")

    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), PALETTE * 2):
        plt.plot(fpr, tpr, lw=2.2, label=f"{name} (AUC = {auc_val:.4f})", color=color)

    plt.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Chance / Random Guess (AUC = 0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=12, fontweight="semibold", labelpad=10)
    plt.title("DiaPredict-X (CDC): Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight="bold", pad=15)
    plt.legend(loc="lower right", frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_precision_recall_curves(
    pr_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    baseline_prevalence: float,
    save_path: str
) -> None:
    """
    Plots consolidated Precision-Recall Curves for all algorithms.
    pr_data: dict of model_name -> (recall, precision, pr_auc)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 8), dpi=300)
    sns.set_theme(style="whitegrid")

    for (name, (rec, prec, pr_auc)), color in zip(pr_data.items(), PALETTE * 2):
        plt.plot(rec, prec, lw=2.2, label=f"{name} (PR-AUC = {pr_auc:.4f})", color=color)

    plt.axhline(y=baseline_prevalence, color="#94a3b8", lw=1.5, linestyle="--",
                label=f"Baseline Prevalence ({baseline_prevalence * 100:.1f}%)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall (Sensitivity for Prediabetes/Diabetes)", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=12, fontweight="semibold", labelpad=10)
    plt.title("DiaPredict-X (CDC): Precision-Recall (PR) Curves on Imbalanced Cohort", fontsize=14, fontweight="bold", pad=15)
    plt.legend(loc="upper right", frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_calibration_curves(
    calib_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: str
) -> None:
    """
    Plots Reliability / Calibration Curves (Predicted vs Observed probabilities).
    calib_data: dict of model_name -> (prob_true, prob_pred, brier_score)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 8), dpi=300)
    sns.set_theme(style="whitegrid")

    plt.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Perfect Calibration")

    for (name, (prob_true, prob_pred, brier)), color in zip(calib_data.items(), PALETTE * 2):
        plt.plot(prob_pred, prob_true, marker="o", lw=2, markersize=5, label=f"{name} (Brier = {brier:.4f})", color=color)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel("Mean Predicted Probability", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylabel("Fraction of Positives (Empirical Risk)", fontsize=12, fontweight="semibold", labelpad=10)
    plt.title("DiaPredict-X (CDC): Probability Calibration (Reliability Diagram)", fontsize=14, fontweight="bold", pad=15)
    plt.legend(loc="lower right", frameon=True, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_feature_importance(
    importance_dict: Dict[str, Dict[str, float]],
    save_path: str,
    top_n: int = 15
) -> None:
    """
    Visualizes feature importance rankings from tree-based and linear models.
    importance_dict: dict of model_name -> {feature_name: importance_value}
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n_models = len(importance_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 8), dpi=300)
    if n_models == 1:
        axes = [axes]

    for ax, (model_name, feat_map) in zip(axes, importance_dict.items()):
        sorted_feats = sorted(feat_map.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
        names = [x[0] for x in sorted_feats][::-1]
        values = [x[1] for x in sorted_feats][::-1]

        colors = [SECONDARY_BLUE if v >= 0 else DANGER_RED for v in values]
        ax.barh(names, values, color=colors, edgecolor=BORDER_COLOR)
        ax.set_title(f"{model_name} Top Features", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Relative Importance / Weight", fontsize=10, fontweight="semibold")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("DiaPredict-X (CDC): Top Predictive Health Indicators", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_imbalance_comparison(
    imbalance_df: pd.DataFrame,
    save_path: str
) -> None:
    """
    Plots the comparative performance of class imbalance strategies.
    imbalance_df has columns: ['Strategy', 'Model', 'Recall', 'Precision', 'F1-score', 'ROC-AUC', 'PR-AUC', 'Balanced_Accuracy']
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(12, 7), dpi=300)
    sns.set_theme(style="whitegrid")

    metrics_to_plot = ["Recall", "Precision", "F1-score", "PR-AUC", "Balanced_Accuracy"]
    melted = pd.melt(
        imbalance_df,
        id_vars=["Strategy"],
        value_vars=[m for m in metrics_to_plot if m in imbalance_df.columns],
        var_name="Metric",
        value_name="Score"
    )

    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Strategy",
        palette="Blues"
    )

    plt.title("DiaPredict-X (CDC): Class Imbalance Mitigation Strategy Comparison", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Clinical & Statistical Metric", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylabel("Score", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylim(0.0, 1.05)
    plt.legend(title="Imbalance Strategy", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

