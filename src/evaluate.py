"""
DiaPredict-X: Model Evaluation Framework
Module: src/evaluate.py

Provides:
- Comprehensive 9-metric classification evaluation.
- Out-of-fold prediction aggregation.
- Static and interactive visualizations:
  - Model comparison bar charts.
  - Out-of-fold confusion matrices for all algorithms.
  - Comparative ROC curves.
  - Comparative Precision-Recall curves.
  - Diagnostic metric comparison plots (Recall, Precision, Balanced Accuracy).
  - Reliability / Calibration curves with Brier scores.
"""

import os
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    px = None
    go = None
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve

# Styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10

MODEL_COLORS = {
    "Logistic Regression": "#3498db",
    "Random Forest": "#2ecc71",
    "XGBoost": "#e67e22",
    "SVM (RBF)": "#9b59b6",
    "K-Nearest Neighbors": "#1abc9c"
}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, float]:
    """
    Computes all 9 required evaluation metrics for binary classification.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    # Confusion matrix elements
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4)
    }


def aggregate_cv_metrics(fold_metrics_list: List[Dict[str, float]]) -> Dict[str, Any]:
    """
    Calculates mean and standard deviation across cross-validation folds.
    """
    df_folds = pd.DataFrame(fold_metrics_list)
    summary = {}
    for col in df_folds.columns:
        summary[f"{col}_mean"] = round(float(df_folds[col].mean()), 4)
        summary[f"{col}_std"] = round(float(df_folds[col].std()), 4)
    return summary


# -----------------------------------------------------------------------------
# Visualizations
# -----------------------------------------------------------------------------
def plot_model_comparison(comparison_df: pd.DataFrame, output_dir: str):
    """Generates comparison bar charts across key performance metrics."""
    metrics_to_plot = [
        ("roc_auc_mean", "ROC-AUC"),
        ("pr_auc_mean", "PR-AUC"),
        ("recall_mean", "Recall (Sensitivity)"),
        ("balanced_accuracy_mean", "Balanced Accuracy"),
        ("f1_mean", "F1-Score")
    ]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(20, 5), sharey=True)
    models = comparison_df["model_name"].tolist()

    for i, (m_col, m_title) in enumerate(metrics_to_plot):
        vals = comparison_df[m_col].values
        errs = comparison_df[m_col.replace("_mean", "_std")].values if m_col.replace("_mean", "_std") in comparison_df.columns else None
        colors = [MODEL_COLORS.get(m, "#7f8c8d") for m in models]

        bars = axes[i].bar(models, vals, yerr=errs, capsize=4, color=colors, edgecolor="black", alpha=0.85)
        axes[i].set_title(m_title, fontweight="bold", fontsize=11)
        axes[i].set_ylim(0.70, 1.02)
        axes[i].tick_params(axis="x", rotation=45)
        for bar in bars:
            h = bar.get_height()
            axes[i].annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h / 2),
                             ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    plt.suptitle("DiaPredict-X: Supervised Machine Learning Benchmark Across 5 Key Metrics",
                 fontweight="bold", fontsize=14, y=1.03)
    plt.tight_layout()
    png_path = os.path.join(output_dir, "01_model_comparison_barchart.png")
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(oof_dict: Dict[str, Dict[str, np.ndarray]], output_dir: str):
    """Plots out-of-fold confusion matrix for all 5 algorithms."""
    models = list(oof_dict.keys())
    fig, axes = plt.subplots(1, len(models), figsize=(22, 4))

    for idx, (m_name, oof_data) in enumerate(oof_dict.items()):
        cm = confusion_matrix(oof_data["y_true"], oof_data["y_pred"], labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                    annot_kws={"size": 13, "weight": "bold"}, square=True,
                    xticklabels=["Pred Neg (0)", "Pred Pos (1)"],
                    yticklabels=["True Neg (0)", "True Pos (1)"])
        axes[idx].set_title(f"{m_name}\n(N={len(oof_data['y_true'])})", fontweight="bold", fontsize=11)
        axes[idx].set_ylabel("Actual Diagnosis" if idx == 0 else "")

    plt.suptitle("Out-of-Fold Confusion Matrices (5-Fold Stratified Group CV)",
                 fontweight="bold", fontsize=13, y=1.05)
    plt.tight_layout()
    png_path = os.path.join(output_dir, "02_confusion_matrices.png")
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()


def plot_roc_curves(oof_dict: Dict[str, Dict[str, np.ndarray]], output_dir: str):
    """Plots overlaid ROC curves for all models."""
    plt.figure(figsize=(9, 7))

    for m_name, oof_data in oof_dict.items():
        fpr, tpr, _ = roc_curve(oof_data["y_true"], oof_data["y_prob"])
        auc_val = roc_auc_score(oof_data["y_true"], oof_data["y_prob"])
        plt.plot(fpr, tpr, label=f"{m_name} (OOF AUC = {auc_val:.4f})",
                 color=MODEL_COLORS.get(m_name, "#7f8c8d"), linewidth=2)

    plt.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Random Chance (AUC = 0.50)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11, fontweight="bold")
    plt.title("Comparative Receiver Operating Characteristic (ROC) Curves", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    png_path = os.path.join(output_dir, "03_roc_curves.png")
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()

    # Plotly interactive ROC
    fig_plotly = go.Figure()
    for m_name, oof_data in oof_dict.items():
        fpr, tpr, _ = roc_curve(oof_data["y_true"], oof_data["y_prob"])
        auc_val = roc_auc_score(oof_data["y_true"], oof_data["y_prob"])
        fig_plotly.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"{m_name} (AUC={auc_val:.4f})",
            line=dict(color=MODEL_COLORS.get(m_name, "#7f8c8d"), width=2)
        ))
    fig_plotly.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="grey")))
    fig_plotly.update_layout(title="Interactive ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    fig_plotly.write_html(os.path.join(output_dir, "03_roc_curves.html"))


def plot_pr_curves(oof_dict: Dict[str, Dict[str, np.ndarray]], output_dir: str):
    """Plots overlaid Precision-Recall curves."""
    plt.figure(figsize=(9, 7))
    sample_y = list(oof_dict.values())[0]["y_true"]
    baseline_rate = float(np.mean(sample_y))

    for m_name, oof_data in oof_dict.items():
        prec, rec, _ = precision_recall_curve(oof_data["y_true"], oof_data["y_prob"])
        ap_val = average_precision_score(oof_data["y_true"], oof_data["y_prob"])
        plt.plot(rec, prec, label=f"{m_name} (PR-AUC = {ap_val:.4f})",
                 color=MODEL_COLORS.get(m_name, "#7f8c8d"), linewidth=2)

    plt.axhline(baseline_rate, color="grey", linestyle="--", label=f"Baseline Prevalence ({baseline_rate*100:.1f}%)")
    plt.xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11, fontweight="bold")
    plt.title("Comparative Precision-Recall (PR) Curves", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left", frameon=True, fontsize=10)
    plt.xlim(-0.02, 1.02)
    plt.ylim(0.40, 1.02)
    plt.tight_layout()
    png_path = os.path.join(output_dir, "04_pr_curves.png")
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()

    # Plotly interactive PR
    fig_plotly = go.Figure()
    for m_name, oof_data in oof_dict.items():
        prec, rec, _ = precision_recall_curve(oof_data["y_true"], oof_data["y_prob"])
        ap_val = average_precision_score(oof_data["y_true"], oof_data["y_prob"])
        fig_plotly.add_trace(go.Scatter(
            x=rec, y=prec, mode="lines",
            name=f"{m_name} (PR-AUC={ap_val:.4f})",
            line=dict(color=MODEL_COLORS.get(m_name, "#7f8c8d"), width=2)
        ))
    fig_plotly.update_layout(title="Interactive Precision-Recall Curves", xaxis_title="Recall", yaxis_title="Precision")
    fig_plotly.write_html(os.path.join(output_dir, "04_pr_curves.html"))


def plot_metric_distributions(comparison_df: pd.DataFrame, output_dir: str):
    """Plots detailed comparative bar chart of Recall, Precision, and Balanced Accuracy."""
    plt.figure(figsize=(12, 6))
    models = comparison_df["model_name"].tolist()
    x = np.arange(len(models))
    width = 0.25

    plt.bar(x - width, comparison_df["recall_mean"], width=width, label="Recall (Sensitivity)",
            color="#e74c3c", edgecolor="black", alpha=0.85)
    plt.bar(x, comparison_df["precision_mean"], width=width, label="Precision (PPV)",
            color="#3498db", edgecolor="black", alpha=0.85)
    plt.bar(x + width, comparison_df["balanced_accuracy_mean"], width=width, label="Balanced Accuracy",
            color="#2ecc71", edgecolor="black", alpha=0.85)

    plt.xticks(x, models, fontsize=10, fontweight="bold")
    plt.ylabel("Score", fontsize=11, fontweight="bold")
    plt.ylim(0.70, 1.05)
    plt.title("Clinical Screening Triad: Recall vs. Precision vs. Balanced Accuracy", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    png_path = os.path.join(output_dir, "05_clinical_metric_comparison.png")
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()


def plot_calibration_curves(oof_dict: Dict[str, Dict[str, np.ndarray]], output_dir: str):
    """Plots reliability curves showing probability calibration and Brier score."""
    plt.figure(figsize=(9, 7))
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect Calibration")

    for m_name, oof_data in oof_dict.items():
        prob_true, prob_pred = calibration_curve(oof_data["y_true"], oof_data["y_prob"], n_bins=10)
        brier = brier_score_loss(oof_data["y_true"], oof_data["y_prob"])
        plt.plot(prob_pred, prob_true, marker="o", linewidth=2,
                 label=f"{m_name} (Brier: {brier:.4f})",
                 color=MODEL_COLORS.get(m_name, "#7f8c8d"))

    plt.xlabel("Mean Predicted Risk Probability", fontsize=11, fontweight="bold")
    plt.ylabel("Empirical Fraction of Positives", fontsize=11, fontweight="bold")
    plt.title("Probability Calibration Curves (Reliability Diagram)", fontsize=13, fontweight="bold")
    plt.legend(loc="upper left", frameon=True)
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    png_path = os.path.join(output_dir, "06_calibration_curves.png")
    plt.savefig(png_path, bbox_inches="tight")
    plt.close()

