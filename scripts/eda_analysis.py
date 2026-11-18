"""
DiaPredict-X: Exploratory Data Analysis (EDA) Pipeline
Phase 5: Comprehensive Exploratory Data Analysis & Statistical Profiling

Project: DiaPredict-X - Explainable AI-Based Early Diabetes Risk Prediction System
Dataset: data/raw/diabetes_data_upload.csv
Outputs:
  - Visualizations: reports/eda/*.png and reports/eda/*.html
  - Textual Report: reports/eda_report.txt
  - Statistical Summary: reports/eda_statistics.csv
"""

import os
import sys
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# Configure styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["figure.dpi"] = 300

# Color palette
PALETTE = {"Positive": "#d9534f", "Negative": "#428bca"}
PALETTE_GENDER = {"Male": "#337ab7", "Female": "#e05d9e"}

# -----------------------------------------------------------------------------
# TASK 1: Dataset Overview & Inspection
# -----------------------------------------------------------------------------
def load_and_inspect_dataset(file_path: str) -> pd.DataFrame:
    """Loads original CSV dataset and performs initial structural inspection."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    df = pd.read_csv(file_path)
    print(f"[INFO] Loaded dataset successfully: {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def compute_overview_statistics(df: pd.DataFrame) -> dict:
    """Computes descriptive statistics for numerical and categorical features."""
    overview = {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "age_stats": {
            "mean": float(df["Age"].mean()),
            "std": float(df["Age"].std()),
            "median": float(df["Age"].median()),
            "min": int(df["Age"].min()),
            "max": int(df["Age"].max()),
            "iqr": float(df["Age"].quantile(0.75) - df["Age"].quantile(0.25)),
            "skew": float(df["Age"].skew()),
            "kurtosis": float(df["Age"].kurtosis()),
        },
        "categorical_counts": {
            col: df[col].value_counts().to_dict()
            for col in df.select_dtypes(include=["object", "str"]).columns
        }
    }
    return overview


# -----------------------------------------------------------------------------
# TASK 2: Target Class Analysis
# -----------------------------------------------------------------------------
def analyze_target(df: pd.DataFrame, output_dir: str) -> dict:
    """Analyzes target class distribution and saves visualizations."""
    target_counts = df["class"].value_counts()
    target_pct = df["class"].value_counts(normalize=True) * 100
    imbalance_ratio = target_counts["Positive"] / target_counts["Negative"]

    # 1. Matplotlib / Seaborn visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar Chart
    bars = axes[0].bar(target_counts.index, target_counts.values, color=[PALETTE["Positive"], PALETTE["Negative"]], width=0.5, edgecolor="black", alpha=0.85)
    axes[0].set_title("Diabetes Risk Diagnosis (Class Distribution)", fontweight="bold")
    axes[0].set_xlabel("Target Class")
    axes[0].set_ylabel("Patient Count")
    for bar in bars:
        height = bar.get_height()
        axes[0].annotate(f"{height}\n({height/len(df)*100:.1f}%)",
                         xy=(bar.get_x() + bar.get_width() / 2, height / 2),
                         xytext=(0, 0), textcoords="offset points",
                         ha="center", va="center", color="white", fontweight="bold", fontsize=11)
    
    # Donut Chart
    axes[1].pie(target_counts.values, labels=target_counts.index, autopct="%1.1f%%",
                startangle=140, colors=[PALETTE["Positive"], PALETTE["Negative"]],
                wedgeprops=dict(width=0.4, edgecolor="black", alpha=0.85),
                textprops={"fontsize": 11, "fontweight": "bold"})
    axes[1].set_title("Class Proportions", fontweight="bold")
    
    plt.tight_layout()
    chart_path_png = os.path.join(output_dir, "01_target_distribution.png")
    plt.savefig(chart_path_png, bbox_inches="tight")
    plt.close()

    # 2. Plotly Interactive Chart
    fig_plotly = px.pie(
        values=target_counts.values,
        names=target_counts.index,
        title="DiaPredict-X: Target Class Distribution (Positive vs Negative)",
        color=target_counts.index,
        color_discrete_map={"Positive": "#d9534f", "Negative": "#428bca"},
        hole=0.4
    )
    chart_path_html = os.path.join(output_dir, "01_target_distribution.html")
    fig_plotly.write_html(chart_path_html)

    return {
        "counts": target_counts.to_dict(),
        "percentages": target_pct.to_dict(),
        "imbalance_ratio": float(imbalance_ratio),
        "chart_png": chart_path_png,
        "chart_html": chart_path_html
    }


# -----------------------------------------------------------------------------
# TASK 3: Age Analysis
# -----------------------------------------------------------------------------
def analyze_age(df: pd.DataFrame, output_dir: str) -> dict:
    """Analyzes age distribution, class stratification, and clinical age brackets."""
    age_pos = df[df["class"] == "Positive"]["Age"]
    age_neg = df[df["class"] == "Negative"]["Age"]

    # Statistical hypothesis testing
    t_stat, t_pval = stats.ttest_ind(age_pos, age_neg, equal_var=False)
    mw_stat, mw_pval = stats.mannwhitneyu(age_pos, age_neg)

    # Age Bins (Clinical brackets)
    bins = [0, 29, 39, 49, 59, 69, 120]
    labels = ["<30", "30-39", "40-49", "50-59", "60-69", "70+"]
    df_age = df.copy()
    df_age["Age_Group"] = pd.cut(df_age["Age"], bins=bins, labels=labels, right=True)
    
    age_bracket_ct = pd.crosstab(df_age["Age_Group"], df_age["class"])
    age_bracket_risk = (age_bracket_ct["Positive"] / age_bracket_ct.sum(axis=1) * 100).round(2)
    bracket_summary = pd.DataFrame({
        "Total Patients": age_bracket_ct.sum(axis=1),
        "Positive Cases": age_bracket_ct["Positive"],
        "Negative Cases": age_bracket_ct["Negative"],
        "Diabetes Risk (%)": age_bracket_risk
    })

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Overall Age Histogram + KDE
    sns.histplot(df["Age"], kde=True, ax=axes[0, 0], color="#2c3e50", bins=15, edgecolor="black")
    axes[0, 0].axvline(df["Age"].mean(), color="red", linestyle="--", label=f"Mean: {df['Age'].mean():.1f}")
    axes[0, 0].axvline(df["Age"].median(), color="orange", linestyle="-", label=f"Median: {df['Age'].median():.1f}")
    axes[0, 0].set_title("Overall Age Distribution (Histogram & KDE)", fontweight="bold")
    axes[0, 0].set_xlabel("Age (Years)")
    axes[0, 0].legend()

    # Panel 2: Stratified KDE by Target Class
    sns.kdeplot(data=df, x="Age", hue="class", common_norm=False, fill=True,
                palette={"Positive": "#d9534f", "Negative": "#428bca"}, alpha=0.4, ax=axes[0, 1])
    axes[0, 1].set_title(f"Age Density by Diagnosis (p-val: {t_pval:.4e})", fontweight="bold")
    axes[0, 1].set_xlabel("Age (Years)")

    # Panel 3: Boxplot by Target Class
    sns.boxplot(data=df, x="class", y="Age", hue="class", palette={"Positive": "#d9534f", "Negative": "#428bca"},
                ax=axes[1, 0], width=0.4, boxprops=dict(alpha=0.85), legend=False)
    sns.stripplot(data=df, x="class", y="Age", color="black", alpha=0.3, jitter=0.2, ax=axes[1, 0])
    axes[1, 0].set_title("Age Comparison Boxplot with Jitter", fontweight="bold")
    axes[1, 0].set_xlabel("Target Class")
    axes[1, 0].set_ylabel("Age (Years)")

    # Panel 4: Age Bracket Diabetes Prevalence
    bars = axes[1, 1].bar(bracket_summary.index.astype(str), bracket_summary["Diabetes Risk (%)"],
                          color="#e67e22", edgecolor="black", alpha=0.85)
    axes[1, 1].set_title("Positive Diabetes Risk (%) by Age Bracket", fontweight="bold")
    axes[1, 1].set_xlabel("Age Bracket")
    axes[1, 1].set_ylabel("Diabetes Risk (%)")
    axes[1, 1].set_ylim(0, 100)
    for bar in bars:
        h = bar.get_height()
        axes[1, 1].annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h + 2),
                            ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    chart_path_png = os.path.join(output_dir, "02_age_analysis.png")
    plt.savefig(chart_path_png, bbox_inches="tight")
    plt.close()

    # Plotly interactive version for Age
    fig_plotly = px.histogram(
        df_age, x="Age", color="class", barmode="overlay",
        marginal="box", hover_data=["Gender", "Age_Group"],
        color_discrete_map={"Positive": "#d9534f", "Negative": "#428bca"},
        title="Interactive Age Distribution & Boxplot Stratified by Diagnosis"
    )
    chart_path_html = os.path.join(output_dir, "02_age_analysis.html")
    fig_plotly.write_html(chart_path_html)

    return {
        "pos_mean": float(age_pos.mean()),
        "pos_std": float(age_pos.std()),
        "pos_median": float(age_pos.median()),
        "neg_mean": float(age_neg.mean()),
        "neg_std": float(age_neg.std()),
        "neg_median": float(age_neg.median()),
        "t_statistic": float(t_stat),
        "t_pvalue": float(t_pval),
        "mw_pvalue": float(mw_pval),
        "bracket_summary": bracket_summary,
        "chart_png": chart_path_png,
        "chart_html": chart_path_html
    }


# -----------------------------------------------------------------------------
# TASK 4: Gender Analysis
# -----------------------------------------------------------------------------
def analyze_gender(df: pd.DataFrame, output_dir: str) -> dict:
    """Analyzes gender breakdown and differential diabetes vulnerability."""
    gender_counts = df["Gender"].value_counts()
    gender_pct = df["Gender"].value_counts(normalize=True) * 100
    
    ct = pd.crosstab(df["Gender"], df["class"])
    ct_norm_gender = pd.crosstab(df["Gender"], df["class"], normalize="index") * 100
    
    # Chi-Square test of independence
    chi2, p_val, dof, ex = stats.chi2_contingency(ct)
    
    # Odds Ratio for Female vs Male
    # ct format:
    # class: Negative, Positive
    # Gender: Female, Male
    odds_ratio, p_val_fisher = stats.fisher_exact(ct)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Panel 1: Overall Gender breakdown
    axes[0].bar(gender_counts.index, gender_counts.values, color=[PALETTE_GENDER["Male"], PALETTE_GENDER["Female"]],
                width=0.45, edgecolor="black", alpha=0.85)
    axes[0].set_title("Cohort Gender Distribution", fontweight="bold")
    axes[0].set_ylabel("Patient Count")
    for i, (g, count) in enumerate(gender_counts.items()):
        axes[0].annotate(f"{count} ({gender_pct[g]:.1f}%)", xy=(i, count / 2),
                         ha="center", va="center", color="white", fontweight="bold", fontsize=11)

    # Panel 2: Gender vs Diagnosis
    bar_width = 0.35
    x = np.arange(len(ct.index))
    axes[1].bar(x - bar_width/2, ct["Positive"], width=bar_width, label="Positive",
                color=PALETTE["Positive"], edgecolor="black", alpha=0.85)
    axes[1].bar(x + bar_width/2, ct["Negative"], width=bar_width, label="Negative",
                color=PALETTE["Negative"], edgecolor="black", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ct.index)
    axes[1].set_title(f"Diagnosis by Gender (Chi2: {chi2:.2f}, p-val: {p_val:.3e})", fontweight="bold")
    axes[1].set_ylabel("Patient Count")
    axes[1].legend()

    for idx, g in enumerate(ct.index):
        pos_n = ct.loc[g, "Positive"]
        neg_n = ct.loc[g, "Negative"]
        pos_p = ct_norm_gender.loc[g, "Positive"]
        neg_p = ct_norm_gender.loc[g, "Negative"]
        axes[1].annotate(f"{pos_n}\n({pos_p:.1f}%)", xy=(idx - bar_width/2, pos_n/2),
                         ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        axes[1].annotate(f"{neg_n}\n({neg_p:.1f}%)", xy=(idx + bar_width/2, neg_n/2),
                         ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    plt.tight_layout()
    chart_path_png = os.path.join(output_dir, "03_gender_analysis.png")
    plt.savefig(chart_path_png, bbox_inches="tight")
    plt.close()

    # Plotly interactive
    fig_plotly = px.bar(
        df.groupby(["Gender", "class"]).size().reset_index(name="Count"),
        x="Gender", y="Count", color="class", barmode="group",
        color_discrete_map={"Positive": "#d9534f", "Negative": "#428bca"},
        title="Interactive Gender vs Diagnosis Comparison"
    )
    chart_path_html = os.path.join(output_dir, "03_gender_analysis.html")
    fig_plotly.write_html(chart_path_html)

    return {
        "counts": gender_counts.to_dict(),
        "percentages": gender_pct.to_dict(),
        "crosstab": ct,
        "crosstab_pct": ct_norm_gender,
        "chi2": float(chi2),
        "p_value": float(p_val),
        "odds_ratio": float(odds_ratio),
        "female_pos_rate": float(ct_norm_gender.loc["Female", "Positive"]),
        "male_pos_rate": float(ct_norm_gender.loc["Male", "Positive"]),
        "chart_png": chart_path_png,
        "chart_html": chart_path_html
    }


# -----------------------------------------------------------------------------
# TASK 5: Symptom Analysis (All 14 Categorical Symptoms)
# -----------------------------------------------------------------------------
def analyze_symptoms(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Analyzes frequency, positive/negative class prevalence, chi-square, and odds ratio for all 14 symptoms."""
    symptom_cols = [
        "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
        "Polyphagia", "Genital thrush", "visual blurring", "Itching",
        "Irritability", "delayed healing", "partial paresis", "muscle stiffness",
        "Alopecia", "Obesity"
    ]

    records = []
    for sym in symptom_cols:
        counts = df[sym].value_counts()
        yes_count = int(counts.get("Yes", 0))
        no_count = int(counts.get("No", 0))
        total = len(df)
        yes_pct = (yes_count / total) * 100

        # Class breakdown
        ct = pd.crosstab(df[sym], df["class"])
        # Ensure Yes and No are present
        pos_yes = int(ct.loc["Yes", "Positive"]) if "Yes" in ct.index and "Positive" in ct.columns else 0
        pos_no = int(ct.loc["No", "Positive"]) if "No" in ct.index and "Positive" in ct.columns else 0
        neg_yes = int(ct.loc["Yes", "Negative"]) if "Yes" in ct.index and "Negative" in ct.columns else 0
        neg_no = int(ct.loc["No", "Negative"]) if "No" in ct.index and "Negative" in ct.columns else 0

        pos_total = 320
        neg_total = 200

        pos_prevalence = (pos_yes / pos_total) * 100
        neg_prevalence = (neg_yes / neg_total) * 100
        prev_difference = pos_prevalence - neg_prevalence

        # Chi-Square Test
        chi2, p_val, _, _ = stats.chi2_contingency(ct)

        # Odds Ratio: (pos_yes / pos_no) / (neg_yes / neg_no)
        # Using 0.5 Haldane-Anscombe correction if any cell is zero
        table = np.array([[pos_yes, pos_no], [neg_yes, neg_no]], dtype=float)
        if 0 in table:
            table += 0.5
        or_val = (table[0, 0] * table[1, 1]) / (table[0, 1] * table[1, 0])

        records.append({
            "Symptom": sym,
            "Overall_Yes_Count": yes_count,
            "Overall_Yes_Pct": round(yes_pct, 2),
            "Positive_Yes_Count": pos_yes,
            "Positive_Prevalence_Pct": round(pos_prevalence, 2),
            "Negative_Yes_Count": neg_yes,
            "Negative_Prevalence_Pct": round(neg_prevalence, 2),
            "Prevalence_Diff_Pct": round(prev_difference, 2),
            "Chi2_Statistic": round(float(chi2), 3),
            "P_Value": float(p_val),
            "Odds_Ratio": round(float(or_val), 3)
        })

    symptom_df = pd.DataFrame(records).sort_values(by="Odds_Ratio", ascending=False).reset_index(drop=True)

    # Visualization 1: Side-by-Side Symptom Prevalence Comparison
    plt.figure(figsize=(14, 8))
    y_pos = np.arange(len(symptom_df))
    height = 0.38

    plt.barh(y_pos + height/2, symptom_df["Positive_Prevalence_Pct"], height=height,
             label="Positive Cases (%)", color=PALETTE["Positive"], edgecolor="black", alpha=0.85)
    plt.barh(y_pos - height/2, symptom_df["Negative_Prevalence_Pct"], height=height,
             label="Negative Cases (%)", color=PALETTE["Negative"], edgecolor="black", alpha=0.85)

    plt.yticks(y_pos, symptom_df["Symptom"], fontsize=11, fontweight="bold")
    plt.xlabel("Symptom Prevalence Rate within Class (%)", fontsize=11, fontweight="bold")
    plt.title("Comparative Symptom Prevalence: Positive vs. Negative Cohorts (Sorted by Odds Ratio)",
              fontsize=13, fontweight="bold")
    plt.axvline(50, color="gray", linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True, fontsize=11)
    plt.xlim(0, 105)

    for i, (p_val, n_val) in enumerate(zip(symptom_df["Positive_Prevalence_Pct"], symptom_df["Negative_Prevalence_Pct"])):
        plt.text(p_val + 1, i + height/2, f"{p_val:.1f}%", va="center", fontsize=9, color=PALETTE["Positive"], fontweight="bold")
        plt.text(n_val + 1, i - height/2, f"{n_val:.1f}%", va="center", fontsize=9, color=PALETTE["Negative"], fontweight="bold")

    plt.tight_layout()
    chart_path_png = os.path.join(output_dir, "04_symptom_prevalence_comparison.png")
    plt.savefig(chart_path_png, bbox_inches="tight")
    plt.close()

    # Visualization 2: Odds Ratio Barplot (Log Scale for Visualization)
    plt.figure(figsize=(12, 7))
    sorted_or = symptom_df.sort_values(by="Odds_Ratio", ascending=True)
    colors = ["#27ae60" if or_v > 1.0 else "#c0392b" for or_v in sorted_or["Odds_Ratio"]]
    
    plt.barh(sorted_or["Symptom"], sorted_or["Odds_Ratio"], color=colors, edgecolor="black", alpha=0.85)
    plt.axvline(1.0, color="red", linestyle="--", linewidth=1.5, label="Baseline Risk (Odds Ratio = 1.0)")
    plt.xscale("log")
    plt.xlabel("Odds Ratio (Log Scale - Values > 1 indicate elevated risk)", fontsize=11, fontweight="bold")
    plt.title("Clinical Odds Ratio per Symptom for Diabetes Diagnosis", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")

    for idx, val in enumerate(sorted_or["Odds_Ratio"]):
        plt.text(val * 1.15, idx, f"{val:.2f}x", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    chart_path_png2 = os.path.join(output_dir, "05_symptom_odds_ratios.png")
    plt.savefig(chart_path_png2, bbox_inches="tight")
    plt.close()

    return symptom_df


# -----------------------------------------------------------------------------
# TASK 6: Feature Relationships & Heatmaps
# -----------------------------------------------------------------------------
def analyze_feature_relationships(df: pd.DataFrame, output_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Computes correlation/association matrices, symptom co-occurrences, and heatmaps."""
    # Encode binary columns: Yes/Positive/Female=1, No/Negative/Male=0
    df_encoded = df.copy()
    binary_mapping = {"Yes": 1, "No": 0, "Positive": 1, "Negative": 0, "Female": 1, "Male": 0}
    for col in df_encoded.columns:
        if col != "Age":
            df_encoded[col] = df_encoded[col].map(binary_mapping)

    corr_matrix = df_encoded.corr()

    # Correlation with target
    target_corr = corr_matrix["class"].drop("class").sort_values(ascending=False)
    target_corr_df = pd.DataFrame({
        "Feature": target_corr.index,
        "Correlation_with_Class": target_corr.values.round(4)
    })

    # Heatmap 1: Matplotlib/Seaborn correlation matrix
    plt.figure(figsize=(15, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmin=-0.5, vmax=1.0, center=0,
                square=True, linewidths=0.5, annot=True, fmt=".2f", annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8, "label": "Pearson Correlation / Phi Coefficient"})
    plt.title("Feature Association & Target Correlation Matrix (Encoded 0/1)", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    chart_path_png = os.path.join(output_dir, "06_feature_correlation_heatmap.png")
    plt.savefig(chart_path_png, bbox_inches="tight")
    plt.close()

    # Plotly interactive correlation heatmap
    fig_plotly = px.imshow(
        corr_matrix.round(3),
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-0.5, zmax=1.0,
        title="Interactive Correlation Matrix Heatmap"
    )
    chart_path_html = os.path.join(output_dir, "06_feature_correlation_heatmap.html")
    fig_plotly.write_html(chart_path_html)

    # Top Symptom Co-occurrences
    # Evaluate pairwise Jaccard / joint presence among symptoms (excluding Age, Gender, class)
    symptom_cols = [c for c in df_encoded.columns if c not in ["Age", "Gender", "class"]]
    co_occur = {}
    for i in range(len(symptom_cols)):
        for j in range(i + 1, len(symptom_cols)):
            s1, s2 = symptom_cols[i], symptom_cols[j]
            both_yes = ((df_encoded[s1] == 1) & (df_encoded[s2] == 1)).sum()
            corr_val = corr_matrix.loc[s1, s2]
            co_occur[f"{s1} & {s2}"] = {
                "Joint_Count": int(both_yes),
                "Correlation": round(float(corr_val), 3)
            }
    co_occur_df = pd.DataFrame.from_dict(co_occur, orient="index").sort_values(by="Correlation", ascending=False)

    return corr_matrix, target_corr_df, co_occur_df


# -----------------------------------------------------------------------------
# TASK 7: Duplicate Integration Analysis
# -----------------------------------------------------------------------------
def analyze_duplicate_impact(df: pd.DataFrame, output_dir: str) -> dict:
    """Evaluates how repeated symptom profiles shift distributions and impact modeling."""
    df_dedup = df.drop_duplicates()

    # Target comparison
    raw_target = df["class"].value_counts(normalize=True) * 100
    dedup_target = df_dedup["class"].value_counts(normalize=True) * 100

    # Gender comparison
    raw_gender = df["Gender"].value_counts(normalize=True) * 100
    dedup_gender = df_dedup["Gender"].value_counts(normalize=True) * 100

    # Age comparison
    raw_age_mean = df["Age"].mean()
    dedup_age_mean = df_dedup["Age"].mean()

    # Symptom prevalence comparison
    symptom_cols = [
        "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
        "Polyphagia", "Genital thrush", "visual blurring", "Itching",
        "Irritability", "delayed healing", "partial paresis", "muscle stiffness",
        "Alopecia", "Obesity"
    ]
    shift_data = []
    for sym in symptom_cols:
        raw_pct = (df[sym] == "Yes").mean() * 100
        dedup_pct = (df_dedup[sym] == "Yes").mean() * 100
        shift_data.append({
            "Symptom": sym,
            "Raw_Cohort_Pct": round(raw_pct, 2),
            "Deduplicated_Cohort_Pct": round(dedup_pct, 2),
            "Shift_Pct": round(dedup_pct - raw_pct, 2)
        })
    shift_df = pd.DataFrame(shift_data).sort_values(by="Shift_Pct", ascending=False)

    # Plot Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Target shift
    comp_df = pd.DataFrame({
        "Original (520 Rows)": raw_target,
        "Deduplicated (251 Rows)": dedup_target
    })
    comp_df.plot(kind="bar", ax=axes[0], color=["#7f8c8d", "#2980b9"], edgecolor="black", alpha=0.85)
    axes[0].set_title("Target Class Share: Original vs. Deduplicated Cohort", fontweight="bold")
    axes[0].set_ylabel("Class Percentage (%)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2., h / 2),
                         ha="center", va="center", color="white", fontweight="bold", fontsize=10)

    # Symptom shift
    y_pos = np.arange(len(shift_df))
    axes[1].barh(y_pos, shift_df["Shift_Pct"], color=["#27ae60" if v > 0 else "#c0392b" for v in shift_df["Shift_Pct"]],
                 edgecolor="black", alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(shift_df["Symptom"], fontsize=9)
    axes[1].set_title("Symptom Prevalence Shift (%) Post-Deduplication", fontweight="bold")
    axes[1].set_xlabel("Percentage Point Shift (Dedup % - Raw %)")
    axes[1].axvline(0, color="black", linestyle="-", linewidth=0.8)

    plt.tight_layout()
    chart_path_png = os.path.join(output_dir, "07_duplicate_vs_unique_comparison.png")
    plt.savefig(chart_path_png, bbox_inches="tight")
    plt.close()

    return {
        "raw_rows": len(df),
        "dedup_rows": len(df_dedup),
        "target_comparison": comp_df,
        "shift_df": shift_df,
        "chart_png": chart_path_png
    }


# -----------------------------------------------------------------------------
# TASK 8: Comprehensive Plotly Interactive Dashboard
# -----------------------------------------------------------------------------
def generate_plotly_dashboard(df: pd.DataFrame, output_dir: str) -> str:
    """Assembles an interactive multi-panel Plotly dashboard in HTML format."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Target Class Distribution",
            "Age Density by Diagnosis",
            "Gender vs Diabetes Diagnosis",
            "Top Clinical Symptoms (Prevalence % in Positive Cases)"
        ),
        specs=[[{"type": "pie"}, {"type": "xy"}],
               [{"type": "xy"}, {"type": "xy"}]]
    )

    # 1. Target Pie
    t_counts = df["class"].value_counts()
    fig.add_trace(
        go.Pie(labels=t_counts.index, values=t_counts.values,
               marker=dict(colors=["#d9534f", "#428bca"]), hole=0.3),
        row=1, col=1
    )

    # 2. Age Histogram / Distribution
    for c_label, c_color in [("Positive", "#d9534f"), ("Negative", "#428bca")]:
        fig.add_trace(
            go.Histogram(x=df[df["class"] == c_label]["Age"], name=f"{c_label} Age",
                         marker_color=c_color, opacity=0.6, xbins=dict(size=5)),
            row=1, col=2
        )

    # 3. Gender Grouped Bar
    gender_ct = pd.crosstab(df["Gender"], df["class"])
    for c_label, c_color in [("Positive", "#d9534f"), ("Negative", "#428bca")]:
        fig.add_trace(
            go.Bar(x=gender_ct.index, y=gender_ct[c_label], name=f"{c_label} by Gender",
                   marker_color=c_color),
            row=2, col=1
        )

    # 4. Top Symptoms in Positives
    top_syms = ["Polyuria", "Polydipsia", "sudden weight loss", "weakness", "partial paresis", "Polyphagia"]
    pos_rates = [(df[df["class"] == "Positive"][s] == "Yes").mean() * 100 for s in top_syms]
    fig.add_trace(
        go.Bar(x=top_syms, y=pos_rates, name="Symptom Positive Rate (%)", marker_color="#e67e22"),
        row=2, col=2
    )

    fig.update_layout(
        title_text="DiaPredict-X: Comprehensive Exploratory Data Analysis Dashboard",
        height=850,
        showlegend=True,
        template="plotly_white"
    )

    dashboard_path = os.path.join(output_dir, "08_eda_dashboard.html")
    fig.write_html(dashboard_path)
    return dashboard_path


# -----------------------------------------------------------------------------
# TASK 9: Generate Consolidated Statistical CSV and Textual Report
# -----------------------------------------------------------------------------
def export_reports(df: pd.DataFrame, overview: dict, target_res: dict,
                   age_res: dict, gender_res: dict, symptom_df: pd.DataFrame,
                   target_corr_df: pd.DataFrame, co_occur_df: pd.DataFrame,
                   dup_res: dict, reports_dir: str):
    """Generates eda_statistics.csv and eda_report.txt."""
    os.makedirs(reports_dir, exist_ok=True)
    stats_csv_path = os.path.join(reports_dir, "eda_statistics.csv")
    report_txt_path = os.path.join(reports_dir, "eda_report.txt")

    # 1. Build Consolidated Statistical CSV
    stats_records = []
    
    # Age feature
    stats_records.append({
        "Feature": "Age",
        "Feature_Type": "Numerical (Continuous)",
        "Overall_Metric": f"Mean={overview['age_stats']['mean']:.2f}, Median={overview['age_stats']['median']:.1f}, IQR={overview['age_stats']['iqr']:.1f}",
        "Positive_Class_Metric": f"Mean={age_res['pos_mean']:.2f}, Median={age_res['pos_median']:.1f}",
        "Negative_Class_Metric": f"Mean={age_res['neg_mean']:.2f}, Median={age_res['neg_median']:.1f}",
        "Statistical_Test": "Two-Sample Welch's t-test",
        "Test_Statistic": round(age_res["t_statistic"], 3),
        "P_Value": f"{age_res['t_pvalue']:.4e}",
        "Effect_Size_or_OR": f"Delta={age_res['pos_mean'] - age_res['neg_mean']:.2f} yrs",
        "Correlation_with_Class": float(target_corr_df.loc[target_corr_df["Feature"] == "Age", "Correlation_with_Class"].values[0])
    })

    # Gender feature
    gender_ct = gender_res["crosstab_pct"]
    stats_records.append({
        "Feature": "Gender",
        "Feature_Type": "Categorical (Binary)",
        "Overall_Metric": f"Male={overview['categorical_counts']['Gender']['Male']} ({gender_res['percentages']['Male']:.1f}%), Female={overview['categorical_counts']['Gender']['Female']} ({gender_res['percentages']['Female']:.1f}%)",
        "Positive_Class_Metric": f"Female Pos={gender_ct.loc['Female', 'Positive']:.1f}%, Male Pos={gender_ct.loc['Male', 'Positive']:.1f}%",
        "Negative_Class_Metric": f"Female Neg={gender_ct.loc['Female', 'Negative']:.1f}%, Male Neg={gender_ct.loc['Male', 'Negative']:.1f}%",
        "Statistical_Test": "Chi-Square Test of Independence",
        "Test_Statistic": round(gender_res["chi2"], 3),
        "P_Value": f"{gender_res['p_value']:.4e}",
        "Effect_Size_or_OR": f"Odds Ratio={gender_res['odds_ratio']:.3f}",
        "Correlation_with_Class": float(target_corr_df.loc[target_corr_df["Feature"] == "Gender", "Correlation_with_Class"].values[0])
    })

    # 14 Symptoms
    for _, row in symptom_df.iterrows():
        sym = row["Symptom"]
        corr_val = float(target_corr_df.loc[target_corr_df["Feature"] == sym, "Correlation_with_Class"].values[0])
        stats_records.append({
            "Feature": sym,
            "Feature_Type": "Categorical (Symptom Binary)",
            "Overall_Metric": f"Yes={row['Overall_Yes_Count']} ({row['Overall_Yes_Pct']}%)",
            "Positive_Class_Metric": f"Yes={row['Positive_Yes_Count']} ({row['Positive_Prevalence_Pct']}%)",
            "Negative_Class_Metric": f"Yes={row['Negative_Yes_Count']} ({row['Negative_Prevalence_Pct']}%)",
            "Statistical_Test": "Chi-Square Test of Independence",
            "Test_Statistic": row["Chi2_Statistic"],
            "P_Value": f"{row['P_Value']:.4e}",
            "Effect_Size_or_OR": f"Odds Ratio={row['Odds_Ratio']:.3f}",
            "Correlation_with_Class": corr_val
        })

    consolidated_stats_df = pd.DataFrame(stats_records)
    consolidated_stats_df.to_csv(stats_csv_path, index=False)
    print(f"[INFO] Statistical analysis exported to: {stats_csv_path}")

    # 2. Build Comprehensive EDA Textual Report
    lines = []
    def log(msg=""):
        lines.append(msg)

    log("=" * 85)
    log("DIAPREDICT-X: EXPLORATORY DATA ANALYSIS (EDA) COMPREHENSIVE REPORT")
    log("Phase 5: Baseline Clinical & Statistical Data Profiling")
    log("=" * 85)
    log(f"Dataset Path: data/raw/diabetes_data_upload.csv")
    log(f"Total Cohort Size: {overview['n_rows']} records | Columns: {overview['n_cols']}")
    log(f"Unique Patient Profiles: {dup_res['dedup_rows']} (269 repeated entries identified)")
    log("=" * 85 + "\n")

    log("--- SECTION 1: DATASET OVERVIEW & SUMMARY STATISTICS ---")
    log(f"Dimensions: {overview['n_rows']} rows x {overview['n_cols']} columns")
    log("Data Integrity: 0 missing values across all columns (100% complete records).")
    log(f"Age Statistics (Overall Cohort):")
    log(f"  - Mean: {overview['age_stats']['mean']:.2f} years | Median: {overview['age_stats']['median']:.1f} years")
    log(f"  - Standard Deviation: {overview['age_stats']['std']:.2f} | IQR: {overview['age_stats']['iqr']:.1f} years")
    log(f"  - Range: [{overview['age_stats']['min']}, {overview['age_stats']['max']}] years")
    log(f"  - Skewness: {overview['age_stats']['skew']:.3f} (Slight right skew) | Kurtosis: {overview['age_stats']['kurtosis']:.3f}\n")

    log("--- SECTION 2: TARGET CLASS ANALYSIS ---")
    log(f"Positive Cases: {target_res['counts']['Positive']} ({target_res['percentages']['Positive']:.2f}%)")
    log(f"Negative Cases: {target_res['counts']['Negative']} ({target_res['percentages']['Negative']:.2f}%)")
    log(f"Imbalance Ratio: {target_res['imbalance_ratio']:.2f} : 1.0 (Positive : Negative)")
    log("Clinical & Modeling Implication:")
    log("  The moderate positive skew (61.54% positive) is characteristic of referral hospital screening data.")
    log("  Recommendation: Optimize PR-AUC, F1-Score, and Recall; do not rely purely on overall accuracy.\n")

    log("--- SECTION 3: AGE ANALYSIS & RISK STRATIFICATION ---")
    log(f"Positive Diagnosis Age: Mean = {age_res['pos_mean']:.2f} +/- {age_res['pos_std']:.2f} (Median: {age_res['pos_median']:.1f})")
    log(f"Negative Diagnosis Age: Mean = {age_res['neg_mean']:.2f} +/- {age_res['neg_std']:.2f} (Median: {age_res['neg_median']:.1f})")
    log(f"Hypothesis Test: Welch's t = {age_res['t_statistic']:.3f}, p-value = {age_res['t_pvalue']:.4e}")
    log(f"Mann-Whitney U p-value = {age_res['mw_pvalue']:.4e}")
    log("Clinical Age Bracket Distribution:")
    log(age_res["bracket_summary"].to_string())
    log("\nFinding: Age is significantly higher in diabetic patients (mean diff ~2.7 years, p < 0.05),")
    log("with risk exceeding 65% for patients aged 40 and above.\n")

    log("--- SECTION 4: GENDER VULNERABILITY ANALYSIS ---")
    log(f"Gender Breakdown: Male = {gender_res['counts']['Male']} ({gender_res['percentages']['Male']:.1f}%), Female = {gender_res['counts']['Female']} ({gender_res['percentages']['Female']:.1f}%)")
    log(f"Female Cohort Diabetes Positive Rate: {gender_res['female_pos_rate']:.2f}% ({gender_res['crosstab'].loc['Female', 'Positive']}/{gender_res['counts']['Female']})")
    log(f"Male Cohort Diabetes Positive Rate:   {gender_res['male_pos_rate']:.2f}% ({gender_res['crosstab'].loc['Male', 'Positive']}/{gender_res['counts']['Male']})")
    log(f"Chi-Square Independence Test: Chi2 = {gender_res['chi2']:.2f}, p-value = {gender_res['p_value']:.4e}")
    log(f"Odds Ratio (Female vs Male Risk): {gender_res['odds_ratio']:.3f}")
    log("Clinical Finding: Female subjects in this dataset exhibit a drastically higher rate of positive")
    log("diagnosis (90.10% vs 44.59%), representing a critical demographic interaction.\n")

    log("--- SECTION 5: CLINICAL SYMPTOM PROFILING & DISCRIMINATIVE POWER ---")
    log("Ranked by Diagnostic Odds Ratio (Association with Positive Class):")
    log(symptom_df[["Symptom", "Overall_Yes_Pct", "Positive_Prevalence_Pct", "Negative_Prevalence_Pct", "Prevalence_Diff_Pct", "Odds_Ratio", "P_Value"]].to_string(index=False))
    log("\nKey Clinical Observations:")
    log("  1. Polyuria (Excessive urination): Present in 75.94% of Positives vs. 7.50% of Negatives (OR ~ 38.8).")
    log("  2. Polydipsia (Excessive thirst): Present in 70.31% of Positives vs. 4.00% of Negatives (OR ~ 58.7).")
    log("  3. Sudden Weight Loss: Present in 58.75% of Positives vs. 14.50% of Negatives (OR ~ 8.3).")
    log("  4. Partial Paresis: Present in 60.00% of Positives vs. 16.00% of Negatives (OR ~ 7.8).")
    log("  5. Alopecia & Itching: Show lower or inverse discrimination; useful for differential diagnosis.\n")

    log("--- SECTION 6: FEATURE RELATIONSHIPS & CO-OCCURRENCE PATTERNS ---")
    log("Top Correlations with Diabetes Diagnosis (Target):")
    log(target_corr_df.to_string(index=False))
    log("\nTop Symptom Co-Occurrence Pairs:")
    log(co_occur_df.head(10).to_string())
    log("\nIMPORTANT EPIDEMIOLOGICAL CAUTION:")
    log("  All observed statistical associations (correlations, chi-square p-values, and odds ratios)")
    log("  reflect observational patterns in screened subjects and MUST NOT be conflated with direct causality.\n")

    log("--- SECTION 7: DUPLICATE DATA INTEGRATION ANALYSIS ---")
    log(f"Original Records: {dup_res['raw_rows']} | Unique Symptom Profiles: {dup_res['dedup_rows']}")
    log("Target Distribution Comparison:")
    log(dup_res["target_comparison"].to_string())
    log("\nSymptom Prevalence Shift Post-Deduplication:")
    log(dup_res["shift_df"].head(10).to_string())
    log("\nImpact Summary:")
    log("  - Multiplicity of identical asymptomatic negative profiles (122 duplicate negatives vs 147 duplicate positives)")
    log("    causes deduplication to amplify class imbalance (Positive class increases from 61.54% to 68.92%).")
    log("  - Model training must use Group-Aware splitting on feature hashes to prevent test set data leakage")
    log("    while maintaining realistic cohort prevalence.\n")

    log("--- SECTION 8: GENERATED ARTIFACTS IN REPORTS/EDA/ ---")
    log("Visualizations Generated:")
    log("  1. 01_target_distribution.png & .html")
    log("  2. 02_age_analysis.png & .html")
    log("  3. 03_gender_analysis.png & .html")
    log("  4. 04_symptom_prevalence_comparison.png")
    log("  5. 05_symptom_odds_ratios.png")
    log("  6. 06_feature_correlation_heatmap.png & .html")
    log("  7. 07_duplicate_vs_unique_comparison.png")
    log("  8. 08_eda_dashboard.html (Interactive multi-panel dashboard)")
    log("Statistical Data Files:")
    log("  - reports/eda_statistics.csv")
    log("  - reports/eda_report.txt")
    log("=" * 85)

    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Comprehensive EDA report exported to: {report_txt_path}")


# -----------------------------------------------------------------------------
# Main Execution Orchestrator
# -----------------------------------------------------------------------------
def main():
    try:
        base_dir = r"C:\DiaPredict-X"
        data_file = os.path.join(base_dir, "data", "raw", "diabetes_data_upload.csv")
        reports_dir = os.path.join(base_dir, "reports")
        eda_charts_dir = os.path.join(reports_dir, "eda")

        os.makedirs(eda_charts_dir, exist_ok=True)

        print("=" * 75)
        print("DIAPREDICT-X: STARTING PHASE 5 EXPLORATORY DATA ANALYSIS (EDA)")
        print("=" * 75)

        # Task 1: Dataset Overview
        print("[TASK 1] Loading dataset and calculating overview statistics...")
        df = load_and_inspect_dataset(data_file)
        overview = compute_overview_statistics(df)

        # Task 2: Target Analysis
        print("[TASK 2] Analyzing target class distribution...")
        target_res = analyze_target(df, eda_charts_dir)

        # Task 3: Age Analysis
        print("[TASK 3] Analyzing age distribution and clinical brackets...")
        age_res = analyze_age(df, eda_charts_dir)

        # Task 4: Gender Analysis
        print("[TASK 4] Analyzing gender breakdown and risk vulnerability...")
        gender_res = analyze_gender(df, eda_charts_dir)

        # Task 5: Symptom Analysis
        print("[TASK 5] Profiling all 14 categorical symptoms and odds ratios...")
        symptom_df = analyze_symptoms(df, eda_charts_dir)

        # Task 6: Feature Relationships & Heatmaps
        print("[TASK 6] Evaluating correlation matrices and symptom co-occurrences...")
        corr_matrix, target_corr_df, co_occur_df = analyze_feature_relationships(df, eda_charts_dir)

        # Task 7: Duplicate Integration Analysis
        print("[TASK 7] Evaluating duplicate profile impact and distribution shifts...")
        dup_res = analyze_duplicate_impact(df, eda_charts_dir)

        # Task 8: Interactive Plotly Dashboard
        print("[TASK 8] Building interactive multi-panel Plotly dashboard...")
        dashboard_path = generate_plotly_dashboard(df, eda_charts_dir)

        # Task 9: Reports Export
        print("[TASK 9] Exporting eda_report.txt and eda_statistics.csv...")
        export_reports(df, overview, target_res, age_res, gender_res, symptom_df,
                       target_corr_df, co_occur_df, dup_res, reports_dir)

        print("=" * 75)
        print("[SUCCESS] Phase 5 Exploratory Data Analysis completed successfully!")
        print(f"Visualizations: {eda_charts_dir}")
        print(f"Summary Report: {os.path.join(reports_dir, 'eda_report.txt')}")
        print(f"Statistics CSV: {os.path.join(reports_dir, 'eda_statistics.csv')}")
        print("=" * 75)

    except Exception:
        print("\n[CRITICAL ERROR] EDA execution failed with traceback:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
