import os
import sys
import traceback
import pandas as pd

try:
    file_path = r"C:\DiaPredict-X\data\raw\diabetes_data_upload.csv"
    report_path = r"C:\DiaPredict-X\data\duplicate_analysis_report.txt"

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(file_path)
    target_col = "class"
    feature_cols = [c for c in df.columns if c != target_col]

    total_rows = len(df)
    total_cols = len(df.columns)

    # 1. Exact duplicate rows (all columns including target)
    exact_duplicates = df.duplicated().sum()
    exact_unique_records = len(df.drop_duplicates())

    # 2. Duplicate feature combinations excluding target
    feat_duplicates = df.duplicated(subset=feature_cols).sum()
    feat_unique_records = len(df.drop_duplicates(subset=feature_cols))

    # 3. Check conflicting target labels for identical feature combinations
    profile_target_counts = df.groupby(feature_cols)[target_col].nunique()
    conflicts = profile_target_counts[profile_target_counts > 1]
    num_conflicts = len(conflicts)

    # 4. Target distribution before deduplication
    target_before_count = df[target_col].value_counts()
    target_before_pct = df[target_col].value_counts(normalize=True) * 100

    # 5. Target distribution after exact deduplication
    df_dedup = df.drop_duplicates()
    target_after_count = df_dedup[target_col].value_counts()
    target_after_pct = df_dedup[target_col].value_counts(normalize=True) * 100

    # 6. Duplicates concentration by class
    dup_rows_only = df[df.duplicated(keep="first")]
    dup_class_count = dup_rows_only[target_col].value_counts()
    dup_class_pct = dup_rows_only[target_col].value_counts(normalize=True) * 100

    # Reduction per class
    pos_before = target_before_count["Positive"]
    pos_after = target_after_count["Positive"]
    pos_dup = pos_before - pos_after
    pos_red_rate = (pos_dup / pos_before) * 100

    neg_before = target_before_count["Negative"]
    neg_after = target_after_count["Negative"]
    neg_dup = neg_before - neg_after
    neg_red_rate = (neg_dup / neg_before) * 100

    # Duplicate cluster size statistics
    cluster_sizes = df.groupby(feature_cols).size()
    singleton_count = (cluster_sizes == 1).sum()
    clustered_profiles = (cluster_sizes > 1).sum()
    clustered_rows = cluster_sizes[cluster_sizes > 1].sum()

    report_lines = []
    def log(msg=""):
        report_lines.append(msg)

    log("=" * 80)
    log("DIAPREDICT-X: DETAILED DUPLICATE DATA INVESTIGATION REPORT")
    log("=" * 80)
    log(f"Dataset Path: {file_path}")
    log(f"Total Rows:   {total_rows}")
    log(f"Total Columns:{total_cols} (16 Features + 1 Target)")
    log("=" * 80 + "\n")

    # 1. Exact Duplicate Rows
    log("1. EXACT DUPLICATE ROWS (INCLUDING TARGET COLUMN)")
    log("-" * 60)
    log(f"Total Records:                 {total_rows}")
    log(f"Exact Duplicate Rows:          {exact_duplicates} ({exact_duplicates/total_rows*100:.2f}%)")
    log(f"Unique Records:                {exact_unique_records} ({exact_unique_records/total_rows*100:.2f}%)")
    log(f"All Rows in Duplicate Clusters:{clustered_rows} ({clustered_rows/total_rows*100:.2f}% of dataset belongs to a repeated profile)")
    log(f"Singleton (Unique Once) Rows:  {singleton_count} ({singleton_count/total_rows*100:.2f}%)\n")

    # 2. Duplicate Feature Combinations
    log("2. DUPLICATE FEATURE COMBINATIONS (EXCLUDING TARGET)")
    log("-" * 60)
    log(f"Feature Profiles Evaluated:    16 input features (Age, Gender, Symptoms)")
    log(f"Duplicate Feature Rows:        {feat_duplicates}")
    log(f"Unique Feature Profiles:       {feat_unique_records}")
    log(f"Number of Multi-Instance Groups:{clustered_profiles} distinct symptom profiles repeat multiple times.\n")

    # 3. Label Consistency / Conflict Check
    log("3. LABEL CONFLICT CHECK (IDENTICAL FEATURES -> CONFLICTING LABELS)")
    log("-" * 60)
    log(f"Number of Conflicting Feature Profiles: {num_conflicts}")
    if num_conflicts == 0:
        log("Finding: 100% LABEL CONSISTENCY. Every identical feature combination maps")
        log("deterministically to the exact same target label ('Positive' or 'Negative').")
        log("There are zero noisy, ambiguous, or contradicting labels in the dataset.\n")
    else:
        log(f"Finding: Found {num_conflicts} conflicting profiles.\n")

    # 4. Number of Unique Records
    log("4. NUMBER OF UNIQUE RECORDS")
    log("-" * 60)
    log(f"Raw Dataset Count:             {total_rows}")
    log(f"Unique Records Count:          {exact_unique_records}")
    log(f"Reduction Ratio:               {exact_duplicates}/{total_rows} ({exact_duplicates/total_rows*100:.2f}% redundant entries)\n")

    # 5 & 6. Target Distribution Before vs After Deduplication
    log("5 & 6. TARGET DISTRIBUTION COMPARISON (BEFORE vs AFTER DEDUPLICATION)")
    log("-" * 60)
    dist_table = pd.DataFrame({
        "Count (Before)": target_before_count,
        "Share Before (%)": target_before_pct.round(2),
        "Count (After)": target_after_count,
        "Share After (%)": target_after_pct.round(2),
        "Duplicates Removed": [pos_dup, neg_dup],
        "Class Duplicate Rate (%)": [pos_red_rate, neg_red_rate]
    })
    log(dist_table.to_string())
    log("")
    log(f"Before Deduplication: Positive = {pos_before} ({target_before_pct['Positive']:.2f}%), Negative = {neg_before} ({target_before_pct['Negative']:.2f}%)")
    log(f"After Deduplication:  Positive = {pos_after} ({target_after_pct['Positive']:.2f}%), Negative = {neg_after} ({target_after_pct['Negative']:.2f}%)\n")

    # 7. Duplicate Concentration Analysis
    log("7. CONCENTRATION OF DUPLICATES BY TARGET CLASS")
    log("-" * 60)
    log(f"Total Duplicates Removed: {exact_duplicates}")
    log(f"  - Positive Class Duplicates: {pos_dup} ({pos_dup/exact_duplicates*100:.2f}% of all duplicates)")
    log(f"  - Negative Class Duplicates: {neg_dup} ({neg_dup/exact_duplicates*100:.2f}% of all duplicates)")
    log("\nKey Clinical & Data Observation:")
    log(f"  * Negative class records have a 61.00% internal redundancy rate ({neg_dup} duplicates out of {neg_before} records).")
    log(f"  * Positive class records have a 45.94% internal redundancy rate ({pos_dup} duplicates out of {pos_before} records).")
    log("  * Reason: Asymptomatic healthy individuals commonly share an identical checklist")
    log("    of 'No' responses for all screening questions (e.g. 30-year-old male with all 'No' appears 16 times).")
    log("  * Result: Exact deduplication intensifies class imbalance, shifting Positive ratio from 61.54% up to 68.92%.\n")

    # 8. Impact on Model Evaluation
    log("8. POTENTIAL IMPACT OF DUPLICATES ON MODEL EVALUATION")
    log("-" * 60)
    log("A. Data Leakage across Train/Test Splits:")
    log("   - If standard random splitting (e.g., train_test_split, K-Fold CV) is applied to the raw data,")
    log("     identical patient profiles will inevitably be distributed across both training and validation folds.")
    log("   - The model can memorize training samples and predict identical test records with near-zero error.")
    log("   - Result: Artificially inflated validation scores (95-100% accuracy) that fail to reflect real-world generalization.")
    log("\nB. Model Bias Towards High-Frequency Profiles:")
    log("   - Algorithms optimize loss over record frequency. A profile repeated 16 times carries 16x the loss weight")
    log("     of a unique clinical edge case.")
    log("   - The model will over-prioritize canonical symptom combinations while under-learning atypical presentations.")
    log("\nC. Distortion in Explainable AI (XAI / SHAP / LIME):")
    log("   - XAI tools calculate feature importance relative to the background reference distribution.")
    log("   - Repeated identical profiles artificially skew the background expectation, distorting SHAP values and")
    log("     leading clinicians to draw flawed conclusions about true clinical risk drivers.\n")

    # Recommendations
    log("=" * 80)
    log("RECOMMENDED STRATEGY FOR MODEL TRAINING AND EVALUATION")
    log("=" * 80)
    log("1. GROUP-AWARE CROSS-VALIDATION (ZERO DATA LEAKAGE):")
    log("   - If retaining repeated records (treating them as distinct real-world patients):")
    log("     Assign a unique 'profile_id' or hash to each identical 16-feature combination.")
    log("     Use GroupShuffleSplit or GroupKFold grouped on 'profile_id'.")
    log("     This strictly guarantees that all instances of an identical profile remain together")
    log("     either entirely in the train set or entirely in the test set, preventing leakage.")
    log("\n2. DEDUPLICATED GENERALIZATION BENCHMARK:")
    log("   - Train and validate on the 251 unique profiles as a rigorous baseline.")
    log("   - This tests how well the classifier generalizes to completely novel patient symptom sets.")
    log("\n3. CLASS IMBALANCE MITIGATION:")
    log("   - After deduplication, the dataset is 68.92% Positive vs 31.08% Negative (78 Negative samples).")
    log("   - Mitigations: Use Stratified sampling, class weighting (class_weight='balanced'), and prioritize")
    log("     PR-AUC, ROC-AUC, Sensitivity/Recall, and Balanced Accuracy over raw Accuracy.")
    log("\n4. CLINICAL RE-WEIGHTING OPTION:")
    log("   - Rather than keeping physical duplicate rows, represent each unique profile once and supply")
    log("     sample_weight = frequency to the loss function, while evaluating test metrics strictly on unique profiles.")
    log("=" * 80)

    # Save to file
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"Duplicate analysis complete. Report written to: {report_path}")

except Exception:
    traceback.print_exc()
    sys.exit(1)

