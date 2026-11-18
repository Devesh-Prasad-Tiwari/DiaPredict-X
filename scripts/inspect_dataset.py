import os
import sys
import traceback

try:
    import pandas as pd

    file_path = r"C:\DiaPredict-X\data\raw\diabetes_data_upload.csv"
    report_path = r"C:\DiaPredict-X\data\dataset_report.txt"

    print("=" * 70)
    print("DiaPredict-X: Dataset Inspection and Validation")
    print("=" * 70)

    # Verification: Check file existence
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")
    print(f"[VERIFIED] Dataset file exists at: {file_path}\n")

    # Load dataset using pandas read_csv
    df = pd.read_csv(file_path)

    # Configure pandas display settings for clean output
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    report_lines = []
    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log("=" * 70)
    log("DIAPREDICT-X: DATASET INSPECTION & VALIDATION REPORT")
    log("=" * 70)
    log(f"Dataset File Path: {file_path}\n")

    # 1. Dataset shape
    log("--- 1. DATASET SHAPE ---")
    log(f"Rows:    {df.shape[0]}")
    log(f"Columns: {df.shape[1]}")
    log(f"Shape:   {df.shape}\n")

    # 2. All column names
    log("--- 2. ALL COLUMN NAMES ---")
    for idx, col in enumerate(df.columns, start=1):
        log(f"  {idx:2d}. {col}")
    log("")

    # 3. First 10 rows
    log("--- 3. FIRST 10 ROWS ---")
    log(df.head(10).to_string())
    log("")

    # 4. Data types
    log("--- 4. DATA TYPES ---")
    log(df.dtypes.to_string())
    log("")

    # 5. Missing values
    log("--- 5. MISSING VALUES CHECK ---")
    missing_series = df.isnull().sum()
    total_missing = missing_series.sum()
    log(missing_series.to_string())
    log(f"\nTotal Missing Values across all columns: {total_missing}\n")

    # 6. Duplicate records
    log("--- 6. DUPLICATE RECORDS CHECK ---")
    duplicate_count = df.duplicated().sum()
    log(f"Number of Duplicate Records: {duplicate_count}")
    log(f"Percentage of Duplicate Records: {(duplicate_count / len(df)) * 100:.2f}%\n")

    # 7. Identify the target column
    log("--- 7. TARGET COLUMN IDENTIFICATION ---")
    target_col = "class"
    log(f"Target Column: '{target_col}'")
    log(f"Description: Diabetes diagnostic outcome ('Positive' / 'Negative')\n")

    # 8. Count the input features
    log("--- 8. INPUT FEATURES COUNT ---")
    feature_cols = [col for col in df.columns if col != target_col]
    log(f"Total Input Features: {len(feature_cols)}")
    log("Feature List:")
    for idx, feat in enumerate(feature_cols, start=1):
        log(f"  {idx:2d}. {feat} (dtype: {df[feat].dtype})")
    log("")

    # 9. Distribution of Positive and Negative classes
    log("--- 9. CLASS DISTRIBUTION (TARGET: 'class') ---")
    val_counts = df[target_col].value_counts()
    val_percs = df[target_col].value_counts(normalize=True) * 100
    dist_df = pd.DataFrame({
        "Count": val_counts,
        "Percentage (%)": val_percs.round(2)
    })
    log(dist_df.to_string())
    log(f"\nTotal Instances: {len(df)}")
    log("=" * 70)

    # Save to file
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"\n[SUCCESS] Report successfully written to: {report_path}")

except Exception:
    print("\n[ERROR] An error occurred during execution:")
    traceback.print_exc()
    sys.exit(1)

