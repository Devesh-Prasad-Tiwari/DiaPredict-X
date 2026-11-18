"""
DiaPredict-X: Data Preprocessing Framework
Module: src/preprocessing.py

Provides modular, reusable, and leakage-safe preprocessing components:
- Strict schema and value validation.
- Feature and target separation.
- Categorical and binary encoding.
- Reusable scikit-learn ColumnTransformer pipelines (with configurable scaling).
- Deterministic, target-free duplicate profile grouping.
- Processed dataset export utilities.
"""

import os
import hashlib
from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

# -----------------------------------------------------------------------------
# Constants & Schema Definitions
# -----------------------------------------------------------------------------
TARGET_COLUMN = "class"

CATEGORICAL_SYMPTOMS = [
    "Polyuria", "Polydipsia", "sudden weight loss", "weakness",
    "Polyphagia", "Genital thrush", "visual blurring", "Itching",
    "Irritability", "delayed healing", "partial paresis", "muscle stiffness",
    "Alopecia", "Obesity"
]

FEATURE_COLUMNS = ["Age", "Gender"] + CATEGORICAL_SYMPTOMS

ALL_EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

BINARY_SYMPTOM_MAP = {"No": 0, "Yes": 1}
GENDER_MAP = {"Male": 0, "Female": 1}
TARGET_MAP = {"Negative": 0, "Positive": 1}

REVERSE_TARGET_MAP = {0: "Negative", 1: "Positive"}
REVERSE_GENDER_MAP = {0: "Male", 1: "Female"}


# -----------------------------------------------------------------------------
# TASK 2: Data Validation
# -----------------------------------------------------------------------------
def validate_raw_dataset(df: pd.DataFrame) -> bool:
    """
    Validates schema, data types, value sets, and boundary conditions.
    Raises ValueError or TypeError if any check fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    # 1. Column existence and ordering check
    missing_cols = set(ALL_EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    # 2. Check for unexpected nulls / missing values
    null_counts = df[ALL_EXPECTED_COLUMNS].isnull().sum()
    if null_counts.sum() > 0:
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Dataset contains unexpected missing values: {bad_cols}")

    # 3. Age validation
    if not pd.api.types.is_numeric_dtype(df["Age"]):
        raise TypeError(f"'Age' column must be numeric, got dtype {df['Age'].dtype}")
    if (df["Age"] <= 0).any() or (df["Age"] > 120).any():
        invalid_ages = df[~df["Age"].between(1, 120)]["Age"].tolist()
        raise ValueError(f"Found invalid Age values outside range [1, 120]: {invalid_ages}")

    # 4. Gender validation
    valid_genders = set(GENDER_MAP.keys())
    actual_genders = set(df["Gender"].unique())
    if not actual_genders.issubset(valid_genders):
        raise ValueError(f"Unexpected values in 'Gender': {actual_genders - valid_genders}")

    # 5. Symptom validation
    valid_symptoms = set(BINARY_SYMPTOM_MAP.keys())
    for sym in CATEGORICAL_SYMPTOMS:
        actual_vals = set(df[sym].unique())
        if not actual_vals.issubset(valid_symptoms):
            raise ValueError(f"Unexpected values in symptom column '{sym}': {actual_vals - valid_symptoms}")

    # 6. Target validation
    valid_targets = set(TARGET_MAP.keys())
    actual_targets = set(df[TARGET_COLUMN].unique())
    if not actual_targets.issubset(valid_targets):
        raise ValueError(f"Unexpected values in target column '{TARGET_COLUMN}': {actual_targets - valid_targets}")

    return True


# -----------------------------------------------------------------------------
# TASK 1: Feature Separation
# -----------------------------------------------------------------------------
def separate_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates the dataset into input feature matrix X (16 features)
    and target vector y ('class').
    """
    validate_raw_dataset(df)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


# -----------------------------------------------------------------------------
# TASK 5: Duplicate Profile Grouping
# -----------------------------------------------------------------------------
def generate_profile_groups(
    X: pd.DataFrame,
    y: Optional[pd.Series] = None
) -> Tuple[pd.Series, pd.Series, pd.DataFrame]:
    """
    Generates deterministic group IDs and hashes based EXCLUSIVELY on the 16 input features.
    The target column is strictly excluded from group generation.

    Returns:
      - group_ids: pd.Series of integer IDs (0 to 250) aligned with X's index.
      - group_hashes: pd.Series of SHA-256 strings aligned with X's index.
      - group_summary_df: DataFrame describing all 251 unique profile groups,
        including instance count and target consistency.
    """
    # Create canonical representation of the 16 features for stable hashing
    def compute_row_hash(row: pd.Series) -> str:
        tokens = [f"{col}={row[col]}" for col in FEATURE_COLUMNS]
        serialized = "|".join(tokens)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]

    profile_hashes = X.apply(compute_row_hash, axis=1)

    # Assign integer group IDs deterministically by sorted hash
    unique_hashes = sorted(profile_hashes.unique())
    hash_to_id = {h: i for i, h in enumerate(unique_hashes)}
    group_ids = profile_hashes.map(hash_to_id)

    # Build group summary metadata
    records = []
    for h, gid in hash_to_id.items():
        mask = (profile_hashes == h)
        sub_X = X[mask]
        cluster_size = len(sub_X)
        rep_row = sub_X.iloc[0].to_dict()

        record = {
            "profile_group_id": gid,
            "profile_hash": h,
            "instance_count": cluster_size,
        }
        record.update(rep_row)

        if y is not None:
            sub_y = y[mask]
            unique_labels = sub_y.unique().tolist()
            if len(unique_labels) > 1:
                raise ValueError(
                    f"CRITICAL DATA ERROR: Profile group {gid} (hash={h}) has conflicting target labels: {unique_labels}"
                )
            record["target_class"] = unique_labels[0]
            record["target_binary"] = TARGET_MAP[unique_labels[0]]
            record["is_consistent"] = True
        else:
            record["target_class"] = None
            record["target_binary"] = None
            record["is_consistent"] = None

        records.append(record)

    group_summary_df = pd.DataFrame(records).sort_values("profile_group_id").reset_index(drop=True)
    return group_ids, profile_hashes, group_summary_df


# -----------------------------------------------------------------------------
# TASK 3: Categorical & Target Encoding
# -----------------------------------------------------------------------------
def encode_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs deterministic binary encoding on raw categorical features:
      - Gender: Male -> 0, Female -> 1
      - Symptoms: No -> 0, Yes -> 1
      - class: Negative -> 0, Positive -> 1
    Preserves numerical Age unchanged as int64.
    """
    validate_raw_dataset(df)
    encoded = df.copy()

    # Numerical preservation
    encoded["Age"] = encoded["Age"].astype(int)

    # Gender binary encoding
    encoded["Gender"] = encoded["Gender"].map(GENDER_MAP).astype(int)

    # 14 symptoms binary encoding
    for sym in CATEGORICAL_SYMPTOMS:
        encoded[sym] = encoded[sym].map(BINARY_SYMPTOM_MAP).astype(int)

    # Target binary encoding
    if TARGET_COLUMN in encoded.columns:
        encoded[TARGET_COLUMN] = encoded[TARGET_COLUMN].map(TARGET_MAP).astype(int)

    return encoded


# -----------------------------------------------------------------------------
# TASK 4 & 7: Reusable Scikit-Learn Preprocessing Pipeline (Leakage-Safe)
# -----------------------------------------------------------------------------
def get_sklearn_preprocessor(scaler_type: str = "none") -> ColumnTransformer:
    """
    Constructs a scikit-learn ColumnTransformer that:
      - Encodes raw categorical symptoms and gender into 0/1.
      - Applies specified scaling to 'Age' ('none', 'standard', 'robust', 'minmax').
      - Is designed to be embedded directly into an sklearn.pipeline.Pipeline,
        guaranteeing that scalers are FIT ONLY ON TRAINING FOLDS during cross-validation.
    """
    scaler_type = scaler_type.lower()
    if scaler_type == "standard":
        num_scaler = StandardScaler()
    elif scaler_type == "robust":
        num_scaler = RobustScaler()
    elif scaler_type == "minmax":
        num_scaler = MinMaxScaler()
    elif scaler_type == "none":
        num_scaler = "passthrough"
    else:
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose 'none', 'standard', 'robust', or 'minmax'.")

    # Mapping function for raw string dataframe (compatible with Pandas 2 and 3)
    def _map_categoricals(X_df: Any) -> np.ndarray:
        if not isinstance(X_df, pd.DataFrame):
            cat_cols = ["Gender"] + CATEGORICAL_SYMPTOMS
            X_df = pd.DataFrame(X_df, columns=cat_cols[:X_df.shape[1]] if hasattr(X_df, "shape") else None)
        X_copy = X_df.copy()
        if "Gender" in X_copy.columns:
            X_copy["Gender"] = X_copy["Gender"].map(GENDER_MAP).fillna(X_copy["Gender"])
        for sym in CATEGORICAL_SYMPTOMS:
            if sym in X_copy.columns:
                X_copy[sym] = X_copy[sym].map(BINARY_SYMPTOM_MAP).fillna(X_copy[sym])
        return X_copy.values.astype(float)

    cat_transformer = FunctionTransformer(_map_categoricals, validate=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num_age", num_scaler, ["Age"]),
            ("cat_binary", cat_transformer, ["Gender"] + CATEGORICAL_SYMPTOMS),
        ],
        remainder="drop"
    )
    return preprocessor


# -----------------------------------------------------------------------------
# TASK 6 & 9: Process and Export Processed Datasets
# -----------------------------------------------------------------------------
def process_and_export_datasets(
    raw_path: str,
    output_dir: str
) -> Dict[str, Any]:
    """
    Executes Phase 6 data preparation:
      - Validates data.
      - Generates duplicate group identifiers.
      - Encodes binary features.
      - Exports Track A: original_dataset.csv (520 rows with profile_group_id).
      - Exports Track B: unique_profiles.csv (251 rows with profile_group_id).
      - Exports feature_groups.csv (251 group descriptions).
    """
    os.makedirs(output_dir, exist_ok=True)
    raw_df = pd.read_csv(raw_path)
    validate_raw_dataset(raw_df)

    X_raw, y_raw = separate_features_target(raw_df)
    group_ids, group_hashes, group_summary = generate_profile_groups(X_raw, y_raw)

    # Encode full dataset
    df_encoded = encode_dataset(raw_df)
    df_encoded["profile_group_id"] = group_ids
    df_encoded["profile_hash"] = group_hashes

    # Track A: Original dataset (520 rows)
    orig_path = os.path.join(output_dir, "original_dataset.csv")
    df_encoded.to_csv(orig_path, index=False)

    # Track B: Unique profiles dataset (251 rows - first occurrence of each unique profile)
    unique_df = df_encoded.drop_duplicates(subset=["profile_group_id"]).copy().reset_index(drop=True)
    unique_path = os.path.join(output_dir, "unique_profiles.csv")
    unique_df.to_csv(unique_path, index=False)

    # Feature groups metadata table
    groups_path = os.path.join(output_dir, "feature_groups.csv")
    group_summary.to_csv(groups_path, index=False)

    return {
        "original_rows": len(df_encoded),
        "unique_rows": len(unique_df),
        "groups_count": len(group_summary),
        "original_csv": orig_path,
        "unique_csv": unique_path,
        "groups_csv": groups_path,
        "df_encoded": df_encoded,
        "df_unique": unique_df,
        "group_summary": group_summary
    }
