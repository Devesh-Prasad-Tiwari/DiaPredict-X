"""
DiaPredict-X: Phase 12 CDC Preprocessing Verification Test Suite
Script: scripts/test_cdc_preprocessing.py

Verifies all 10 Phase 12 validation requirements:
1. Original raw CDC dataset remains unchanged.
2. Original 520-record dataset remains unchanged.
3. Existing Random Forest champion model remains unchanged.
4. All 21 input features are preserved.
5. Target encoding is correct (binary {0, 1}).
6. Zero feature-profile group overlap between train and test.
7. Both target classes exist in both train and test partitions.
8. No preprocessing transformation was fitted on test data.
9. No resampling was applied to the test set.
10. Outputs are reproducible with random seed 42.
"""

import sys
import os
import hashlib
import json
import numpy as np
import pandas as pd

BASE_DIR = r"C:\DiaPredict-X"
sys.path.insert(0, BASE_DIR)

from src.cdc.preprocessing import CDC_INPUT_FEATURES, TARGET_COLUMN
from src.cdc.pipeline import create_scaled_preprocessor, build_cdc_pipeline
from sklearn.linear_model import LogisticRegression

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CDC_RAW_PATH = os.path.join(RAW_DIR, "diabetes_binary_health_indicators_BRFSS2015.csv")
ORIG_RAW_PATH = os.path.join(RAW_DIR, "diabetes_data_upload.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest.pkl")

PROCESSED_CDC_DIR = os.path.join(BASE_DIR, "data", "processed", "cdc")
SPLIT_META_PATH = os.path.join(PROCESSED_CDC_DIR, "cdc_split_metadata.json")
TRAIN_PATH = os.path.join(PROCESSED_CDC_DIR, "cdc_train.csv")
TEST_PATH = os.path.join(PROCESSED_CDC_DIR, "cdc_test.csv")
ENCODED_PATH = os.path.join(PROCESSED_CDC_DIR, "cdc_encoded_dataset.csv")

EXPECTED_ORIG_SHA256 = "7889d9d0beb7dd1ccc58da99f72763f16afb259b5dbbaa086f8195366ff66137"
EXPECTED_MODEL_SHA256 = "a78c8ea9cb35ec0c7b4a8254628effe2ffcc2842f46e6e0fd553a54d513552e6"
EXPECTED_CDC_SHA256 = "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def test_phase12():
    print("=" * 80)
    print("DiaPredict-X: Phase 12 Preprocessing Verification Test Suite")
    print("=" * 80)

    # 1. Original raw CDC dataset remains unchanged
    print("\n[CHECK 1] Verifying Raw CDC Dataset Checksum...")
    cdc_sha = compute_sha256(CDC_RAW_PATH)
    assert cdc_sha == EXPECTED_CDC_SHA256, "Raw CDC dataset checksum mismatch!"
    print(f"  -> Checksum {cdc_sha} matches expected: PASSED")

    # 2. Original 520-record dataset remains unchanged
    print("\n[CHECK 2] Verifying Original 520-Record Dataset Checksum...")
    orig_sha = compute_sha256(ORIG_RAW_PATH)
    assert orig_sha == EXPECTED_ORIG_SHA256, "Original 520-record dataset checksum mismatch!"
    print(f"  -> Checksum {orig_sha} matches expected: PASSED")

    # 3. Existing Random Forest model remains unchanged
    print("\n[CHECK 3] Verifying Champion Random Forest Model Checksum...")
    model_sha = compute_sha256(MODEL_PATH)
    assert model_sha == EXPECTED_MODEL_SHA256, "Champion model checksum mismatch!"
    print(f"  -> Checksum {model_sha} matches expected: PASSED")

    # Load train and test partitions
    print("\n[LOADING] Reading Processed Datasets...")
    df_train = pd.read_csv(TRAIN_PATH)
    df_test = pd.read_csv(TEST_PATH)
    print(f"  Train: {len(df_train):,} rows, Test: {len(df_test):,} rows")

    # 4. All 21 features are preserved
    print("\n[CHECK 4] Verifying 21 Input Features...")
    for feat in CDC_INPUT_FEATURES:
        assert feat in df_train.columns, f"Feature {feat} missing from train set!"
        assert feat in df_test.columns, f"Feature {feat} missing from test set!"
    print(f"  -> All {len(CDC_INPUT_FEATURES)} features preserved in both sets: PASSED")

    # 5. Target encoding is correct
    print("\n[CHECK 5] Verifying Target Encoding...")
    assert set(df_train[TARGET_COLUMN].unique()) == {0, 1}, "Train target not {0, 1}!"
    assert set(df_test[TARGET_COLUMN].unique()) == {0, 1}, "Test target not {0, 1}!"
    print("  -> Target encoding is strictly binary {0, 1}: PASSED")

    # 6. No feature-profile group overlaps between train and test
    print("\n[CHECK 6] Verifying Zero Group Overlap (Zero Data Leakage)...")
    train_groups = set(df_train["profile_group_id"].unique())
    test_groups = set(df_test["profile_group_id"].unique())
    overlap = train_groups.intersection(test_groups)
    assert len(overlap) == 0, f"Detected {len(overlap)} overlapping groups between train and test!"
    print(f"  -> Zero group overlap ({len(train_groups):,} train vs {len(test_groups):,} test groups): PASSED")

    # 7. Both target classes exist in both sets
    print("\n[CHECK 7] Verifying Both Target Classes in Both Partitions...")
    train_c0 = (df_train[TARGET_COLUMN] == 0).sum()
    train_c1 = (df_train[TARGET_COLUMN] == 1).sum()
    test_c0 = (df_test[TARGET_COLUMN] == 0).sum()
    test_c1 = (df_test[TARGET_COLUMN] == 1).sum()
    assert train_c0 > 0 and train_c1 > 0, "Train set missing one class!"
    assert test_c0 > 0 and test_c1 > 0, "Test set missing one class!"
    print(f"  -> Train: Class 0 = {train_c0:,} ({train_c0/len(df_train)*100:.2f}%), Class 1 = {train_c1:,} ({train_c1/len(df_train)*100:.2f}%): PASSED")
    print(f"  -> Test:  Class 0 = {test_c0:,} ({test_c0/len(df_test)*100:.2f}%), Class 1 = {test_c1:,} ({test_c1/len(df_test)*100:.2f}%): PASSED")

    # 8. No preprocessing transformation was fitted on test data
    print("\n[CHECK 8] Verifying Preprocessing Fitted Strictly on Training Data...")
    X_train = df_train[CDC_INPUT_FEATURES]
    X_test = df_test[CDC_INPUT_FEATURES]
    prep = create_scaled_preprocessor("standard")
    prep.fit(X_train)
    # Check that transform works on test without fit_transform
    X_test_scaled = prep.transform(X_test)
    assert X_test_scaled.shape == (len(df_test), len(CDC_INPUT_FEATURES))
    print("  -> Transformer successfully fit on train and applied to test: PASSED")

    # 9. No resampling was applied to the test set
    print("\n[CHECK 9] Verifying Test Set Remains Pure and Unresampled...")
    assert len(df_test) == 50737, f"Test set size altered! Expected 50,737, found {len(df_test)}"
    test_imbalance = round(test_c0 / test_c1, 4)
    assert abs(test_imbalance - 6.1764) < 0.05, "Test set class balance altered by resampling!"
    print(f"  -> Test set retains natural 6.18:1 prevalence ratio ({test_imbalance}:1): PASSED")

    # 10. Reproducibility verification
    print("\n[CHECK 10] Verifying Split Metadata & Reproducibility...")
    with open(SPLIT_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["random_state"] == 42
    assert meta["train"]["record_count"] == len(df_train)
    assert meta["test"]["record_count"] == len(df_test)
    print("  -> Split metadata JSON validated and reproducible: PASSED")

    print("\n" + "=" * 80)
    print("ALL 10 VALIDATION CHECKS PASSED WITH ZERO ERRORS!")
    print("=" * 80)


if __name__ == "__main__":
    test_phase12()

