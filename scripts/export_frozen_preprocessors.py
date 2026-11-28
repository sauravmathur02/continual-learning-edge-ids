"""Export Frozen Preprocessors for Continual Learning (76-feature and 77-feature).

Reconstructs and saves:
- models/scalers/preprocessor_76_features.joblib
- models/scalers/preprocessor_77_features.joblib
- models/scalers/preprocessor_metadata.json

Rules:
- Strictly fitted on Task 1 training partition only (never on val, test, or full pool).
- Uses the verified immutable shared partition (70/15/15) from Phase 3.
- Permanently frozen against parameter drift.
- Records all feature names, medians, RobustScaler center/scale, and provenance hashes.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (
    REQUIRED_BENCHMARK_FILES,
    BENCHMARK_CLASSES,
    GLOBAL_CLASS_TO_IDX,
    clean_column_name,
    normalize_label,
    is_leakage_column,
)
from src.data.preprocessor import IDSDataPreprocessor
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.ExportPreprocessors")

RAW_DIR = Path("data/raw")
SCALERS_DIR = Path("models/scalers")
SCALERS_DIR.mkdir(parents=True, exist_ok=True)


def compute_file_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def reconstruct_shared_task1_training_partition():
    """Reconstructs the exact Task 1 training partition using the immutable shared 76-feature group key."""
    logger.info("Loading raw benchmark CSVs...")
    for fn in REQUIRED_BENCHMARK_FILES:
        fp = RAW_DIR / fn
        if not fp.exists():
            raise FileNotFoundError(f"Missing required benchmark file: {fp}")

    raw_dfs = [pd.read_csv(RAW_DIR / fn, low_memory=False) for fn in sorted(REQUIRED_BENCHMARK_FILES)]
    full_raw = pd.concat(raw_dfs, ignore_index=True)
    full_raw.columns = [clean_column_name(c) for c in full_raw.columns]

    if "Fwd Header Length.1" in full_raw.columns:
        full_raw = full_raw.drop(columns=["Fwd Header Length.1"])

    lbl_col = [c for c in full_raw.columns if c.lower() == "label"][0]
    full_raw["Label"] = full_raw[lbl_col].apply(lambda x: normalize_label(str(x)))
    bench_df = full_raw[full_raw["Label"].isin(set(BENCHMARK_CLASSES))].copy()

    logger.info(f"Loaded benchmark pool: {len(bench_df)} flows.")
    assert len(bench_df) == 1629225, f"Unexpected benchmark pool size: {len(bench_df)}"

    # Clean raw dataframe
    clean_df = IDSDataPreprocessor.clean_raw_dataframe(
        bench_df,
        remove_duplicates=False,
        remove_leakage=True,
        include_destination_port=True,
    )

    # 76-feature content hashes for grouping
    feature_cols_76 = sorted([
        c for c in clean_df.columns
        if c != "Label" and not str(c).startswith("__") and not is_leakage_column(c, include_destination_port=False)
    ])
    assert len(feature_cols_76) == 76, f"Expected 76 features, got {len(feature_cols_76)}"

    row_hashes = IDSDataPreprocessor.compute_row_hashes(clean_df, feature_cols_76, include_destination_port=False)
    clean_df["__content_hash__"] = row_hashes

    # Step 3: Exact global hash-level partitioning (identical to primary 76-feature split)
    hash_labels = clean_df.groupby("__content_hash__")["Label"].unique()
    hash_rep = {}
    for h, lbls in hash_labels.items():
        if len(lbls) == 1:
            hash_rep[h] = lbls[0]
        else:
            non_benign = [lbl for lbl in lbls if lbl != "BENIGN"]
            hash_rep[h] = non_benign[0] if non_benign else "BENIGN"

    test_hashes_set, val_hashes_set, train_hashes_set = set(), set(), set()
    rng = np.random.RandomState(42)

    for rep_label in sorted(set(hash_rep.values())):
        rep_hashes = sorted([h for h, r in hash_rep.items() if r == rep_label])
        rng.shuffle(rep_hashes)
        n_tot = len(rep_hashes)
        n_test = max(1, int(n_tot * 0.15))
        n_val = max(1, int(n_tot * 0.15))

        test_hashes_set.update(rep_hashes[:n_test])
        val_hashes_set.update(rep_hashes[n_test : n_test + n_val])
        train_hashes_set.update(rep_hashes[n_test + n_val :])

    global_train_df = clean_df[clean_df["__content_hash__"].isin(train_hashes_set)].copy()
    assert len(global_train_df) == 1131592, f"Train row mismatch! {len(global_train_df)}"

    # Disjoint BENIGN slicing
    benign_train = global_train_df[global_train_df["Label"] == "BENIGN"].sample(
        frac=1.0, random_state=42
    ).reset_index(drop=True)

    t1_attack_hashes = set(global_train_df[global_train_df["Label"] == "DoS Hulk"]["__content_hash__"])
    t2_attack_hashes = set(global_train_df[global_train_df["Label"].isin(["PortScan", "DDoS"])]["__content_hash__"])
    t3_attack_hashes = set(global_train_df[global_train_df["Label"].isin(["FTP-Patator", "SSH-Patator"])]["__content_hash__"])

    unique_b_hashes = [h for h in benign_train["__content_hash__"].unique()]
    b1_h, b2_h, b3_h = set(), set(), set()
    neutral_b_hashes = []

    for bh in unique_b_hashes:
        if bh in t1_attack_hashes:
            b1_h.add(bh)
        elif bh in t2_attack_hashes:
            b2_h.add(bh)
        elif bh in t3_attack_hashes:
            b3_h.add(bh)
        else:
            neutral_b_hashes.append(bh)

    b_chunk = max(1, len(neutral_b_hashes) // 3)
    b1_h.update(neutral_b_hashes[:b_chunk])
    b2_h.update(neutral_b_hashes[b_chunk : 2 * b_chunk])
    b3_h.update(neutral_b_hashes[2 * b_chunk :])

    benign_train_t1 = benign_train[benign_train["__content_hash__"].isin(b1_h)].copy()
    dos_hulk_train = global_train_df[global_train_df["Label"] == "DoS Hulk"].copy()
    t1_train_raw = pd.concat([benign_train_t1, dos_hulk_train], ignore_index=True)

    logger.info(f"Reconstructed Task 1 Train Raw: {len(t1_train_raw)} rows (BENIGN={len(benign_train_t1)}, DoS Hulk={len(dos_hulk_train)}).")
    assert len(t1_train_raw) == 463024, f"Expected 463,024 Task 1 train rows, got {len(t1_train_raw)}"

    def _strip_meta(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=[c for c in df.columns if str(c).startswith("__")])

    return _strip_meta(t1_train_raw)


def export_preprocessors():
    logger.info("=" * 70)
    logger.info("STARTING FROZEN PREPROCESSOR EXPORT")
    logger.info("=" * 70)

    train_t1_df = reconstruct_shared_task1_training_partition()

    # --- 1. Export 76-Feature Preprocessor ---
    logger.info("Fitting 76-feature preprocessor on Task 1 train partition...")
    prep_76 = IDSDataPreprocessor(include_destination_port=False)
    prep_76.fit(train_t1_df, freeze_after_fit=True)

    assert len(prep_76.feature_columns) == 76, f"Expected 76 features, got {len(prep_76.feature_columns)}"
    assert "Destination Port" not in prep_76.feature_columns

    path_76 = SCALERS_DIR / "preprocessor_76_features.joblib"
    prep_76.save(path_76)
    sha256_76 = compute_file_sha256(path_76)
    logger.info(f"Exported {path_76} (SHA-256: {sha256_76})")

    # --- 2. Export 77-Feature Preprocessor ---
    logger.info("Fitting 77-feature preprocessor on Task 1 train partition...")
    prep_77 = IDSDataPreprocessor(include_destination_port=True)
    prep_77.fit(train_t1_df, freeze_after_fit=True)

    assert len(prep_77.feature_columns) == 77, f"Expected 77 features, got {len(prep_77.feature_columns)}"
    assert "Destination Port" in prep_77.feature_columns

    path_77 = SCALERS_DIR / "preprocessor_77_features.joblib"
    prep_77.save(path_77)
    sha256_77 = compute_file_sha256(path_77)
    logger.info(f"Exported {path_77} (SHA-256: {sha256_77})")

    # --- 3. Save Detailed Provenance Metadata ---
    meta = {
        "export_description": "Frozen preprocessors fitted strictly on Task 1 training partition of official CIC-IDS2017 immutable split",
        "task_1_training_rows": len(train_t1_df),
        "task_1_classes": ["BENIGN", "DoS Hulk"],
        "scaler_algorithm": "sklearn.preprocessing.RobustScaler (IQR 25-75)",
        "imputation_strategy": "Median imputation strictly fitted on Task 1 training data",
        "missing_and_infinite_handling": "Infinite replaced with NaN, then imputed with training medians",
        "preprocessor_76": {
            "filename": "preprocessor_76_features.joblib",
            "feature_count": len(prep_76.feature_columns),
            "includes_destination_port": False,
            "sha256": sha256_76,
            "feature_columns": prep_76.feature_columns,
            "medians": {k: float(v) for k, v in prep_76.median_impute_values.items()},
            "center": prep_76.scaler.center_.tolist() if hasattr(prep_76.scaler, "center_") else None,
            "scale": prep_76.scaler.scale_.tolist() if hasattr(prep_76.scaler, "scale_") else None,
        },
        "preprocessor_77": {
            "filename": "preprocessor_77_features.joblib",
            "feature_count": len(prep_77.feature_columns),
            "includes_destination_port": True,
            "sha256": sha256_77,
            "feature_columns": prep_77.feature_columns,
            "medians": {k: float(v) for k, v in prep_77.median_impute_values.items()},
            "center": prep_77.scaler.center_.tolist() if hasattr(prep_77.scaler, "center_") else None,
            "scale": prep_77.scaler.scale_.tolist() if hasattr(prep_77.scaler, "scale_") else None,
        },
    }

    meta_path = SCALERS_DIR / "preprocessor_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Saved metadata to {meta_path}")

    # --- 4. Verification Check: Test Transformation ---
    logger.info("Performing roundtrip verification on sample batch...")
    sample_batch = train_t1_df.head(10).copy()

    loaded_76 = IDSDataPreprocessor.load(path_76)
    X_76, y_76 = loaded_76.transform(sample_batch)
    assert X_76.shape == (10, 76), f"Expected (10, 76), got {X_76.shape}"
    assert np.isfinite(X_76).all(), "Transformation produced non-finite values!"

    loaded_77 = IDSDataPreprocessor.load(path_77)
    X_77, y_77 = loaded_77.transform(sample_batch)
    assert X_77.shape == (10, 77), f"Expected (10, 77), got {X_77.shape}"
    assert np.isfinite(X_77).all(), "Transformation produced non-finite values!"

    logger.info("=" * 70)
    logger.info("PREPROCESSOR EXPORT AND VERIFICATION SUCCESSFUL")
    logger.info("=" * 70)


if __name__ == "__main__":
    export_preprocessors()
