"""Preprocessing pipeline for CIC-IDS2017: cleaning, leakage elimination, robust scaling, and encoding."""

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Set
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler

from src.data.schema import (
    clean_column_name,
    normalize_label,
    is_leakage_column,
    TARGET_COLUMN_CANDIDATES,
    BENCHMARK_CLASSES,
    GLOBAL_CLASS_TO_IDX,
    GLOBAL_IDX_TO_CLASS,
    FrozenPreprocessorError,
)
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.Preprocessor")


class IDSDataPreprocessor:
    """Preprocesses network flow data with strict train/test isolation and frozen parameters.

    Attributes:
        scaler_type: 'robust', 'standard', or 'minmax'.
        feature_columns: List of feature names fitted on training data.
        class_to_idx: Dictionary mapping canonical class names to integers (0..5).
        idx_to_class: Dictionary mapping integers (0..5) to canonical class names.
        median_impute_values: Dictionary of median values per feature computed strictly on Task 1 train.
        is_fitted: Boolean indicating if fit() has been executed.
        is_frozen: Boolean indicating if parameters are locked against re-fitting.
    """

    def __init__(
        self,
        scaler_type: str = "robust",
        classes: Optional[List[str]] = None,
        include_destination_port: bool = False,
    ):
        self.scaler_type = scaler_type.lower()
        self.classes = classes or BENCHMARK_CLASSES
        self.include_destination_port = include_destination_port
        self.class_to_idx: Dict[str, int] = GLOBAL_CLASS_TO_IDX.copy()
        self.idx_to_class: Dict[int, str] = GLOBAL_IDX_TO_CLASS.copy()

        if self.scaler_type == "robust":
            self.scaler = RobustScaler()
        elif self.scaler_type == "standard":
            self.scaler = StandardScaler()
        elif self.scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose 'robust', 'standard', or 'minmax'.")

        self.feature_columns: List[str] = []
        self.median_impute_values: Dict[str, float] = {}
        self.is_fitted: bool = False
        self.is_frozen: bool = False

    @staticmethod
    def compute_row_hashes(
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None,
        include_destination_port: bool = False,
    ) -> List[str]:
        """Computes deterministic 64-bit row hashes of feature rows using pandas hash_pandas_object.

        Under pandas 3.1.0, numeric feature vectors undergo float/int bit-casting to uint64,
        NaN/-0.0 canonicalization, and 64-bit integer bit-mixing. Column combination uses
        tuple-style hash combination with a changing multiplier. Object/string arrays use SipHash
        via hash_object_array. Cryptographic SHA-256 is reserved for file and manifest integrity.

        Args:
            df: DataFrame to hash.
            feature_cols: Specific feature columns to hash. If None, all numeric columns used.
            include_destination_port: Whether Destination Port is included in feature hashing.

        Returns:
            List of deterministic 64-bit hash strings.
        """
        if feature_cols is None:
            feature_cols = sorted([
                c for c in df.columns
                if c != "Label" and not is_leakage_column(c, include_destination_port=include_destination_port)
                and not str(c).startswith("__")
            ])

        if df.empty or len(feature_cols) == 0:
            return []

        sub_df = df[feature_cols].copy()
        hash_series = pd.util.hash_pandas_object(sub_df, index=False)
        return hash_series.astype(str).tolist()

    @staticmethod
    def clean_raw_dataframe(
        df: pd.DataFrame,
        remove_duplicates: bool = False,
        remove_leakage: bool = True,
        preserve_timestamp_metadata: bool = True,
        include_destination_port: bool = False,
    ) -> pd.DataFrame:
        """Cleans headers, preserves metadata, eliminates leakage, and converts inf to NaN.

        Research Protocol:
        - Repeated observations are preserved by default (remove_duplicates=False).
        - Identical duplicate columns (e.g. Fwd Header Length.1) are audited and eliminated.
        - Identical feature-vector groups representing distinct network events are preserved.
        - Timestamp is preserved as __timestamp__ metadata for chronological splitting.
        - Destination Port is conditionally retained for port ablation experiments.
        - Infinite values (+inf, -inf) are replaced with NaN for imputer handling without dropping rows.
        """
        df = df.copy()

        # Clean column names
        df.columns = [clean_column_name(col) for col in df.columns]

        # Audit and eliminate duplicate columns (e.g. 'Fwd Header Length.1' identical to 'Fwd Header Length')
        dup_cols_to_drop = []
        for col in df.columns:
            if col.endswith(".1"):
                base_col = col[:-2]
                if base_col in df.columns:
                    # Verify if duplicate column has identical values
                    if (df[col] == df[base_col]).all() or (df[col].isna() == df[base_col].isna()).all():
                        dup_cols_to_drop.append(col)
        if dup_cols_to_drop:
            logger.info(f"Dropped {len(dup_cols_to_drop)} identical duplicate columns: {dup_cols_to_drop}")
            df = df.drop(columns=dup_cols_to_drop)

        # Locate label column
        label_col = None
        for col in df.columns:
            if col.lower() in TARGET_COLUMN_CANDIDATES:
                label_col = col
                break

        if label_col is None:
            raise KeyError("No valid target label column ('Label') found in dataframe.")

        if label_col != "Label":
            df = df.rename(columns={label_col: "Label"})

        # Step 1: Remove genuine source-record duplicates ONLY if explicitly requested for sensitivity ablation
        initial_count = len(df)
        if remove_duplicates:
            df = df.drop_duplicates()
            dropped_dups = initial_count - len(df)
            if dropped_dups > 0:
                logger.info(f"Sensitivity Mode: Removed {dropped_dups} duplicate source rows ({dropped_dups/initial_count*100:.2f}%).")
        else:
            logger.info(f"Default Policy: Preserving all {initial_count} observations (including repeated flows).")

        # Step 2: Preserve Timestamp metadata before dropping leakage features
        timestamp_col = None
        for col in df.columns:
            if col.lower() == "timestamp":
                timestamp_col = col
                break

        if preserve_timestamp_metadata and timestamp_col is not None:
            df["__timestamp__"] = pd.to_datetime(df[timestamp_col], errors="coerce")

        # Step 3: Normalize target labels
        df["Label"] = df["Label"].apply(lambda x: normalize_label(str(x)))
        df = df[df["Label"].notnull()].copy()

        # Step 4: Remove leakage columns (excluding port if ablation enabled)
        if remove_leakage:
            cols_to_drop = [
                c for c in df.columns
                if c != "Label" and not str(c).startswith("__") and is_leakage_column(c, include_destination_port=include_destination_port)
            ]
            if cols_to_drop:
                logger.info(f"Dropping {len(cols_to_drop)} leakage columns: {cols_to_drop}")
                df = df.drop(columns=cols_to_drop, errors="ignore")

        # Step 5: Replace +/- inf with NaN in all numeric feature columns (do NOT drop rows)
        numeric_cols = [c for c in df.columns if c != "Label" and not str(c).startswith("__")]
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)

        return df

    def fit(self, train_df: pd.DataFrame, freeze_after_fit: bool = True) -> "IDSDataPreprocessor":
        """Fits scalers and imputers strictly on Task 1 training data.

        Args:
            train_df: Cleaned Task 1 training DataFrame containing features and 'Label'.
            freeze_after_fit: If True, immediately freezes preprocessor against re-fitting.

        Raises:
            FrozenPreprocessorError: If called on an already frozen preprocessor.
        """
        if self.is_frozen:
            raise FrozenPreprocessorError(
                "Preprocessor is frozen after initial Task 1 fitting. "
                "Re-fitting on validation, test, or subsequent task training data is strictly prohibited "
                "to prevent data leakage and preserve continual learning integrity."
            )

        if "Label" not in train_df.columns:
            raise KeyError("train_df must contain 'Label' column.")

        # Determine feature columns (excluding Label, metadata, and leakage)
        self.feature_columns = sorted([
            c for c in train_df.columns
            if c != "Label" and not str(c).startswith("__") and not is_leakage_column(c, include_destination_port=self.include_destination_port)
        ])
        if not self.feature_columns:
            raise ValueError("No numeric feature columns found in train_df.")

        # Compute training medians for missing value imputation strictly on this training set
        X_train_raw = train_df[self.feature_columns].copy()
        for col in self.feature_columns:
            median_val = float(X_train_raw[col].median(skipna=True))
            if np.isnan(median_val):
                median_val = 0.0
            self.median_impute_values[col] = median_val
            X_train_raw[col] = X_train_raw[col].fillna(median_val)

        # Fit feature scaler
        self.scaler.fit(X_train_raw.values)
        self.is_fitted = True

        if freeze_after_fit:
            self.is_frozen = True
            logger.info("Preprocessor successfully fitted on Task 1 training data and permanently FROZEN.")
        else:
            logger.info(f"Fitted {self.scaler_type} scaler on {len(self.feature_columns)} features across {len(train_df)} rows.")

        return self

    def freeze(self) -> None:
        """Manually locks preprocessor parameters against any subsequent fit calls."""
        self.is_frozen = True
        logger.info("Preprocessor has been frozen.")

    def transform(
        self,
        df: pd.DataFrame,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transforms input DataFrame using frozen training statistics without parameter drift.

        Args:
            df: DataFrame to transform.

        Returns:
            Tuple of (X: np.ndarray [float32], y: np.ndarray [int64] or None).
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit() on Task 1 training data first.")

        # Ensure all required features are present
        missing_features = [col for col in self.feature_columns if col not in df.columns]
        if missing_features:
            raise KeyError(
                f"Input dataframe is missing fitted features: {missing_features[:5]}... "
                f"({len(missing_features)} total missing)"
            )

        X_df = df[self.feature_columns].copy()

        # Impute missing values strictly with frozen training medians
        for col in self.feature_columns:
            impute_val = self.median_impute_values.get(col, 0.0)
            X_df[col] = pd.to_numeric(X_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(impute_val)

        # Scale features and cast to float32
        X_scaled = self.scaler.transform(X_df.values).astype(np.float32)

        # Encode labels if 'Label' column exists using the fixed global 6-class mapping
        y_encoded = None
        if "Label" in df.columns:
            labels = df["Label"].astype(str).tolist()
            # Map canonical class names to integers (0..5); out-of-benchmark classes get -1
            y_encoded = np.array(
                [self.class_to_idx.get(normalize_label(l), -1) for l in labels],
                dtype=np.int64,
            )

        return X_scaled, y_encoded

    def fit_transform(
        self,
        train_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fits strictly on Task 1 training data and transforms it in one step."""
        return self.fit(train_df).transform(train_df)

    def save(self, file_path: Union[str, Path]) -> None:
        """Serializes preprocessor state to disk."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, str(path))
        logger.info(f"Saved fitted preprocessor to {path}")

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "IDSDataPreprocessor":
        """Loads serialized preprocessor from disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Preprocessor file not found at {path}")
        preprocessor = joblib.load(str(path))
        logger.info(f"Loaded fitted preprocessor from {path}")
        return preprocessor
