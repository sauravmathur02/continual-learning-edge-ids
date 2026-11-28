"""Memory-efficient CSV loader and dataset verification inspector for CIC-IDS2017."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Generator, Any
import pandas as pd
import numpy as np

from src.data.schema import (
    clean_column_name,
    normalize_label,
    is_leakage_column,
    TARGET_COLUMN_CANDIDATES,
    TASK_DEFINITIONS,
    BENCHMARK_CLASSES,
    OFFICIAL_CICIDS2017_CSV_FILES,
    REQUIRED_BENCHMARK_FILES,
    PROVENANCE_SYNTHETIC_BENCHMARK,
    PROVENANCE_REAL_CICIDS2017,
    PROVENANCE_UNKNOWN,
    REAL_DATASET_READY,
    REAL_DATASET_MISSING,
    REAL_DATASET_PARTIAL,
)
from src.utils.logger import setup_logger

logger = setup_logger("CL-IDS.DataLoader")


class DatasetInspector:
    """Inspects dataset directories to verify provenance, integrity, schemas, and research readiness."""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def find_csv_files(self) -> List[Path]:
        """Finds all CSV files in the target directory."""
        if not self.data_dir.exists():
            return []
        return sorted(list(self.data_dir.glob("*.csv")))

    def determine_provenance(self, csv_files: List[Path]) -> str:
        """Determines whether the files are synthetic unit-test mocks or verified official CIC-IDS2017 data."""
        if not csv_files:
            return PROVENANCE_UNKNOWN

        dir_str = str(self.data_dir).lower()
        file_names = [f.name for f in csv_files]

        # Explicit synthetic indicators
        if "sample" in dir_str or any("sample" in fn.lower() for fn in file_names):
            return PROVENANCE_SYNTHETIC_BENCHMARK

        # Check match with official UNB CIC-IDS2017 filenames
        official_matches = [fn for fn in file_names if fn in OFFICIAL_CICIDS2017_CSV_FILES]
        if official_matches:
            return PROVENANCE_REAL_CICIDS2017

        return PROVENANCE_UNKNOWN

    def audit_directory(self) -> Dict[str, Any]:
        """Scans the directory and generates a comprehensive research dataset audit.

        Differentiates synthetic test mocks from real experimental evidence.
        """
        csv_files = self.find_csv_files()
        provenance = self.determine_provenance(csv_files)

        report = {
            "directory": str(self.data_dir),
            "data_provenance": provenance,
            "is_real_cicids2017": provenance == PROVENANCE_REAL_CICIDS2017,
            "is_synthetic_test_data": provenance == PROVENANCE_SYNTHETIC_BENCHMARK,
            "files_found": [],
            "total_files": len(csv_files),
            "labels_detected": {},
            "normalized_labels_detected": set(),
            "missing_benchmark_labels": [],
            "task_readiness": {},
            "leakage_columns_found": set(),
            "status": "EMPTY",
            "research_notice": "",
        }

        if provenance == PROVENANCE_SYNTHETIC_BENCHMARK:
            report["research_notice"] = (
                "NOTE: Directory contains SYNTHETIC BENCHMARK SAMPLES for unit testing and "
                "pipeline integrity verification ONLY. Under research ethics protocol, "
                "these records must NEVER be reported as real experimental evidence."
            )
        elif provenance == PROVENANCE_REAL_CICIDS2017:
            report["research_notice"] = "VERIFIED: Official CIC-IDS2017 CSV files detected."
        else:
            report["research_notice"] = "No verified official CIC-IDS2017 CSV files detected."

        if not csv_files:
            report["status"] = "EMPTY"
            report["missing_benchmark_labels"] = BENCHMARK_CLASSES.copy()
            for t_id, t_info in TASK_DEFINITIONS.items():
                report["task_readiness"][f"Task {t_id}"] = {
                    "ready": False,
                    "missing": t_info["classes"],
                }
            return report

        for file_path in csv_files:
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            file_info = {
                "filename": file_path.name,
                "size_mb": round(file_size_mb, 2),
                "is_official_unb_file": file_path.name in OFFICIAL_CICIDS2017_CSV_FILES,
                "labels": {},
                "columns": [],
            }

            try:
                # Read sample chunk to inspect header and determine working encoding
                working_encoding = "utf-8"
                for encoding in ["utf-8", "cp1252", "latin1"]:
                    try:
                        header_df = pd.read_csv(
                            file_path,
                            nrows=10,
                            encoding=encoding,
                            low_memory=False,
                        )
                        working_encoding = encoding
                        break
                    except (UnicodeDecodeError, Exception):
                        continue
                else:
                    logger.warning(f"Failed to read {file_path.name} with standard encodings.")
                    continue

                # Clean column headers
                cleaned_cols = [clean_column_name(c) for c in header_df.columns]
                file_info["columns"] = cleaned_cols

                # Detect leakage columns
                for col in cleaned_cols:
                    if is_leakage_column(col):
                        report["leakage_columns_found"].add(col)

                # Locate label column
                raw_label_col = None
                for col in header_df.columns:
                    if clean_column_name(col).lower() in TARGET_COLUMN_CANDIDATES:
                        raw_label_col = col
                        break

                if raw_label_col is not None:
                    # Stream full label column in chunks to capture all attacks regardless of time of day
                    for chunk in pd.read_csv(
                        file_path,
                        usecols=[raw_label_col],
                        chunksize=100000,
                        encoding=working_encoding,
                        low_memory=False,
                    ):
                        counts = chunk[raw_label_col].value_counts().to_dict()
                        for raw_lbl, cnt in counts.items():
                            norm_lbl = normalize_label(str(raw_lbl))
                            file_info["labels"][str(raw_lbl)] = (
                                file_info["labels"].get(str(raw_lbl), 0) + cnt
                            )
                            report["labels_detected"][str(raw_lbl)] = (
                                report["labels_detected"].get(str(raw_lbl), 0) + cnt
                            )
                            if norm_lbl:
                                report["normalized_labels_detected"].add(norm_lbl)

            except Exception as e:
                logger.error(f"Error inspecting {file_path.name}: {e}")
                file_info["error"] = str(e)

            report["files_found"].append(file_info)

        # Check benchmark label coverage
        normalized_set = report["normalized_labels_detected"]
        report["missing_benchmark_labels"] = [
            lbl for lbl in BENCHMARK_CLASSES if lbl not in normalized_set
        ]

        # Verify task readiness
        for t_id, t_info in TASK_DEFINITIONS.items():
            missing = [c for c in t_info["classes"] if c not in normalized_set]
            report["task_readiness"][f"Task {t_id}"] = {
                "ready": len(missing) == 0,
                "missing": missing,
            }

        # Set clear explicit status
        all_labels_present = len(report["missing_benchmark_labels"]) == 0
        if provenance == PROVENANCE_SYNTHETIC_BENCHMARK:
            report["status"] = "SYNTHETIC_TEST_READY" if all_labels_present else "SYNTHETIC_PARTIAL"
        elif provenance == PROVENANCE_REAL_CICIDS2017:
            report["status"] = REAL_DATASET_READY if all_labels_present else REAL_DATASET_PARTIAL
        else:
            report["status"] = "PARTIAL"

        report["normalized_labels_detected"] = sorted(list(normalized_set))
        report["leakage_columns_found"] = sorted(list(report["leakage_columns_found"]))
        return report

    def inspect_directory(self) -> Dict[str, Any]:
        """Backward compatible alias for audit_directory()."""
        return self.audit_directory()

    @staticmethod
    def audit_real_dataset(raw_dir: str = "data/raw") -> Dict[str, Any]:
        """Dedicated audit strictly checking user-provided official CIC-IDS2017 files."""
        inspector = DatasetInspector(raw_dir)
        raw_files = inspector.find_csv_files()
        file_names = {f.name for f in raw_files}

        present_required = file_names.intersection(REQUIRED_BENCHMARK_FILES)
        missing_required = REQUIRED_BENCHMARK_FILES - file_names

        status = REAL_DATASET_MISSING
        if len(missing_required) == 0:
            status = REAL_DATASET_READY
        elif len(present_required) > 0:
            status = REAL_DATASET_PARTIAL

        return {
            "raw_dir": raw_dir,
            "status": status,
            "real_dataset_verified": status == REAL_DATASET_READY,
            "required_files": sorted(list(REQUIRED_BENCHMARK_FILES)),
            "present_required_files": sorted(list(present_required)),
            "missing_required_files": sorted(list(missing_required)),
            "instructions": (
                "Please place the official CIC-IDS2017 CSV files into 'data/raw/'. "
                "Download from Canadian Institute for Cybersecurity (UNB): "
                "https://www.unb.ca/cic/datasets/ids-2017.html"
            ) if status != REAL_DATASET_READY else "All required official CSVs are present.",
        }


class MemoryEfficientCSVLoader:
    """Streams and parses CIC-IDS2017 CSV files in chunks to minimize memory footprint."""

    def __init__(self, chunk_size: int = 50000):
        self.chunk_size = chunk_size

    def load_task_data(
        self,
        file_paths: List[Path],
        target_classes: Optional[List[str]] = None,
        max_rows_per_class: Optional[int] = None,
    ) -> pd.DataFrame:
        """Loads data from one or more CSVs, filtering for target classes in a memory-safe stream.

        Args:
            file_paths: List of CSV file paths.
            target_classes: List of canonical class names to retain. If None, all classes loaded.
            max_rows_per_class: Max samples per class to prevent class dominance/OOM.

        Returns:
            pd.DataFrame containing filtered and dtype-optimized data.
        """
        all_chunks: List[pd.DataFrame] = []
        target_classes_set = set(target_classes) if target_classes else None
        class_counters: Dict[str, int] = {}
        if target_classes:
            class_counters = {cls: 0 for cls in target_classes}

        for path in file_paths:
            if not path.exists():
                logger.warning(f"File {path} does not exist, skipping.")
                continue

            logger.info(f"Streaming data from {path.name} in chunks of {self.chunk_size}...")

            # Try common encodings
            encoding_to_use = "utf-8"
            for enc in ["utf-8", "cp1252", "latin1"]:
                try:
                    with open(path, "r", encoding=enc) as f:
                        f.readline()
                    encoding_to_use = enc
                    break
                except UnicodeDecodeError:
                    continue

            chunk_iterator = pd.read_csv(
                path,
                chunksize=self.chunk_size,
                encoding=encoding_to_use,
                low_memory=False,
            )

            for chunk_idx, chunk in enumerate(chunk_iterator):
                # Clean column names
                chunk.columns = [clean_column_name(c) for c in chunk.columns]

                # Identify target column
                label_col = None
                for col in chunk.columns:
                    if col.lower() in TARGET_COLUMN_CANDIDATES:
                        label_col = col
                        break

                if label_col is None:
                    logger.warning(f"No Label column found in chunk {chunk_idx} of {path.name}")
                    continue

                if label_col != "Label":
                    chunk.rename(columns={label_col: "Label"}, inplace=True)

                # Normalize labels
                chunk["Label"] = chunk["Label"].apply(lambda x: normalize_label(str(x)))

                # Filter target classes if specified
                if target_classes_set is not None:
                    chunk = chunk[chunk["Label"].isin(target_classes_set)].copy()

                if chunk.empty:
                    continue

                # Downsample per class if requested
                if max_rows_per_class is not None:
                    selected_parts = []
                    for cls_name, grp in chunk.groupby("Label"):
                        current_count = class_counters.get(cls_name, 0)
                        remaining = max_rows_per_class - current_count
                        if remaining > 0:
                            take_n = min(len(grp), remaining)
                            selected_parts.append(grp.iloc[:take_n])
                            class_counters[cls_name] = current_count + take_n
                    if not selected_parts:
                        if all(cnt >= max_rows_per_class for cnt in class_counters.values()):
                            break
                        continue
                    chunk = pd.concat(selected_parts, ignore_index=True)

                all_chunks.append(chunk)

                # Stop early if all class quotas are filled
                if (
                    max_rows_per_class is not None
                    and target_classes
                    and all(class_counters[c] >= max_rows_per_class for c in target_classes)
                ):
                    logger.info(f"Target sample quotas reached for {target_classes}.")
                    break

        if not all_chunks:
            logger.warning("No matching rows found across given files and target classes.")
            return pd.DataFrame()

        df_combined = pd.concat(all_chunks, ignore_index=True)
        logger.info(f"Successfully loaded {len(df_combined)} rows across {df_combined['Label'].nunique()} classes.")
        return df_combined
