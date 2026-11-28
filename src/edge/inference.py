"""Safe PyTorch Inference Engine and Checkpoint/Preprocessor Manager."""

import io
import time
import hashlib
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import torch

from src.models.mlp import IDSNet
from src.data.preprocessor import IDSDataPreprocessor
from src.data.schema import clean_column_name, normalize_label
from src.edge.config import (
    PROJECT_ROOT,
    REGISTRY_PATH,
    PREPROCESSOR_76_PATH,
    PREPROCESSOR_77_PATH,
    PREPROCESSOR_META_PATH,
    BENCHMARK_CLASSES,
    GLOBAL_CLASS_TO_IDX,
    GLOBAL_IDX_TO_CLASS,
    DEFAULT_CHECKPOINT_ID,
    MAX_BATCH_ROWS,
    MAX_UPLOAD_SIZE_BYTES,
)


class InferenceEngineError(Exception):
    """Base exception for inference engine errors."""
    pass


class CheckpointNotFoundError(InferenceEngineError):
    """Raised when an unregistered checkpoint ID is requested."""
    pass


class CheckpointIntegrityError(InferenceEngineError):
    """Raised when checkpoint file is missing or SHA-256 verification fails."""
    pass


class FeatureValidationError(InferenceEngineError):
    """Raised when input feature dimensions or column names are invalid."""
    pass


class EdgeInferenceEngine:
    """Thread-safe, lazy-loading inference engine for Continual Learning Edge IDS."""

    def __init__(self, default_checkpoint_id: str = DEFAULT_CHECKPOINT_ID):
        self._lock = threading.Lock()
        self.default_checkpoint_id = default_checkpoint_id

        # Determine device: CPU by default; CUDA only if installed PyTorch actually supports it
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # Load registries and metadata
        self.registry_by_id: Dict[str, Dict[str, Any]] = {}
        self.alias_to_id: Dict[str, str] = {}
        self._init_registry()

        # Cached preprocessors
        self.preprocessor_76: Optional[IDSDataPreprocessor] = None
        self.preprocessor_77: Optional[IDSDataPreprocessor] = None
        self.preprocessor_meta: Dict[str, Any] = {}
        self._init_preprocessors()

        # Cached PyTorch models: checkpoint_id -> IDSNet
        self._models_cache: Dict[str, IDSNet] = {}

        # Warm up default model
        self.get_model(self.default_checkpoint_id)

    def _init_registry(self):
        """Loads and indexes the 12 certified checkpoints from registry."""
        if not REGISTRY_PATH.exists():
            raise FileNotFoundError(f"Checkpoint registry file not found: {REGISTRY_PATH}")

        import json
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry_list = json.load(f)

        for item in registry_list:
            cfg = item["config"]
            m_key = item["model_key"]
            seed = item["seed"]

            # Canonical ID: e.g. "no_port_model_b_seed_42"
            canon_id = f"{cfg}_{m_key}_seed_{seed}"
            self.registry_by_id[canon_id] = item

            # Common aliases
            self.alias_to_id[canon_id] = canon_id
            self.alias_to_id[f"{cfg}/{m_key}/seed_{seed}"] = canon_id
            self.alias_to_id[f"{cfg}/seed_{seed}/{m_key}"] = canon_id
            self.alias_to_id[f"{cfg}_{m_key}_{seed}"] = canon_id

    def resolve_checkpoint_id(self, requested_id: Optional[str]) -> str:
        """Resolves a user-supplied checkpoint ID or alias to its canonical registered ID."""
        if requested_id is None or requested_id.strip() == "":
            return self.default_checkpoint_id

        norm = requested_id.strip().lower()
        if norm in self.alias_to_id:
            return self.alias_to_id[norm]

        # Check if requested matches canonical directly
        if norm in self.registry_by_id:
            return norm

        valid_ids = sorted(list(self.registry_by_id.keys()))
        raise CheckpointNotFoundError(
            f"Unknown checkpoint identifier '{requested_id}'. "
            f"Available registered checkpoints: {valid_ids}"
        )

    def _init_preprocessors(self):
        """Loads and validates both frozen preprocessors."""
        if not PREPROCESSOR_76_PATH.exists() or not PREPROCESSOR_77_PATH.exists():
            raise FileNotFoundError("Frozen preprocessors not found in models/scalers/")

        import json
        if PREPROCESSOR_META_PATH.exists():
            with open(PREPROCESSOR_META_PATH, "r", encoding="utf-8") as f:
                self.preprocessor_meta = json.load(f)

        self.preprocessor_76 = IDSDataPreprocessor.load(PREPROCESSOR_76_PATH)
        self.preprocessor_77 = IDSDataPreprocessor.load(PREPROCESSOR_77_PATH)

        if not self.preprocessor_76.is_frozen or not self.preprocessor_77.is_frozen:
            raise RuntimeError("Exported preprocessors must be permanently frozen!")

    def get_preprocessor_for_config(self, config_tag: str) -> IDSDataPreprocessor:
        """Returns the frozen preprocessor for 'no_port' (76) or 'with_port' (77)."""
        if config_tag == "no_port":
            return self.preprocessor_76
        elif config_tag == "with_port":
            return self.preprocessor_77
        else:
            raise ValueError(f"Unknown config tag '{config_tag}'. Choose 'no_port' or 'with_port'.")

    def get_model(self, checkpoint_id: str) -> IDSNet:
        """Thread-safely retrieves or loads a model checkpoint with SHA-256 verification."""
        canon_id = self.resolve_checkpoint_id(checkpoint_id)

        with self._lock:
            if canon_id in self._models_cache:
                return self._models_cache[canon_id]

            meta = self.registry_by_id[canon_id]
            ckpt_path = Path(meta["rel_path"])
            if not ckpt_path.is_absolute():
                ckpt_path = PROJECT_ROOT / ckpt_path
            if not ckpt_path.exists():
                raise CheckpointIntegrityError(f"Checkpoint file does not exist on disk: {ckpt_path}")

            # Verify complete SHA-256 digest
            h = hashlib.sha256()
            with open(ckpt_path, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            actual_sha = h.hexdigest()

            if actual_sha != meta["sha256"]:
                raise CheckpointIntegrityError(
                    f"SHA-256 mismatch for checkpoint {canon_id}! "
                    f"Expected: {meta['sha256']}, Actual: {actual_sha}"
                )

            # Instantiate IDSNet
            in_dim = meta["input_dim"]
            model = IDSNet(
                input_dim=in_dim,
                hidden_dims=[128, 64, 32],
                num_classes=6,
                dropout_rate=0.2,
                normalization="layer_norm",
            )

            ckpt_dict = torch.load(ckpt_path, map_location=self.device)
            state_dict = ckpt_dict.get("model_state_dict", ckpt_dict)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            self._models_cache[canon_id] = model
            return model

    def get_checkpoint_meta(self, checkpoint_id: str) -> Dict[str, Any]:
        """Returns registry metadata for a checkpoint."""
        canon_id = self.resolve_checkpoint_id(checkpoint_id)
        return self.registry_by_id[canon_id]

    def predict_single(
        self,
        features: Dict[str, Optional[float]],
        checkpoint_id: Optional[str] = None,
    ) -> Tuple[str, int, Dict[str, float], float, str, str]:
        """Performs single-flow intrusion classification."""
        start_time = time.perf_counter()
        canon_id = self.resolve_checkpoint_id(checkpoint_id)
        meta = self.registry_by_id[canon_id]
        cfg_tag = meta["config"]
        preprocessor = self.get_preprocessor_for_config(cfg_tag)
        expected_cols = preprocessor.feature_columns

        # Verify no required columns are completely missing from dict keys
        missing_cols = [c for c in expected_cols if c not in features]
        if missing_cols:
            raise FeatureValidationError(
                f"Missing {len(missing_cols)} required feature columns for {cfg_tag}: {missing_cols[:5]}..."
            )

        # Build 1-row DataFrame preserving exact preprocessor feature order
        ordered_data = {col: [features[col]] for col in expected_cols}
        df_row = pd.DataFrame(ordered_data)

        # Transform using frozen preprocessor (imputes None/NaN/inf with training medians)
        X, _ = preprocessor.transform(df_row)
        if not np.isfinite(X).all():
            raise InferenceEngineError("Transformed feature vector contains non-finite values after imputation.")

        # Inference
        model = self.get_model(canon_id)
        tensor_x = torch.from_numpy(X).to(self.device)

        with torch.inference_mode():
            logits = model(tensor_x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        pred_class = GLOBAL_IDX_TO_CLASS[pred_idx]
        class_probs = {BENCHMARK_CLASSES[i]: float(probs[i]) for i in range(6)}

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return pred_class, pred_idx, class_probs, latency_ms, canon_id, str(self.device)

    def predict_batch_csv(
        self,
        csv_file_bytes: bytes,
        checkpoint_id: Optional[str] = None,
        batch_size: int = 2048,
    ) -> Tuple[Dict[str, Any], float, str, str]:
        """Performs vectorized batch classification from uploaded CSV bytes."""
        start_time = time.perf_counter()

        if len(csv_file_bytes) > MAX_UPLOAD_SIZE_BYTES:
            raise ValueError(
                f"CSV file size ({len(csv_file_bytes) / (1024*1024):.1f} MB) exceeds limit of "
                f"{MAX_UPLOAD_SIZE_BYTES / (1024*1024):.1f} MB"
            )

        canon_id = self.resolve_checkpoint_id(checkpoint_id)
        meta = self.registry_by_id[canon_id]
        cfg_tag = meta["config"]
        preprocessor = self.get_preprocessor_for_config(cfg_tag)
        expected_cols = preprocessor.feature_columns

        # Parse CSV into DataFrame
        try:
            df = pd.read_csv(io.BytesIO(csv_file_bytes), low_memory=False)
        except Exception as e:
            raise ValueError(f"Unable to parse CSV file: {str(e)}")

        if len(df) == 0:
            raise ValueError("Uploaded CSV contains 0 rows.")

        if len(df) > MAX_BATCH_ROWS:
            raise ValueError(f"Uploaded CSV exceeds maximum allowed batch rows ({MAX_BATCH_ROWS:,}).")

        # Clean column names (strip whitespace)
        df.columns = [clean_column_name(c) for c in df.columns]

        # Check for duplicate column names in uploaded CSV
        dup_cols = [c for c in set(df.columns) if list(df.columns).count(c) > 1]
        if "Fwd Header Length.1" in df.columns:
            # Dropping canonical CIC-IDS2017 duplicate column
            df = df.drop(columns=["Fwd Header Length.1"])
            dup_cols = [c for c in dup_cols if c != "Fwd Header Length.1"]

        if dup_cols:
            raise FeatureValidationError(f"Uploaded CSV contains duplicate columns: {dup_cols}")

        # Check for optional ground-truth Label column
        ground_truth_labels: Optional[List[str]] = None
        label_col = next((c for c in df.columns if c.lower() == "label"), None)
        if label_col:
            ground_truth_labels = df[label_col].astype(str).tolist()

        # Verify that all expected model feature columns exist in CSV
        missing_cols = [c for c in expected_cols if c not in df.columns]
        if missing_cols:
            raise FeatureValidationError(
                f"CSV is missing {len(missing_cols)} required feature columns for {cfg_tag}: {missing_cols[:5]}... "
                f"Ensure destination port is included if using 77-feature models."
            )

        # Slice strictly the expected columns in the exact preprocessor order
        df_features = df[expected_cols].copy()

        # Transform using frozen preprocessor
        X, _ = preprocessor.transform(df_features)
        if not np.isfinite(X).all():
            raise InferenceEngineError("Transformed feature matrix contains non-finite values after imputation.")

        # Batch forward passes
        model = self.get_model(canon_id)
        all_probs = []

        with torch.inference_mode():
            for i in range(0, len(X), batch_size):
                batch_x = torch.from_numpy(X[i : i + batch_size]).to(self.device)
                logits = model(batch_x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)

        probs_matrix = np.concatenate(all_probs, axis=0)
        pred_indices = np.argmax(probs_matrix, axis=1)

        # Build response rows
        row_results = []
        pred_distribution = {c: 0 for c in BENCHMARK_CLASSES}

        for idx, (p_idx, p_row) in enumerate(zip(pred_indices, probs_matrix)):
            p_class = GLOBAL_IDX_TO_CLASS[p_idx]
            pred_distribution[p_class] += 1
            row_dict = {
                "row_index": idx,
                "predicted_class": p_class,
                "predicted_class_index": int(p_idx),
                "class_probabilities": {BENCHMARK_CLASSES[c]: round(float(p_row[c]), 4) for c in range(6)},
                "ground_truth_label": ground_truth_labels[idx] if ground_truth_labels else None,
            }
            row_results.append(row_dict)

        total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        avg_latency_ms = round(total_latency_ms / len(df), 4)
        throughput = round(len(df) / (total_latency_ms / 1000.0), 2) if total_latency_ms > 0 else 0.0

        batch_summary = {
            "checkpoint_id": canon_id,
            "total_flows": len(df),
            "predicted_class_distribution": pred_distribution,
            "predictions": row_results,
            "total_latency_ms": total_latency_ms,
            "average_latency_per_flow_ms": avg_latency_ms,
            "throughput_flows_per_sec": throughput,
            "device": str(self.device),
        }

        return batch_summary, total_latency_ms, canon_id, str(self.device)


# Global singleton inference engine instance
engine = EdgeInferenceEngine()

