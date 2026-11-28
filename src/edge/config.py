"""Edge Inference Service Configuration and Constants."""

from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# File paths
REGISTRY_PATH = PROJECT_ROOT / "experiments" / "reports" / "checkpoint_registry.json"
SCALERS_DIR = PROJECT_ROOT / "models" / "scalers"
PREPROCESSOR_76_PATH = SCALERS_DIR / "preprocessor_76_features.joblib"
PREPROCESSOR_77_PATH = SCALERS_DIR / "preprocessor_77_features.joblib"
PREPROCESSOR_META_PATH = SCALERS_DIR / "preprocessor_metadata.json"

# Operational Limits
MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_BATCH_ROWS = 100_000

# Canonical Benchmark Classes (Index 0..5)
BENCHMARK_CLASSES: List[str] = [
    "BENIGN",
    "DoS Hulk",
    "PortScan",
    "DDoS",
    "FTP-Patator",
    "SSH-Patator",
]

GLOBAL_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(BENCHMARK_CLASSES)}
GLOBAL_IDX_TO_CLASS: Dict[int, str] = {i: c for i, c in enumerate(BENCHMARK_CLASSES)}

# Default Model Selection (Model B, 76 feats, Seed 42)
DEFAULT_CHECKPOINT_ID = "no_port_model_b_seed_42"

