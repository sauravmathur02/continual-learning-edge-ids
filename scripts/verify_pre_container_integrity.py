"""Pre-containerization cryptographic integrity audit script."""

import hashlib
import json
from pathlib import Path

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except Exception:
    PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "models").exists():
    PROJECT_ROOT = Path.cwd()

REGISTRY_PATH = PROJECT_ROOT / "experiments" / "reports" / "checkpoint_registry.json"
PREPROCESSORS = [
    PROJECT_ROOT / "models" / "scalers" / "preprocessor_76_features.joblib",
    PROJECT_ROOT / "models" / "scalers" / "preprocessor_77_features.joblib",
]

EXPECTED_PREPROCESSOR_HASHES = {
    "preprocessor_76_features.joblib": "54f5068eec158465909de474ea4b4174f81e8f882a73dd1f4b1937cee869c5a1",
    "preprocessor_77_features.joblib": "eae4c502682e0bd9a1f0a1097d59204a8d33481d35b7537e3df5465d64c838ff",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def audit():
    print("=== Auditing Preprocessors ===")
    for prep in PREPROCESSORS:
        assert prep.exists(), f"Missing: {prep}"
        h = sha256_file(prep)
        expected = EXPECTED_PREPROCESSOR_HASHES[prep.name]
        assert h == expected, f"Mismatch on {prep.name}: got {h}, expected {expected}"
        print(f"[OK] {prep.name}: {h}")

    print("\n=== Auditing 12 Model Checkpoints ===")
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    assert len(registry) == 12, f"Expected 12 checkpoints, got {len(registry)}"
    for item in registry:
        rel_path = item["rel_path"]
        ckpt_path = PROJECT_ROOT / rel_path
        assert ckpt_path.exists(), f"Missing: {ckpt_path}"
        actual_h = sha256_file(ckpt_path)
        expected_h = item["sha256"]
        assert actual_h == expected_h, f"Mismatch on {item['model_name']} ({item['config']}, seed {item['seed']}): {actual_h} vs {expected_h}"
        print(f"[OK] {item['config']} | {item['model_key']} | seed {item['seed']}: {actual_h}")

    print("\nAll 14 artifacts verified successfully against authoritative registry.")


if __name__ == "__main__":
    audit()

