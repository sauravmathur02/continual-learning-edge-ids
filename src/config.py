"""Configuration loader and management module for CL-IDS."""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml
from dataclasses import dataclass, field


def get_project_root() -> Path:
    """Returns the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


@dataclass
class SystemConfig:
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    log_level: str = "INFO"


@dataclass
class PathsConfig:
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    samples_dir: str = "data/samples"
    checkpoints_dir: str = "models/checkpoints"
    scalers_dir: str = "models/scalers"
    results_dir: str = "experiments/results"
    reports_dir: str = "experiments/reports"

    def get_abs_path(self, relative_attr: str) -> Path:
        root = get_project_root()
        rel_path = getattr(self, relative_attr)
        return root / rel_path


@dataclass
class DataConfig:
    target_column: str = "Label"
    chunk_size: int = 50000
    test_size: float = 0.2
    val_size: float = 0.1
    scaler_type: str = "robust"
    remove_duplicates: bool = True
    handle_missing: bool = True
    handle_infinite: bool = True
    leakage_columns: List[str] = field(default_factory=lambda: [
        "Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "External IP"
    ])


@dataclass
class TaskDefinition:
    id: int
    name: str
    labels: List[str]


@dataclass
class EWCConfig:
    lambda_reg: float = 1000.0
    fisher_sample_size: int = 2000
    empirical_fisher: bool = True


@dataclass
class ContinualLearningConfig:
    tasks: Dict[str, TaskDefinition] = field(default_factory=dict)
    global_classes: List[str] = field(default_factory=lambda: [
        "BENIGN", "DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "SSH-Patator"
    ])
    ewc: EWCConfig = field(default_factory=EWCConfig)


@dataclass
class ModelConfig:
    hidden_dims: List[int] = field(default_factory=lambda: [128, 64, 32])
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 128
    epochs_per_task: int = 10
    early_stopping_patience: int = 3


@dataclass
class EdgeConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    inference_device: str = "cpu"
    batch_timeout_ms: int = 50
    max_batch_size: int = 64


@dataclass
class AppConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    continual_learning: ContinualLearningConfig = field(default_factory=ContinualLearningConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    edge: EdgeConfig = field(default_factory=EdgeConfig)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Loads and validates configuration from YAML."""
    if config_path is None:
        root = get_project_root()
        config_path = str(root / "configs" / "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    sys_cfg = SystemConfig(**cfg_dict.get("system", {}))
    paths_cfg = PathsConfig(**cfg_dict.get("paths", {}))
    data_cfg = DataConfig(**cfg_dict.get("data", {}))

    cl_dict = cfg_dict.get("continual_learning", {})
    tasks_dict = {}
    for t_key, t_val in cl_dict.get("tasks", {}).items():
        tasks_dict[t_key] = TaskDefinition(
            id=t_val["id"],
            name=t_val["name"],
            labels=t_val["labels"]
        )
    ewc_cfg = EWCConfig(**cl_dict.get("ewc", {}))
    continual_cfg = ContinualLearningConfig(
        tasks=tasks_dict,
        global_classes=cl_dict.get("global_classes", []),
        ewc=ewc_cfg
    )

    model_cfg = ModelConfig(**cfg_dict.get("model", {}))
    edge_cfg = EdgeConfig(**cfg_dict.get("edge", {}))

    return AppConfig(
        system=sys_cfg,
        paths=paths_cfg,
        data=data_cfg,
        continual_learning=continual_cfg,
        model=model_cfg,
        edge=edge_cfg
    )
