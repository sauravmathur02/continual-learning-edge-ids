"""Unit tests for configuration loading and validation."""

import pytest
from pathlib import Path
from src.config import load_config, get_project_root, AppConfig
from src.data.schema import TASK_DEFINITIONS, BENCHMARK_CLASSES


def test_project_root():
    """Verifies project root resolution."""
    root = get_project_root()
    assert root.exists()
    assert (root / "configs" / "config.yaml").exists()


def test_load_default_config():
    """Verifies that config.yaml loads into strongly-typed AppConfig object."""
    cfg = load_config()
    assert isinstance(cfg, AppConfig)

    # System config
    assert cfg.system.seed == 42
    assert cfg.system.device in ["auto", "cuda", "cpu"]

    # Paths config
    assert "data/raw" in cfg.paths.raw_data_dir
    assert "experiments/results" in cfg.paths.results_dir

    # Continual Learning tasks
    assert len(cfg.continual_learning.tasks) == 3
    assert cfg.continual_learning.tasks["task_1"].labels == ["BENIGN", "DoS Hulk"]
    assert cfg.continual_learning.tasks["task_2"].labels == ["BENIGN", "PortScan", "DDoS"]
    assert cfg.continual_learning.tasks["task_3"].labels == ["BENIGN", "FTP-Patator", "SSH-Patator"]

    # EWC parameters
    assert cfg.continual_learning.ewc.lambda_reg == 1000.0
    assert cfg.continual_learning.ewc.fisher_sample_size > 0


def test_schema_task_definitions():
    """Verifies task definition classes match research specifications."""
    assert 1 in TASK_DEFINITIONS
    assert 2 in TASK_DEFINITIONS
    assert 3 in TASK_DEFINITIONS

    assert TASK_DEFINITIONS[1]["classes"] == ["BENIGN", "DoS Hulk"]
    assert TASK_DEFINITIONS[2]["classes"] == ["BENIGN", "PortScan", "DDoS"]
    assert TASK_DEFINITIONS[3]["classes"] == ["BENIGN", "FTP-Patator", "SSH-Patator"]

    assert len(BENCHMARK_CLASSES) == 6

