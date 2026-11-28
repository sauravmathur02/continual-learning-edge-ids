"""Continual learning algorithms and metrics for intrusion detection."""

from src.continual.ewc import EWCRegularizer
from src.continual.metrics import ContinualMetricsTracker, compute_classification_metrics
from src.continual.trainer import ContinualTrainer
from src.continual.naive_sequential import NaiveSequentialLearner
from src.continual.ewc_sequential import EWCLearner
from src.continual.lambda_sweep import run_ewc_lambda_validation_sweep

__all__ = [
    "EWCRegularizer",
    "ContinualMetricsTracker",
    "ContinualTrainer",
    "NaiveSequentialLearner",
    "EWCLearner",
    "compute_classification_metrics",
    "run_ewc_lambda_validation_sweep",
]
