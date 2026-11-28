"""Edge Inference Package for Continual Learning Intrusion Detection."""

from src.edge.api import app
from src.edge.inference import engine, EdgeInferenceEngine
from src.edge.metrics import global_metrics

__all__ = ["app", "engine", "EdgeInferenceEngine", "global_metrics"]
