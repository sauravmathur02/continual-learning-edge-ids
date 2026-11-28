"""Thread-Safe In-Memory Operational Metrics Collector."""

import time
import threading
from typing import Dict, List, Optional
import numpy as np

from src.edge.config import BENCHMARK_CLASSES
from src.edge.schemas import MetricsResponse, LatencyMetrics


class OperationalMetricsCollector:
    """Thread-safe collector for edge inference telemetry."""

    def __init__(self, max_latency_history: int = 10_000):
        self._lock = threading.Lock()
        self._start_time = time.time()
        self._max_history = max_latency_history

        self.total_prediction_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_flows_processed = 0
        self.batch_requests_count = 0
        self.latencies: List[float] = []
        self.predictions_by_class: Dict[str, int] = {c: 0 for c in BENCHMARK_CLASSES}

    def record_success(self, num_flows: int, latency_ms: float, class_counts: Dict[str, int], is_batch: bool = False):
        with self._lock:
            self.total_prediction_requests += 1
            self.successful_requests += 1
            self.total_flows_processed += num_flows
            if is_batch:
                self.batch_requests_count += 1

            self.latencies.append(latency_ms)
            if len(self.latencies) > self._max_history:
                self.latencies.pop(0)

            for c, cnt in class_counts.items():
                if c in self.predictions_by_class:
                    self.predictions_by_class[c] += cnt

    def record_failure(self):
        with self._lock:
            self.total_prediction_requests += 1
            self.failed_requests += 1

    def get_metrics(self) -> MetricsResponse:
        with self._lock:
            uptime = time.time() - self._start_time
            if self.latencies:
                arr = np.array(self.latencies)
                lat = LatencyMetrics(
                    mean_ms=round(float(np.mean(arr)), 3),
                    p50_ms=round(float(np.percentile(arr, 50)), 3),
                    p95_ms=round(float(np.percentile(arr, 95)), 3),
                    max_ms=round(float(np.max(arr)), 3),
                )
            else:
                lat = LatencyMetrics(mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, max_ms=0.0)

            return MetricsResponse(
                total_prediction_requests=self.total_prediction_requests,
                successful_requests=self.successful_requests,
                failed_requests=self.failed_requests,
                total_flows_processed=self.total_flows_processed,
                batch_requests_count=self.batch_requests_count,
                latency=lat,
                predictions_by_class=dict(self.predictions_by_class),
                uptime_seconds=round(uptime, 2),
            )

    def reset(self):
        with self._lock:
            self._start_time = time.time()
            self.total_prediction_requests = 0
            self.successful_requests = 0
            self.failed_requests = 0
            self.total_flows_processed = 0
            self.batch_requests_count = 0
            self.latencies.clear()
            self.predictions_by_class = {c: 0 for c in BENCHMARK_CLASSES}


# Global process-local singleton
global_metrics = OperationalMetricsCollector()

