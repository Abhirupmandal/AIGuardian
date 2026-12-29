"""Operational Health Monitoring using psutil and prometheus-fastapi-instrumentator."""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime
from threading import Lock
from typing import Any

import numpy as np
import psutil
from fastapi import FastAPI, Request, Response
from prometheus_client import CollectorRegistry
from prometheus_fastapi_instrumentator import Instrumentator

from app.core.config import get_settings
from app.engines.normalization import (
    AssessmentStatus,
    StructuredRiskAssessment,
    normalize_operational_risk,
)
from app.schemas.common import DimensionName

logger = logging.getLogger(__name__)


class OperationalTelemetryCollector:
    """Lightweight bounded sliding-window HTTP telemetry collector for operational monitoring."""

    def __init__(self, max_samples: int = 2000) -> None:
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._status_codes: deque[int] = deque(maxlen=max_samples)
        self._lock = Lock()

    def record(self, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self._status_codes.append(int(status_code))
            self._latencies_ms.append(max(0.0, float(latency_ms)))

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            total = len(self._status_codes)
            if total == 0:
                return {"total_requests": 0, "error_5xx_count": 0, "error_rate": 0.0, "p95_ms": 0.0}
            errors = sum(1 for code in self._status_codes if code >= 500)
            latencies = list(self._latencies_ms)
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
        return {
            "total_requests": total,
            "error_5xx_count": errors,
            "error_rate": round(errors / total, 6),
            "p95_ms": round(p95, 3),
        }

    def clear(self) -> None:
        with self._lock:
            self._status_codes.clear()
            self._latencies_ms.clear()


_GLOBAL_COLLECTOR = OperationalTelemetryCollector()


def get_operational_collector() -> OperationalTelemetryCollector:
    """Return the process-wide lightweight operational HTTP telemetry collector."""
    return _GLOBAL_COLLECTOR


def setup_prometheus_instrumentation(app: FastAPI) -> Instrumentator | None:
    """Attach prometheus-fastapi-instrumentator and lightweight HTTP telemetry middleware."""
    settings = get_settings()

    @app.middleware("http")
    async def collect_operational_telemetry(request: Request, call_next: Any) -> Response:
        import time

        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if request.url.path != "/metrics":
                _GLOBAL_COLLECTOR.record(status_code=status_code, latency_ms=elapsed_ms)

    if not settings.prometheus_enabled:
        return None

    instrumentator = Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics"],
        registry=CollectorRegistry(),
    )
    instrumentator.instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)
    return instrumentator


class OperationalMonitor:
    """Evaluates FastAPI HTTP error rate, P95 latency, and psutil CPU/RAM utilization."""

    def __init__(
        self,
        sla_ms: float | None = None,
        include_resource_policy: bool | None = None,
        cpu_threshold: float | None = None,
        ram_threshold: float | None = None,
        resource_weight: float | None = None,
        collector: OperationalTelemetryCollector | None = None,
    ) -> None:
        settings = get_settings()
        self.sla_ms = sla_ms if sla_ms is not None else settings.operational_sla_ms
        self.include_resource_policy = (
            include_resource_policy
            if include_resource_policy is not None
            else settings.operational_include_resource_policy
        )
        self.cpu_threshold = (
            cpu_threshold if cpu_threshold is not None else settings.operational_cpu_threshold
        )
        self.ram_threshold = (
            ram_threshold if ram_threshold is not None else settings.operational_ram_threshold
        )
        self.resource_weight = (
            resource_weight if resource_weight is not None else settings.operational_resource_weight
        )
        self.collector = collector or get_operational_collector()

    def collect_system_resources(self) -> dict[str, float]:
        """Read non-blocking CPU and RAM utilization via psutil."""
        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        return {
            "cpu_percent": round(cpu_pct, 2),
            "cpu_ratio": round(max(0.0, min(1.0, cpu_pct / 100.0)), 4),
            "ram_percent": round(float(vm.percent), 2),
            "ram_ratio": round(max(0.0, min(1.0, float(vm.percent) / 100.0)), 4),
            "ram_available_mb": round(float(vm.available) / (1024 * 1024), 2),
        }

    def evaluate(
        self,
        error_rate: float | None = None,
        p95_ms: float | None = None,
        sla_ms: float | None = None,
    ) -> StructuredRiskAssessment:
        """Compute normalized operational risk using HTTP 5xx rate, P95 latency, and psutil."""
        now = datetime.now(UTC)
        eff_sla = sla_ms if sla_ms is not None else self.sla_ms

        try:
            resources = self.collect_system_resources()
            http_stats = self.collector.snapshot()

            eff_error_rate = (
                error_rate if error_rate is not None else float(http_stats["error_rate"])
            )
            eff_p95_ms = p95_ms if p95_ms is not None else float(http_stats["p95_ms"])

            risk_score = normalize_operational_risk(
                error_rate=eff_error_rate,
                p95_ms=eff_p95_ms,
                sla_ms=eff_sla,
                cpu_ratio=resources["cpu_ratio"],
                ram_ratio=resources["ram_ratio"],
                include_resource_policy=self.include_resource_policy,
                cpu_threshold=self.cpu_threshold,
                ram_threshold=self.ram_threshold,
                resource_weight=self.resource_weight,
            )
        except Exception as exc:
            logger.exception("Operational monitoring failed: %s", exc)
            return StructuredRiskAssessment(
                dimension=DimensionName.OPERATIONAL_HEALTH,
                risk_score=None,
                metric_name="operational_risk",
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"Operational monitoring failed: {exc}"],
            )

        findings: list[str] = []
        if eff_error_rate > 0.01:
            findings.append(f"Elevated HTTP 5xx error rate ({eff_error_rate:.2%}).")
        if eff_p95_ms > eff_sla:
            findings.append(f"P95 latency ({eff_p95_ms:.1f} ms) exceeds SLA ({eff_sla:.1f} ms).")
        if resources["cpu_ratio"] >= self.cpu_threshold:
            findings.append(f"High CPU utilization ({resources['cpu_percent']:.1f}%).")
        if resources["ram_ratio"] >= self.ram_threshold:
            findings.append(f"High RAM utilization ({resources['ram_percent']:.1f}%).")
        if not findings:
            findings.append("FastAPI operational health and resource utilization are within SLA.")

        return StructuredRiskAssessment(
            dimension=DimensionName.OPERATIONAL_HEALTH,
            risk_score=risk_score,
            metric_name="operational_risk",
            metric_value=round(risk_score, 6),
            baseline_value=0.0,
            status=AssessmentStatus.COMPLETED,
            timestamp=now,
            evidence={
                "error_rate": eff_error_rate,
                "p95_ms": eff_p95_ms,
                "sla_ms": eff_sla,
                "total_requests_window": http_stats["total_requests"],
                "cpu_percent": resources["cpu_percent"],
                "ram_percent": resources["ram_percent"],
                "ram_available_mb": resources["ram_available_mb"],
                "include_resource_policy": self.include_resource_policy,
            },
            findings=findings,
            normalization_metadata={
                "formula": "0.5 * error_rate + 0.5 * clip(p95_ms / sla_ms, 0, 1)",
                "sla_ms": eff_sla,
                "include_resource_policy": self.include_resource_policy,
            },
        )
