"""Shared schema enums and helpers."""

from enum import StrEnum


class DimensionName(StrEnum):
    DRIFT = "drift"
    PERFORMANCE = "performance"
    FAIRNESS = "fairness"
    SAFETY = "safety"
    GOVERNANCE = "governance"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class EngineStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    INSUFFICIENT_DATA = "insufficient_data"


class TelemetrySource(StrEnum):
    LIVE = "live"
    SYNTHETIC = "synthetic"


class SyntheticScenario(StrEnum):
    NORMAL = "normal"
    DATA_DRIFT = "data_drift"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    FAIRNESS_SKEW = "fairness_skew"
    SAFETY_INCIDENT = "safety_incident"
    DEGRADED_QUALITY = "degraded_quality"
