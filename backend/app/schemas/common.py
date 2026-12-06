"""Shared schema enums and helpers."""

from enum import StrEnum


class DimensionName(StrEnum):
    DRIFT = "drift"
    PERFORMANCE = "performance"
    FAIRNESS = "fairness"
    SECURITY = "security"
    OPERATIONAL_HEALTH = "operational_health"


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
    CSV_BATCH = "csv_batch"
    JSON_BATCH = "json_batch"


class SyntheticScenario(StrEnum):
    NORMAL = "normal"
    DATA_DRIFT = "data_drift"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    FAIRNESS_SKEW = "fairness_skew"
    SECURITY_INCIDENT = "security_incident"
    OPERATIONAL_DEGRADATION = "operational_degradation"
    DEGRADED_QUALITY = "degraded_quality"
