"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for AI Guardian backend."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Guardian"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = Field(
        default="postgresql+asyncpg://aiguardian:aiguardian_dev_password@localhost:5432/aiguardian"
    )
    api_key: str = Field(default="dev-ai-guardian-key-change-me")
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    # Tier 1 Telemetry & Risk Normalization configuration
    monitoring_max_batch_rows: int = Field(default=5000, ge=50, le=50000)

    # Data Drift
    drift_ks_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    drift_max_wasserstein: float = Field(default=1.0, gt=0.0)
    drift_js_max: float = Field(default=1.0, gt=0.0)
    drift_min_samples: int = Field(default=10, ge=2)

    # Performance Degradation
    performance_max_drop_tolerance: float = Field(default=0.25, gt=0.0, le=1.0)
    performance_min_samples: int = Field(default=20, ge=5)

    # Fairness
    fairness_max_dp_diff_tolerance: float = Field(default=0.25, gt=0.0, le=1.0)
    fairness_max_eo_diff_tolerance: float = Field(default=0.25, gt=0.0, le=1.0)
    fairness_min_samples: int = Field(default=20, ge=5)

    # Security Anomalies (PyOD)
    security_default_algorithm: str = Field(default="ecod")
    security_contamination: float = Field(default=0.05, gt=0.0, lt=0.5)
    security_min_samples: int = Field(default=10, ge=5)
    security_model_cache_max_size: int = Field(default=64, ge=1, le=1024)

    # Operational Monitoring
    operational_sla_ms: float = Field(default=250.0, gt=0.0)
    operational_include_resource_policy: bool = Field(default=False)
    operational_cpu_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    operational_ram_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    operational_resource_weight: float = Field(default=0.20, ge=0.0, le=1.0)
    prometheus_enabled: bool = Field(default=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
