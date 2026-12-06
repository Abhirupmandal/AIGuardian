"""RiskPredictor protocol, model metadata, and artifact serialization."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import joblib
from pydantic import BaseModel, Field


class RiskPredictor(Protocol):
    """Unified interface for rule-based and ML risk predictors."""

    model_family: str
    supports_native_nan: bool

    def fit(self, X: list[list[float]], y: list[int], seed: int) -> "RiskPredictor": ...

    def predict_scores(self, X: list[list[float]]) -> list[float]: ...


class ModelArtifactMetadata(BaseModel):
    """Reproducible metadata persisted alongside serialized model artifacts."""

    model_family: str
    ablation_id: str
    seed: int
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    alert_threshold: float
    feature_names: list[str]
    manifest_sha256: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def save_model_artifact(
    predictor: RiskPredictor,
    metadata: ModelArtifactMetadata,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Serialize predictor via joblib and metadata via JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    meta_path = output_dir / "metadata.json"
    joblib.dump(predictor, model_path)
    meta_path.write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return model_path, meta_path


def load_model_artifact(model_dir: Path) -> tuple[RiskPredictor, ModelArtifactMetadata]:
    """Load serialized predictor and metadata."""
    predictor: RiskPredictor = joblib.load(model_dir / "model.joblib")
    meta_raw = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata = ModelArtifactMetadata.model_validate(meta_raw)
    return predictor, metadata
