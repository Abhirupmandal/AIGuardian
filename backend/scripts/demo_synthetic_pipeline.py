"""End-to-end synthetic data demonstration runner for AI Guardian."""

from __future__ import annotations

import argparse
import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import get_db_session
from app.explainability import build_explainer
from app.features import FeatureExtractor, NativeNaNAdapter
from app.main import create_app
from app.models_ml import (
    AblationId,
    XGBoostRiskPredictor,
    build_early_prediction_targets,
    select_ablation_features,
)
from app.models_ml.runner import events_to_snapshots
from app.schemas.common import DimensionName, RiskLevel
from app.schemas.snapshot import MetricSnapshotResponse
from app.services.snapshot_service import SnapshotService
from app.synthetic_lab import IncidentCategory, RecoverySpec, ScenarioConfig
from app.synthetic_lab.benchmarks import build_96h_predictive_multiseed_benchmark
from app.synthetic_lab.profiles import generate_scenario_sequence


async def run_demo(allow_sqlite_fallback: bool = False) -> None:
    """Run the 5-scenario end-to-end synthetic demonstration."""
    settings = get_settings()
    headers = {"X-API-Key": settings.api_key}

    print("1. Training XGBoost (Ablation D) on dataset_v3_96h_predictive_multiseed (seed=101)...")
    bm101 = build_96h_predictive_multiseed_benchmark(seeds=(101,))[101]
    extractor = FeatureExtractor()
    tr_snaps = events_to_snapshots(bm101.train_events)
    tr_mat = extractor.extract(tr_snaps)
    tr_ab = select_ablation_features(tr_mat, AblationId.D)
    adapter = NativeNaNAdapter(supports_native_nan=True)
    tr_proc = adapter.fit_transform(tr_ab)
    y_tr = build_early_prediction_targets(bm101.train_labels, horizon_seconds=300)
    xgb_pred = XGBoostRiskPredictor(n_estimators=100, max_depth=3, learning_rate=0.05).fit(
        tr_proc.rows, y_tr, seed=101
    )
    xgb_exp = build_explainer(xgb_pred, seed=101)

    demo_app = create_app()
    pg_engine = create_async_engine(settings.database_url)
    use_pg = False
    try:
        async with pg_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        use_pg = True
    except Exception as exc:
        await pg_engine.dispose()
        if not allow_sqlite_fallback:
            raise RuntimeError(
                f"PostgreSQL connection failed ({type(exc).__name__}: {exc}). "
                "Start aiguardian-postgres or pass --allow-sqlite-fallback."
            ) from exc
        print(
            f"2. PostgreSQL unavailable ({type(exc).__name__}); "
            "explicitly using isolated SQLite in-memory database (--allow-sqlite-fallback)."
        )

    if use_pg:
        print("2. Connected to live PostgreSQL 18 database.")
        factory = async_sessionmaker(bind=pg_engine, class_=AsyncSession, expire_on_commit=False)
        engine_to_dispose = pg_engine
    else:
        sq_engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with sq_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(bind=sq_engine, class_=AsyncSession, expire_on_commit=False)
        engine_to_dispose = sq_engine

    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    demo_app.dependency_overrides[get_db_session] = override_get_db

    end_t = datetime.now(UTC) - timedelta(seconds=5)
    t0 = end_t - timedelta(minutes=45)
    demo_cats = [
        IncidentCategory.NORMAL_OPERATION,
        IncidentCategory.GRADUAL_DATA_DRIFT,
        IncidentCategory.SECURITY_ANOMALY,
        IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
        IncidentCategory.RECOVERY_PERIOD,
    ]

    try:
        async with AsyncClient(
            transport=ASGITransport(app=demo_app),
            base_url="http://testserver",
            headers=headers,
        ) as client:
            for cat in demo_cats:
                slug = f"demo-{cat.value.replace('_', '-')}-{uuid.uuid4().hex[:6]}"
                sys_resp = await client.post(
                    "/api/v1/systems",
                    json={"slug": slug, "name": f"Demo {cat.value}", "model_version": "1.0.0"},
                )
                sys_resp.raise_for_status()
                sys_id = uuid.UUID(sys_resp.json()["id"])

                dims = (
                    []
                    if cat == IncidentCategory.NORMAL_OPERATION
                    else (
                        [DimensionName.DRIFT]
                        if cat == IncidentCategory.GRADUAL_DATA_DRIFT
                        else (
                            [DimensionName.SECURITY]
                            if cat == IncidentCategory.SECURITY_ANOMALY
                            else [
                                DimensionName.DRIFT,
                                DimensionName.PERFORMANCE,
                                DimensionName.OPERATIONAL_HEALTH,
                            ]
                        )
                    )
                )
                cfg = ScenarioConfig(
                    scenario_id=f"demo-{cat.value}",
                    system_id=sys_id,
                    category=cat,
                    start_time=t0,
                    end_time=end_t,
                    step_seconds=60,
                    seed=101,
                    incident_start=None
                    if cat == IncidentCategory.NORMAL_OPERATION
                    else t0 + timedelta(minutes=25),
                    incident_end=None
                    if cat == IncidentCategory.NORMAL_OPERATION
                    else t0 + timedelta(minutes=35),
                    affected_dimensions=dims,
                    severity=RiskLevel.LOW
                    if cat == IncidentCategory.NORMAL_OPERATION
                    else RiskLevel.HIGH,
                    expected_monitoring_behavior=f"Demo scenario {cat.value}.",
                    recovery_characteristics=RecoverySpec(
                        half_life_seconds=180.0, recovery_completion_threshold=0.10
                    ),
                )
                evs, lbs = generate_scenario_sequence(cfg)

                ing_resp = await client.post(
                    "/api/v1/telemetry/ingest",
                    json={"events": [e.model_dump(mode="json") for e in evs]},
                )
                ing_resp.raise_for_status()

                live_snap = await client.post(
                    f"/api/v1/snapshots/evaluate/{sys_id}",
                    json={"window_minutes": 10},
                )
                live_snap.raise_for_status()

                # Evaluate 1-minute sliding windows matching training cadence
                snaps: list[MetricSnapshotResponse] = []
                async with factory() as session:
                    svc = SnapshotService(session)
                    for ev in evs:
                        ms = await svc.evaluate_and_store(
                            system_id=sys_id,
                            window_minutes=10,
                            now=ev.timestamp,
                        )
                        snaps.append(MetricSnapshotResponse.model_validate(ms))
                    await session.commit()

                mat = extractor.extract(snaps)
                ab = select_ablation_features(mat, AblationId.D)
                proc = adapter.transform(ab)

                target_idx = -1
                if cat in (
                    IncidentCategory.GRADUAL_DATA_DRIFT,
                    IncidentCategory.SECURITY_ANOMALY,
                    IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                ):
                    target_idx = min(34, len(snaps) - 1)
                elif cat == IncidentCategory.RECOVERY_PERIOD:
                    target_idx = min(37, len(snaps) - 1)

                snap = snaps[target_idx]
                gt = min(
                    lbs,
                    key=lambda lb: abs(
                        (
                            lb.timestamp.replace(tzinfo=None)
                            - snap.snapshot_timestamp.replace(tzinfo=None)
                        ).total_seconds()
                    ),
                )
                score = xgb_pred.predict_scores([proc.rows[target_idx]])[0]
                lexp = xgb_exp.explain_local(
                    proc.feature_names,
                    ab.rows[target_idx],
                    proc.rows[target_idx],
                    snap,
                    ablation_id="D",
                    alert_threshold=0.50,
                    top_k=5,
                )
                ing_cnt = ing_resp.json()["ingested_count"]
                aff_dims = [d.value for d in gt.affected_dimensions]
                top_feats = [
                    (a.feature_name, round(a.contribution, 4))
                    for a in lexp.model_attribution.top_features[:3]
                ]
                ov_str = (
                    f"{snap.overall_risk_score:.3f}"
                    if snap.overall_risk_score is not None
                    else "None"
                )
                print(
                    f"\n=== {cat.value.upper()} ===\n"
                    f"  Ingested: {ing_cnt} events | Snapshots: {len(snaps)}\n"
                    f"  Ground Truth: phase={gt.incident_phase}, incident={gt.is_system_incident}, "
                    f"severity={gt.severity.value}, affected={aff_dims}\n"
                    f"  5D Snapshot:  overall={ov_str} ({snap.risk_level.value}), "
                    f"quality={snap.data_quality_score:.3f}\n"
                    f"  XGBoost Risk: score={score:.4f}, is_alert={lexp.is_alert}\n"
                    f"  Top Features: {top_feats}\n"
                    f"  Explanation:  {lexp.summary_text}"
                )
    finally:
        await engine_to_dispose.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Guardian synthetic pipeline demonstration")
    parser.add_argument(
        "--allow-sqlite-fallback",
        action="store_true",
        help="Allow fallback to in-memory SQLite if PostgreSQL is unreachable.",
    )
    args = parser.parse_args()
    asyncio.run(run_demo(allow_sqlite_fallback=args.allow_sqlite_fallback))


if __name__ == "__main__":
    main()
