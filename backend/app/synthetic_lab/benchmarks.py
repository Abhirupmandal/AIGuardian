"""Standard reproducible benchmark suites (dataset_v1_24h and dataset_v2_96h_multiseed)."""

import uuid
from datetime import UTC, datetime, timedelta

from app.schemas.common import DimensionName, RiskLevel
from app.synthetic_lab.dataset_builder import DatasetBuilder, SplitConfig, SplitDatasets
from app.synthetic_lab.scenarios import IncidentCategory, RecoverySpec, ScenarioConfig

DEFAULT_BENCHMARK_SEEDS: tuple[int, ...] = (101, 202, 303)
SpecTuple = tuple[str, IncidentCategory, int, int, int | None, int, list[DimensionName], RiskLevel]
PredictiveSpecTuple = tuple[
    str, IncidentCategory, int, int, int | None, int, int, list[DimensionName], RiskLevel
]


def _sc(
    sid: str,
    cat: IncidentCategory,
    seed: int,
    sys_id: uuid.UUID,
    start: datetime,
    end: datetime,
    inc_offset_m: int | None,
    inc_dur_m: int,
    dims: list[DimensionName],
    sev: RiskLevel,
) -> ScenarioConfig:
    inc_start = start + timedelta(minutes=inc_offset_m) if inc_offset_m is not None else None
    inc_end = inc_start + timedelta(minutes=inc_dur_m) if inc_start is not None else None
    return ScenarioConfig(
        scenario_id=sid,
        category=cat,
        seed=seed,
        system_id=sys_id,
        start_time=start,
        end_time=end,
        step_seconds=60,
        incident_start=inc_start,
        incident_end=inc_end,
        affected_dimensions=dims,
        severity=sev,
        expected_monitoring_behavior=f"Benchmark scenario {sid} ({cat.value}).",
        recovery_characteristics=RecoverySpec(recovery_type="exponential", half_life_seconds=300.0),
    )


def build_96h_multiseed_benchmark(
    seeds: tuple[int, ...] = DEFAULT_BENCHMARK_SEEDS,
    split_config: SplitConfig | None = None,
) -> dict[int, SplitDatasets]:
    """Build dataset_v2_96h_multiseed with >=6 distinct incidents in both val and test per seed."""
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("22222222-2222-2222-2222-222222222222")
    cfg = split_config or SplitConfig(
        lookback_window_seconds=900,
        prediction_horizon_seconds=300,
        evaluation_window_seconds=600,
    )
    builder = DatasetBuilder()
    results: dict[int, SplitDatasets] = {}

    for seed in seeds:
        # Train region: 0h -> 67.2h (14 distinct system incidents + 1 quality-only + 1 normal)
        train_specs: list[SpecTuple] = [
            ("tr-00-norm", IncidentCategory.NORMAL_OPERATION, 0, 480, None, 0, [], RiskLevel.LOW),
            (
                "tr-01-gdrift",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                480,
                240,
                30,
                40,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "tr-02-sdrift",
                IncidentCategory.SUDDEN_DATA_DRIFT,
                720,
                240,
                30,
                30,
                [DimensionName.DRIFT],
                RiskLevel.CRITICAL,
            ),
            (
                "tr-03-perf",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                960,
                240,
                30,
                30,
                [DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "tr-04-fair",
                IncidentCategory.FAIRNESS_VIOLATION,
                1200,
                240,
                30,
                30,
                [DimensionName.FAIRNESS],
                RiskLevel.HIGH,
            ),
            (
                "tr-05-sec",
                IncidentCategory.SECURITY_ANOMALY,
                1440,
                240,
                30,
                30,
                [DimensionName.SECURITY],
                RiskLevel.CRITICAL,
            ),
            (
                "tr-06-ops",
                IncidentCategory.OPERATIONAL_DEGRADATION,
                1680,
                240,
                30,
                30,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.HIGH,
            ),
            (
                "tr-07-comb",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                1920,
                240,
                30,
                40,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE, DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
            (
                "tr-08-rec",
                IncidentCategory.RECOVERY_PERIOD,
                2160,
                240,
                30,
                30,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "tr-09-qual",
                IncidentCategory.MISSING_NOISY_DELAYED,
                2400,
                240,
                30,
                40,
                [],
                RiskLevel.LOW,
            ),
            (
                "tr-10-gdrift2",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                2640,
                240,
                30,
                30,
                [DimensionName.DRIFT],
                RiskLevel.MEDIUM,
            ),
            (
                "tr-11-perf2",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                2880,
                240,
                30,
                30,
                [DimensionName.PERFORMANCE],
                RiskLevel.CRITICAL,
            ),
            (
                "tr-12-fair2",
                IncidentCategory.FAIRNESS_VIOLATION,
                3120,
                240,
                30,
                30,
                [DimensionName.FAIRNESS],
                RiskLevel.MEDIUM,
            ),
            (
                "tr-13-sec2",
                IncidentCategory.SECURITY_ANOMALY,
                3360,
                240,
                30,
                30,
                [DimensionName.SECURITY],
                RiskLevel.HIGH,
            ),
            (
                "tr-14-ops2",
                IncidentCategory.OPERATIONAL_DEGRADATION,
                3600,
                240,
                30,
                30,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
            (
                "tr-15-comb2",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                3840,
                180,
                20,
                30,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
        ]

        # Val region: 67.7h (4062m) -> 81.6h (4896m) — 6 distinct incidents
        val_specs: list[SpecTuple] = [
            (
                "va-01-gdrift",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                4065,
                135,
                20,
                25,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "va-02-perf",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                4200,
                135,
                20,
                25,
                [DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "va-03-fair",
                IncidentCategory.FAIRNESS_VIOLATION,
                4335,
                135,
                20,
                25,
                [DimensionName.FAIRNESS],
                RiskLevel.HIGH,
            ),
            (
                "va-04-sec",
                IncidentCategory.SECURITY_ANOMALY,
                4470,
                135,
                20,
                25,
                [DimensionName.SECURITY],
                RiskLevel.CRITICAL,
            ),
            (
                "va-05-ops",
                IncidentCategory.OPERATIONAL_DEGRADATION,
                4605,
                135,
                20,
                25,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.HIGH,
            ),
            (
                "va-06-comb",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                4740,
                150,
                20,
                25,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE, DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
        ]

        # Test region: 82.1h (4926m) -> 96.0h (5760m) — 6 distinct incidents
        test_specs: list[SpecTuple] = [
            (
                "te-01-sdrift",
                IncidentCategory.SUDDEN_DATA_DRIFT,
                4930,
                135,
                20,
                25,
                [DimensionName.DRIFT],
                RiskLevel.CRITICAL,
            ),
            (
                "te-02-perf",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                5065,
                135,
                20,
                25,
                [DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "te-03-fair",
                IncidentCategory.FAIRNESS_VIOLATION,
                5200,
                135,
                20,
                25,
                [DimensionName.FAIRNESS],
                RiskLevel.HIGH,
            ),
            (
                "te-04-sec",
                IncidentCategory.SECURITY_ANOMALY,
                5335,
                135,
                20,
                25,
                [DimensionName.SECURITY],
                RiskLevel.CRITICAL,
            ),
            (
                "te-05-comb",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                5470,
                135,
                20,
                25,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "te-06-rec",
                IncidentCategory.RECOVERY_PERIOD,
                5605,
                155,
                20,
                25,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.HIGH,
            ),
        ]

        scenarios = []
        for idx, (sid, cat, start_m, dur_m, inc_off, inc_dur, dims, sev) in enumerate(
            train_specs + val_specs + test_specs
        ):
            st = base + timedelta(minutes=start_m)
            en = st + timedelta(minutes=dur_m - 1)
            scenarios.append(
                _sc(sid, cat, seed * 100 + idx, sys_id, st, en, inc_off, inc_dur, dims, sev)
            )

        results[seed] = builder.build(scenarios, split_config=cfg)

    return results


def build_96h_predictive_multiseed_benchmark(
    seeds: tuple[int, ...] = DEFAULT_BENCHMARK_SEEDS,
    split_config: SplitConfig | None = None,
) -> dict[int, SplitDatasets]:
    """Build dataset_v3_96h_predictive_multiseed with 5m/10m/15m precursors + sudden + quality."""
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("33333333-3333-3333-3333-333333333333")
    cfg = split_config or SplitConfig(
        lookback_window_seconds=900,
        prediction_horizon_seconds=300,
        evaluation_window_seconds=600,
    )
    builder = DatasetBuilder()
    results: dict[int, SplitDatasets] = {}

    for seed in seeds:
        # Train: 0h -> 67.2h (14 system incidents: 12 precursor + 2 sudden + quality + normal)
        train_specs: list[PredictiveSpecTuple] = [
            (
                "v3-tr-00-norm",
                IncidentCategory.NORMAL_OPERATION,
                0,
                480,
                None,
                0,
                0,
                [],
                RiskLevel.LOW,
            ),
            (
                "v3-tr-01-gdrift",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                480,
                240,
                40,
                30,
                600,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "v3-tr-02-sdrift",
                IncidentCategory.SUDDEN_DATA_DRIFT,
                720,
                240,
                30,
                30,
                0,
                [DimensionName.DRIFT],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-tr-03-perf",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                960,
                240,
                40,
                30,
                900,
                [DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "v3-tr-04-fair",
                IncidentCategory.FAIRNESS_VIOLATION,
                1200,
                240,
                40,
                30,
                600,
                [DimensionName.FAIRNESS],
                RiskLevel.HIGH,
            ),
            (
                "v3-tr-05-sec",
                IncidentCategory.SECURITY_ANOMALY,
                1440,
                240,
                40,
                30,
                300,
                [DimensionName.SECURITY],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-tr-06-ops",
                IncidentCategory.OPERATIONAL_DEGRADATION,
                1680,
                240,
                40,
                30,
                600,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.HIGH,
            ),
            (
                "v3-tr-07-comb",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                1920,
                240,
                45,
                35,
                900,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE, DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-tr-08-rec",
                IncidentCategory.RECOVERY_PERIOD,
                2160,
                240,
                40,
                30,
                300,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "v3-tr-09-qual",
                IncidentCategory.MISSING_NOISY_DELAYED,
                2400,
                240,
                30,
                40,
                0,
                [],
                RiskLevel.LOW,
            ),
            (
                "v3-tr-10-gdrift2",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                2640,
                240,
                40,
                30,
                300,
                [DimensionName.DRIFT],
                RiskLevel.MEDIUM,
            ),
            (
                "v3-tr-11-perf2",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                2880,
                240,
                40,
                30,
                600,
                [DimensionName.PERFORMANCE],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-tr-12-fair2",
                IncidentCategory.FAIRNESS_VIOLATION,
                3120,
                240,
                40,
                30,
                900,
                [DimensionName.FAIRNESS],
                RiskLevel.MEDIUM,
            ),
            (
                "v3-tr-13-sec2",
                IncidentCategory.SECURITY_ANOMALY,
                3360,
                240,
                30,
                30,
                0,
                [DimensionName.SECURITY],
                RiskLevel.HIGH,
            ),
            (
                "v3-tr-14-ops2",
                IncidentCategory.OPERATIONAL_DEGRADATION,
                3600,
                240,
                40,
                30,
                300,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-tr-15-comb2",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                3840,
                180,
                35,
                30,
                600,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
        ]

        # Val: 67.7h (4065m) -> 81.6h (4896m) — 6 precursor/sudden incidents + 1 quality-only block
        val_specs: list[PredictiveSpecTuple] = [
            (
                "v3-va-01-gdrift",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                4065,
                115,
                30,
                20,
                600,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "v3-va-02-perf",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                4180,
                115,
                30,
                20,
                900,
                [DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "v3-va-03-fair",
                IncidentCategory.FAIRNESS_VIOLATION,
                4295,
                115,
                30,
                20,
                300,
                [DimensionName.FAIRNESS],
                RiskLevel.HIGH,
            ),
            (
                "v3-va-04-sec",
                IncidentCategory.SECURITY_ANOMALY,
                4410,
                115,
                30,
                20,
                600,
                [DimensionName.SECURITY],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-va-05-ops",
                IncidentCategory.OPERATIONAL_DEGRADATION,
                4525,
                115,
                25,
                20,
                0,
                [DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.HIGH,
            ),
            (
                "v3-va-06-comb",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                4640,
                130,
                35,
                20,
                900,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE, DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-va-07-qual",
                IncidentCategory.MISSING_NOISY_DELAYED,
                4770,
                120,
                20,
                30,
                0,
                [],
                RiskLevel.LOW,
            ),
        ]

        # Test: 82.1h -> 96.0h — 6 system incidents (5 precursor + 1 sudden) + 1 quality block
        test_specs: list[PredictiveSpecTuple] = [
            (
                "v3-te-01-gdrift",
                IncidentCategory.GRADUAL_DATA_DRIFT,
                4930,
                115,
                30,
                20,
                600,
                [DimensionName.DRIFT],
                RiskLevel.HIGH,
            ),
            (
                "v3-te-02-perf",
                IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
                5045,
                115,
                35,
                20,
                900,
                [DimensionName.PERFORMANCE],
                RiskLevel.HIGH,
            ),
            (
                "v3-te-03-fair",
                IncidentCategory.FAIRNESS_VIOLATION,
                5160,
                115,
                30,
                20,
                300,
                [DimensionName.FAIRNESS],
                RiskLevel.HIGH,
            ),
            (
                "v3-te-04-sec",
                IncidentCategory.SECURITY_ANOMALY,
                5275,
                115,
                30,
                20,
                600,
                [DimensionName.SECURITY],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-te-05-comb",
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
                5390,
                130,
                35,
                20,
                900,
                [DimensionName.DRIFT, DimensionName.PERFORMANCE, DimensionName.OPERATIONAL_HEALTH],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-te-06-sudden",
                IncidentCategory.SUDDEN_DATA_DRIFT,
                5520,
                115,
                25,
                20,
                0,
                [DimensionName.DRIFT],
                RiskLevel.CRITICAL,
            ),
            (
                "v3-te-07-qual",
                IncidentCategory.MISSING_NOISY_DELAYED,
                5635,
                120,
                20,
                30,
                0,
                [],
                RiskLevel.LOW,
            ),
        ]

        scenarios: list[ScenarioConfig] = []
        for idx, (sid, cat, start_m, dur_m, inc_off, inc_dur, pre_sec, dims, sev) in enumerate(
            train_specs + val_specs + test_specs
        ):
            st = base + timedelta(minutes=start_m)
            en = st + timedelta(minutes=dur_m - 1)
            inc_start = st + timedelta(minutes=inc_off) if inc_off is not None else None
            inc_end = inc_start + timedelta(minutes=inc_dur) if inc_start is not None else None
            scenarios.append(
                ScenarioConfig(
                    scenario_id=sid,
                    category=cat,
                    seed=seed * 100 + idx,
                    system_id=sys_id,
                    start_time=st,
                    end_time=en,
                    step_seconds=60,
                    precursor_seconds=pre_sec,
                    incident_start=inc_start,
                    incident_end=inc_end,
                    affected_dimensions=dims,
                    severity=sev,
                    expected_monitoring_behavior=f"Predictive {sid} (precursor={pre_sec}s).",
                    recovery_characteristics=RecoverySpec(
                        recovery_type="exponential", half_life_seconds=300.0
                    ),
                )
            )

        results[seed] = builder.build(scenarios, split_config=cfg)

    return results
