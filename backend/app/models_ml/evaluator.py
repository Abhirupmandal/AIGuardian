"""Target construction, PR-AUC, Alert Episode coalescing, and one-to-one incident matching."""

from collections import defaultdict
from datetime import datetime, timedelta
from statistics import median

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import average_precision_score

from app.synthetic_lab.scenarios import GroundTruthLabel


class AlertEpisode(BaseModel):
    start_time: datetime
    end_time: datetime
    peak_score: float


class EvaluationMetrics(BaseModel):
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    pr_auc: float
    false_alert_rate_per_hour: float
    early_prediction_count: int
    post_onset_detection_count: int
    early_prediction_rate: float
    early_median_lead_time_seconds: float | None = None
    post_onset_median_delay_seconds: float | None = None
    quality_false_alert_count: int
    recovery_alert_count: int
    median_lead_time_seconds: float | None
    iqr_lead_time_seconds: float | None
    total_incidents: int


def build_early_prediction_targets(
    labels: list[GroundTruthLabel],
    horizon_seconds: int = 300,
) -> list[int]:
    """Build binary early-prediction target y(t) = I[exists tau in (t, t+H]: incident(tau)]."""
    n = len(labels)
    targets: list[int] = [0] * n
    horizon = timedelta(seconds=horizon_seconds)

    for i in range(n):
        t = labels[i].timestamp
        limit = t + horizon
        for j in range(i + 1, n):
            tj = labels[j].timestamp
            if tj > limit:
                break
            if labels[j].is_system_incident:
                targets[i] = 1
                break
    return targets


def compute_pr_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Compute window-level PR-AUC (average precision) over continuous scores."""
    if not y_true or sum(y_true) == 0:
        return 0.0
    return float(average_precision_score(y_true, y_scores))


def coalesce_alert_episodes(
    timestamps: list[datetime],
    y_scores: list[float],
    threshold: float,
    coalesce_gap_seconds: int = 600,
) -> list[AlertEpisode]:
    """Merge consecutive alerts >= threshold within coalesce_gap_seconds into AlertEpisodes."""
    episodes: list[AlertEpisode] = []
    gap = timedelta(seconds=coalesce_gap_seconds)

    for ts, score in zip(timestamps, y_scores, strict=True):
        if score < threshold:
            continue
        if not episodes or (ts - episodes[-1].end_time) > gap:
            episodes.append(AlertEpisode(start_time=ts, end_time=ts, peak_score=score))
        else:
            episodes[-1].end_time = ts
            episodes[-1].peak_score = max(episodes[-1].peak_score, score)
    return episodes


def evaluate_predictions(
    timestamps: list[datetime],
    y_true: list[int],
    y_scores: list[float],
    labels: list[GroundTruthLabel],
    threshold: float,
    horizon_seconds: int = 300,
    coalesce_gap_seconds: int = 600,
) -> EvaluationMetrics:
    """Evaluate continuous scores and thresholded AlertEpisodes via 1-to-1 incident matching."""
    pr_auc = compute_pr_auc(y_true, y_scores)
    episodes = coalesce_alert_episodes(timestamps, y_scores, threshold, coalesce_gap_seconds)

    # Group ground-truth incident intervals by incident_id
    inc_events: dict[str, list[GroundTruthLabel]] = defaultdict(list)
    for lb in labels:
        if lb.is_system_incident and lb.incident_id is not None:
            inc_events[lb.incident_id].append(lb)

    incidents: list[tuple[str, datetime, datetime, datetime]] = []
    for inc_id, evs in sorted(inc_events.items()):
        onset_candidates = [e.timestamp for e in evs if e.incident_phase in ("onset", "active")]
        onset_ts = min(onset_candidates) if onset_candidates else min(e.timestamp for e in evs)
        recover_ts = max(e.timestamp for e in evs)
        early_start = onset_ts - timedelta(seconds=horizon_seconds)
        incidents.append((inc_id, early_start, onset_ts, recover_ts))

    matched_incidents: set[str] = set()
    matched_episodes: set[int] = set()
    lead_times: list[float] = []
    early_count = 0
    post_onset_count = 0

    for inc_id, early_start, onset_ts, recover_ts in incidents:
        for ep_idx, ep in enumerate(episodes):
            if ep_idx in matched_episodes:
                continue
            if ep.start_time <= recover_ts and ep.end_time >= early_start:
                matched_incidents.add(inc_id)
                matched_episodes.add(ep_idx)
                lt = (onset_ts - ep.start_time).total_seconds()
                lead_times.append(lt)
                if lt > 0:
                    early_count += 1
                else:
                    post_onset_count += 1
                break

    tp = len(matched_incidents)
    fn = len(incidents) - tp
    fp = len(episodes) - len(matched_episodes)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    normal_count = sum(1 for lb in labels if not lb.is_system_incident)
    normal_hours = max(normal_count / 60.0, 1e-6)
    far = fp / normal_hours

    quality_timestamps = [lb.timestamp for lb in labels if lb.is_telemetry_quality_event]
    quality_fp = sum(
        1
        for ep_idx, ep in enumerate(episodes)
        if ep_idx not in matched_episodes
        and any(ep.start_time <= qt <= ep.end_time for qt in quality_timestamps)
    )

    recovery_timestamps = [lb.timestamp for lb in labels if lb.incident_phase == "recovery"]
    recovery_alerts = sum(
        1
        for ep in episodes
        if any(ep.start_time <= rt <= ep.end_time for rt in recovery_timestamps)
    )

    med_lt = float(median(lead_times)) if lead_times else None
    early_lts = [lt for lt in lead_times if lt > 0]
    post_delays = [-lt for lt in lead_times if lt <= 0]
    early_med_lt = float(median(early_lts)) if early_lts else None
    post_med_delay = float(median(post_delays)) if post_delays else None

    if len(lead_times) >= 2:
        q75, q25 = np.percentile(lead_times, [75, 25])
        iqr_lt: float | None = float(q75 - q25)
    elif len(lead_times) == 1:
        iqr_lt = 0.0
    else:
        iqr_lt = None

    return EvaluationMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        pr_auc=round(pr_auc, 4),
        false_alert_rate_per_hour=round(far, 4),
        early_prediction_count=early_count,
        post_onset_detection_count=post_onset_count,
        early_prediction_rate=round(early_count / len(incidents), 4) if incidents else 0.0,
        early_median_lead_time_seconds=round(early_med_lt, 2) if early_med_lt is not None else None,
        post_onset_median_delay_seconds=(
            round(post_med_delay, 2) if post_med_delay is not None else None
        ),
        quality_false_alert_count=quality_fp,
        recovery_alert_count=recovery_alerts,
        median_lead_time_seconds=round(med_lt, 2) if med_lt is not None else None,
        iqr_lead_time_seconds=round(iqr_lt, 2) if iqr_lt is not None else None,
        total_incidents=len(incidents),
    )
