export type DimensionName =
  | "drift"
  | "performance"
  | "fairness"
  | "security"
  | "operational_health";

export type RiskLevel = "low" | "medium" | "high" | "critical" | "unknown";

export type EngineStatus = "ok" | "degraded" | "insufficient_data";

export type SyntheticScenario =
  | "normal"
  | "data_drift"
  | "performance_degradation"
  | "fairness_skew"
  | "security_incident"
  | "operational_degradation"
  | "degraded_quality";

export interface AISystem {
  id: string;
  slug: string;
  name: string;
  model_version: string;
  environment: string;
  risk_tier: string;
  is_active: boolean;
  created_at: string;
}

export interface DimensionScoreSummary {
  risk_score: number | null;
  severity: RiskLevel;
  status: EngineStatus;
  indicator_coverage: number;
  confidence: number | null;
  engine_version: string;
}

export interface DimensionDetail {
  indicators: Record<string, number | null>;
  findings: string[];
}

export interface MetricSnapshot {
  id: string;
  system_id: string;
  schema_version: string;
  calculation_version: string;
  snapshot_timestamp: string;
  window_start: string;
  window_end: string;
  sample_count: number;
  overall_risk_score: number | null;
  risk_level: RiskLevel;
  data_quality_score: number;
  has_degraded_dimensions: boolean;
  missing_dimensions: string[];
  dimension_weights: Record<string, number>;
  dimension_scores: Record<DimensionName, DimensionScoreSummary>;
  dimension_details: Record<DimensionName, DimensionDetail>;
  measurement_availability: Record<string, unknown>;
  normalization_metadata: Record<string, unknown>;
  data_quality_summary: {
    avg_quality_score: number;
    min_quality_score: number;
    missing_field_occurrences: number;
    duplicate_events?: number;
    low_quality_warning?: boolean;
    policy_compliant?: boolean;
    triggered_policies?: string[];
  };
  source_event_ids: string[];
  engine_versions: Record<string, string>;
}

export interface SnapshotHistoryResponse {
  system_id: string;
  total: number;
  items: MetricSnapshot[];
}
