import type {
  AISystem,
  MetricSnapshot,
  SnapshotHistoryResponse,
  SyntheticScenario,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";
const API_KEY = import.meta.env.VITE_API_KEY ?? "dev-ai-guardian-key-change-me";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": API_KEY,
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const msg = body?.error?.message ?? `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  listSystems: () => request<AISystem[]>("/systems"),

  createSystem: (payload: {
    slug: string;
    name: string;
    model_version: string;
    environment: "dev" | "staging" | "prod";
    risk_tier: "low" | "medium" | "high" | "critical";
  }) =>
    request<AISystem>("/systems", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  generateSynthetic: (payload: {
    system_id: string;
    scenario: SyntheticScenario;
    count: number;
    seed: number;
    evaluate_after_ingest: boolean;
  }) =>
    request<{ ingest: { ingested_count: number; avg_quality_score: number }; snapshot_id: string | null }>(
      "/telemetry/synthetic",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  getLatestSnapshot: (systemId: string) =>
    request<MetricSnapshot>(`/snapshots/${systemId}/latest`),

  getSnapshotHistory: (systemId: string, limit = 20) =>
    request<SnapshotHistoryResponse>(`/snapshots/${systemId}/history?limit=${limit}`),
};
