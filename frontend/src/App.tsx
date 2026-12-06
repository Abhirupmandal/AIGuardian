import { useCallback, useEffect, useState } from "react";
import { Activity, ShieldAlert } from "lucide-react";
import { apiClient } from "./api/client";
import type {
  AISystem,
  DimensionName,
  MetricSnapshot,
  SyntheticScenario,
} from "./types/api";

const DIMENSIONS: { key: DimensionName; label: string }[] = [
  { key: "drift", label: "Data Drift" },
  { key: "performance", label: "Model Performance" },
  { key: "fairness", label: "Fairness" },
  { key: "security", label: "Security" },
  { key: "operational_health", label: "Operational Health" },
];

const SCENARIOS: { value: SyntheticScenario; label: string }[] = [
  { value: "normal", label: "Normal Baseline" },
  { value: "data_drift", label: "Data Drift Spike" },
  { value: "performance_degradation", label: "Performance Degradation" },
  { value: "fairness_skew", label: "Fairness Skew" },
  { value: "security_incident", label: "Security Incident" },
  { value: "operational_degradation", label: "Operational Degradation" },
  { value: "degraded_quality", label: "Degraded Telemetry Quality" },
];

function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined) return "N/A";
  return `${Math.round(score * 100)}%`;
}

export function App() {
  const [systems, setSystems] = useState<AISystem[]>([]);
  const [selectedSystemId, setSelectedSystemId] = useState<string>("");
  const [scenario, setScenario] = useState<SyntheticScenario>("normal");
  const [latest, setLatest] = useState<MetricSnapshot | null>(null);
  const [history, setHistory] = useState<MetricSnapshot[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSnapshotData = useCallback(async (systemId: string) => {
    try {
      const [latestSnap, hist] = await Promise.all([
        apiClient.getLatestSnapshot(systemId).catch(() => null),
        apiClient.getSnapshotHistory(systemId, 10),
      ]);
      setLatest(latestSnap);
      setHistory(hist.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load snapshots.");
    }
  }, []);

  useEffect(() => {
    apiClient
      .listSystems()
      .then((list) => {
        setSystems(list);
        if (list.length > 0) {
          setSelectedSystemId(list[0].id);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load AI systems.");
      });
  }, []);

  useEffect(() => {
    if (selectedSystemId) {
      void loadSnapshotData(selectedSystemId);
    }
  }, [selectedSystemId, loadSnapshotData]);

  async function handleSeedDemoSystem() {
    setLoading(true);
    setError(null);
    try {
      const created = await apiClient.createSystem({
        slug: `demo-llm-${Date.now().toString().slice(-4)}`,
        name: "Enterprise Support Copilot",
        model_version: "2.1.0",
        environment: "prod",
        risk_tier: "high",
      });
      setSystems((prev) => [created, ...prev]);
      setSelectedSystemId(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create system.");
    } finally {
      setLoading(false);
    }
  }

  async function handleRunSynthetic() {
    if (!selectedSystemId) return;
    setLoading(true);
    setError(null);
    try {
      await apiClient.generateSynthetic({
        system_id: selectedSystemId,
        scenario,
        count: 10,
        seed: Math.floor(Math.random() * 10000),
        evaluate_after_ingest: true,
      });
      await loadSnapshotData(selectedSystemId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Synthetic evaluation failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <ShieldAlert size={28} color="#60a5fa" />
          <div>
            <h1>AI Guardian</h1>
            <p>Continuous Risk Intelligence &amp; Post-Deployment Governance</p>
          </div>
        </div>

        <div className="controls">
          <select
            aria-label="Select AI System"
            value={selectedSystemId}
            onChange={(e) => setSelectedSystemId(e.target.value)}
          >
            {systems.length === 0 && <option value="">No AI systems registered</option>}
            {systems.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name} ({s.model_version})
              </option>
            ))}
          </select>

          <button type="button" onClick={handleSeedDemoSystem} disabled={loading}>
            + Register Demo System
          </button>

          <select
            aria-label="Synthetic Scenario"
            value={scenario}
            onChange={(e) => setScenario(e.target.value as SyntheticScenario)}
          >
            {SCENARIOS.map((sc) => (
              <option key={sc.value} value={sc.value}>
                {sc.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="primary"
            onClick={handleRunSynthetic}
            disabled={loading || !selectedSystemId}
          >
            {loading ? "Evaluating..." : "Simulate & Evaluate"}
          </button>
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <section className="grid-summary">
        <div className="card">
          <h3>Composite Risk Score</h3>
          <div className="metric-big">{formatScore(latest?.overall_risk_score)}</div>
          <span className={`badge badge-${latest?.risk_level ?? "unknown"}`}>
            {latest?.risk_level ?? "unknown"}
          </span>
        </div>

        <div className="card">
          <h3>Data Quality Score</h3>
          <div className="metric-big">
            {latest ? formatScore(latest.data_quality_score) : "N/A"}
          </div>
          <small>
            Missing field hits: {latest?.data_quality_summary.missing_field_occurrences ?? 0}
            {latest?.data_quality_summary.low_quality_warning ? " • Low-Quality Warning" : ""}
          </small>
        </div>

        <div className="card">
          <h3>Evaluated Window</h3>
          <div className="metric-big">{latest?.sample_count ?? 0} events</div>
          <small>
            {latest?.has_degraded_dimensions
              ? "Contains degraded dimension(s)"
              : "All 5 engines healthy"}
          </small>
        </div>
      </section>

      <section className="grid-dimensions">
        {DIMENSIONS.map(({ key, label }) => {
          const summary = latest?.dimension_scores?.[key];
          const details = latest?.dimension_details?.[key];
          return (
            <div className="card" key={key}>
              <h3>{label}</h3>
              <div className="metric-big">{formatScore(summary?.risk_score)}</div>
              <span className={`badge badge-${summary?.severity ?? "unknown"}`}>
                {summary?.severity ?? "unknown"}
              </span>
              {details?.findings && details.findings.length > 0 && (
                <ul className="findings">
                  {details.findings.slice(0, 2).map((f, idx) => (
                    <li key={idx}>{f}</li>
                  ))}
                </ul>
              )}
            </div>
          );
        })}
      </section>

      <section className="card">
        <h3>
          <Activity size={14} style={{ verticalAlign: "middle", marginRight: 6 }} />
          Historical Metric Snapshots
        </h3>
        {history.length === 0 ? (
          <p>No snapshots recorded yet. Register a system and run a simulation to begin.</p>
        ) : (
          <table className="history-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Samples</th>
                <th>Overall Risk</th>
                <th>Level</th>
                <th>Avg Quality</th>
              </tr>
            </thead>
            <tbody>
              {history.map((snap) => (
                <tr key={snap.id}>
                  <td>{new Date(snap.snapshot_timestamp).toLocaleString()}</td>
                  <td>{snap.sample_count}</td>
                  <td>{formatScore(snap.overall_risk_score)}</td>
                  <td>
                    <span className={`badge badge-${snap.risk_level}`}>{snap.risk_level}</span>
                  </td>
                  <td>{formatScore(snap.data_quality_summary.avg_quality_score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}

export default App;
