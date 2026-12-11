import { useState, type ChangeEvent } from "react";
import { AlertTriangle, CheckCircle2, Download, Layers, Thermometer, Trash2, Upload } from "lucide-react";
import { predictBatchSpoilage } from "../services/api";
import type { BatchPredictionResponse, HealthResponse } from "../types/api";

interface BatchPageProps {
  health: HealthResponse | null;
}

function downloadBatchCsv(data: BatchPredictionResponse): void {
  const headers = [
    "filename",
    "status",
    "validation_status",
    "food_probability",
    "error",
    "predicted_stage",
    "predicted_label",
    "equal_weight_stage",
    "methods_agree",
    "confidence_pct",
    "fused_entropy_bits",
    "normalized_uncertainty_pct",
    "review_required",
    "rsl_hours",
    "rsl_days",
    "t_amb_celsius",
    "quality_warnings",
  ];
  const lines = [headers.join(",")];

  for (const item of data.results) {
    const p = item.prediction;
    const isFoodOk = p && p.food_accepted !== false && p.predicted_stage !== null;
    const esc = (v: unknown) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    lines.push(
      [
        esc(item.filename),
        esc(item.status),
        esc(p?.validation_status ?? item.status),
        esc(
          p?.food_validation?.food_probability !== null && p?.food_validation?.food_probability !== undefined
            ? p.food_validation.food_probability.toFixed(4)
            : "",
        ),
        esc(item.error ?? ""),
        esc(isFoodOk ? p.predicted_stage : ""),
        esc(isFoodOk ? p.predicted_label : ""),
        esc(isFoodOk ? p?.equal_weight_prediction?.predicted_stage ?? "" : ""),
        esc(isFoodOk ? p?.ensemble_comparison?.methods_agree ?? "" : ""),
        esc(isFoodOk && p.top_confidence !== null ? (p.top_confidence * 100).toFixed(2) : ""),
        esc(isFoodOk && p.fused_entropy_bits !== null ? p.fused_entropy_bits.toFixed(4) : ""),
        esc(
          isFoodOk && p.fused_entropy_bits !== null
            ? ((p.normalized_uncertainty ?? p.fused_entropy_bits / 2.0) * 100).toFixed(1)
            : "",
        ),
        esc(p ? p.review_required : ""),
        esc(isFoodOk && p.rsl_hours !== null ? p.rsl_hours.toFixed(2) : ""),
        esc(isFoodOk && p.rsl_days != null ? p.rsl_days.toFixed(2) : ""),
        esc(isFoodOk && p.t_amb_celsius !== null ? p.t_amb_celsius.toFixed(1) : ""),
        esc(p?.image_quality?.warnings.map((w) => w.code).join(";") ?? ""),
      ].join(","),
    );
  }

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `spoilsense_batch_predictions_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

export function BatchPage({ health }: BatchPageProps) {
  const [files, setFiles] = useState<File[]>([]);
  const [enableRsl, setEnableRsl] = useState<boolean>(false);
  const [tAmb, setTAmb] = useState<number>(20.0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);

  const onSelectFiles = (e: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(e.target.files ?? []);
    if (picked.length === 0) return;
    setFiles(picked.slice(0, 50));
    setError(null);
    setBatchResult(null);
  };

  const handleRunBatch = async () => {
    if (files.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predictBatchSpoilage(files, enableRsl ? tAmb : null);
      setBatchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <h1>Batch Image Prediction</h1>
        <p>
          Upload multiple RGB food images (up to 50 files). Corrupted or unsupported files are
          reported per row without crashing the rest of the batch.
        </p>
      </div>

      <section className="card">
        <div className="grid-2" style={{ alignItems: "center" }}>
          <div>
            <h2 className="card-title">
              <Layers size={18} />
              Select Batch Files ({files.length} selected)
            </h2>
            <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
              <label className="secondary-btn" htmlFor="batch-file-input">
                <Upload size={15} />
                Choose Multiple Images
              </label>
              <input
                id="batch-file-input"
                type="file"
                multiple
                accept="image/*,.txt"
                onChange={onSelectFiles}
                hidden
              />
              {files.length > 0 && (
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    setFiles([]);
                    setBatchResult(null);
                    setError(null);
                  }}
                >
                  <Trash2 size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                  Clear Selection
                </button>
              )}
            </div>
            {files.length > 0 && (
              <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "0.5rem" }}>
                Ready: {files.map((f) => f.name).slice(0, 5).join(", ")}
                {files.length > 5 ? ` (+${files.length - 5} more)` : ""}
              </div>
            )}
          </div>

          <div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.5rem" }}>
              <input
                id="batch-rsl-toggle"
                type="checkbox"
                checked={enableRsl}
                onChange={(e) => setEnableRsl(e.target.checked)}
              />
              <label htmlFor="batch-rsl-toggle" style={{ fontSize: "0.85rem", fontWeight: 600 }}>
                <Thermometer size={14} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                Apply optional manual T<sub>amb</sub> (°C) for heuristic RSL
              </label>
            </div>
            {enableRsl && (
              <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", marginBottom: "0.65rem" }}>
                <input
                  type="number"
                  className="field-input"
                  step={0.5}
                  value={tAmb}
                  onChange={(e) => setTAmb(Number(e.target.value))}
                  aria-label="Manual ambient temperature for batch RSL"
                  style={{ width: 110 }}
                />
                <span style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  °C (HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED)
                </span>
              </div>
            )}
            <button
              type="button"
              className="primary-btn"
              style={{ marginTop: "0.25rem" }}
              disabled={files.length === 0 || loading || !health?.models_loaded}
              onClick={() => void handleRunBatch()}
            >
              {loading ? <span className="spinner" aria-hidden="true" /> : <Layers size={16} />}
              {loading ? `Processing ${files.length} images...` : "Run Batch Ensemble Analysis"}
            </button>
          </div>
        </div>

        {error && (
          <div className="banner danger" role="alert" style={{ marginTop: "1rem", marginBottom: 0 }}>
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{error}</span>
          </div>
        )}
      </section>

      {batchResult && (
        <>
          <section className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
              <h2 className="card-title" style={{ marginBottom: 0 }}>
                Batch Summary ({batchResult.batch_summary.total_files} files)
              </h2>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => downloadBatchCsv(batchResult)}
              >
                <Download size={14} />
                Export Batch CSV
              </button>
            </div>

            <div className="kpi-grid-4">
              <div className="kpi-box">
                <div className="kpi-label">Food Accepted</div>
                <div className="kpi-value">{batchResult.batch_summary.succeeded}</div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Rejected (Non-Food)</div>
                <div className="kpi-value">{batchResult.batch_summary.rejected_non_food_count ?? 0}</div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Uncertain / Invalid</div>
                <div className="kpi-value">
                  {(batchResult.batch_summary.uncertain_count ?? 0) + batchResult.batch_summary.failed}
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Mean Entropy (Food)</div>
                <div className="kpi-value">
                  {batchResult.batch_summary.mean_entropy_bits !== null
                    ? `${batchResult.batch_summary.mean_entropy_bits.toFixed(3)} b`
                    : "—"}
                </div>
              </div>
            </div>
          </section>

          <section className="card">
            <h3 className="card-title">Per-Image Results</h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Food Gate</th>
                    <th>Ensemble Stage</th>
                    <th>Confidence</th>
                    <th>Uncertainty</th>
                    <th>Equal vs Dyn</th>
                    <th>Heuristic RSL</th>
                    <th>Warnings / Rejection Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.results.map((item, idx) => {
                    const p = item.prediction;
                    const foodOk = item.status === "ok" && p && p.food_accepted !== false && p.predicted_stage !== null;
                    return (
                      <tr key={`${item.filename}-${idx}`}>
                        <td className="mono">{item.filename}</td>
                        <td>
                          {item.status === "ok" ? (
                            <span className="tag-pill" style={{ color: "#15803d" }}>
                              <CheckCircle2 size={12} style={{ verticalAlign: "text-bottom", marginRight: 3 }} />
                              Food Accepted
                            </span>
                          ) : item.status === "rejected" ? (
                            <span className="tag-pill" style={{ background: "#fee2e2", color: "#991b1b" }}>
                              Rejected (Non-Food)
                            </span>
                          ) : item.status === "uncertain" ? (
                            <span className="tag-pill" style={{ background: "#fef3c7", color: "#92400e" }}>
                              Uncertain
                            </span>
                          ) : (
                            <span className="tag-pill placeholder">Error</span>
                          )}
                        </td>
                        <td>
                          {foodOk ? (
                            <span className={`stage-badge stage-${p.predicted_stage}`}>
                              Stage {p.predicted_stage}
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="mono">
                          {foodOk && p.top_confidence !== null ? `${(p.top_confidence * 100).toFixed(1)}%` : "—"}
                        </td>
                        <td className="mono">
                          {foodOk && p.fused_entropy_bits !== null ? `${p.fused_entropy_bits.toFixed(3)}b` : "—"}
                        </td>
                        <td className="mono">
                          {foodOk && p?.ensemble_comparison
                            ? p.ensemble_comparison.methods_agree
                              ? "Agree"
                              : `Eq:${p.ensemble_comparison.equal_weight_stage} vs Dyn:${p.predicted_stage}`
                            : "—"}
                        </td>
                        <td className="mono">
                          {foodOk && p && p.rsl_hours !== null
                            ? `${p.rsl_hours.toFixed(1)}h (${(p.rsl_days ?? p.rsl_hours / 24).toFixed(1)}d)`
                            : foodOk
                              ? "Skipped"
                              : "—"}
                        </td>
                        <td style={{ fontSize: "0.78rem", color: item.error ? "var(--danger-text)" : "var(--text-muted)" }}>
                          {item.error
                            ? item.error
                            : foodOk && p?.review_required
                              ? `Manual Review (${p.review_reason})`
                              : p?.image_quality?.has_warnings
                                ? p.image_quality.warnings.map((w) => w.code).join(", ")
                                : "Clean"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
