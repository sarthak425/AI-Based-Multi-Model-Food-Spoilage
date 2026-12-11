import { useMemo, useState } from "react";
import { Download, Eye, History, Trash2, X } from "lucide-react";
import { PredictionDetailsView } from "../components/PredictionDetailsView";
import {
  clearAllHistory,
  deleteHistoryEntry,
  loadPredictionHistory,
  type PredictionHistoryEntry,
} from "../utils/historyStorage";
import { downloadPredictionPdf } from "../utils/pdfReport";

interface HistoryPageProps {
  onHistoryChanged: () => void;
}

export function downloadHistoryCsv(entries: PredictionHistoryEntry[]): void {
  const headers = [
    "id",
    "created_at_iso",
    "filename",
    "predicted_stage",
    "predicted_label",
    "equal_weight_stage",
    "confidence_pct",
    "fused_entropy_bits",
    "normalized_uncertainty_pct",
    "review_required",
    "food_category",
    "t_amb_celsius",
    "rsl_hours",
    "rsl_days",
  ];
  const esc = (v: unknown) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [headers.join(",")];
  for (const item of entries) {
    const p = item.prediction;
    const days =
      p.rsl_days !== undefined && p.rsl_days !== null
        ? p.rsl_days
        : p.rsl_hours !== null
          ? p.rsl_hours / 24.0
          : null;
    lines.push(
      [
        esc(item.id),
        esc(item.createdAtIso),
        esc(p.filename),
        esc(p.predicted_stage),
        esc(p.predicted_label),
        esc(p.equal_weight_prediction?.predicted_stage ?? ""),
        esc(((p.top_confidence ?? 0) * 100).toFixed(2)),
        esc((p.fused_entropy_bits ?? 0).toFixed(4)),
        esc(((p.normalized_uncertainty ?? (p.fused_entropy_bits ?? 0) / 2.0) * 100).toFixed(2)),
        esc(p.review_required),
        esc(p.rsl_assumptions?.food_category ?? "generic"),
        esc(p.t_amb_celsius !== null ? p.t_amb_celsius.toFixed(1) : ""),
        esc(p.rsl_hours !== null ? p.rsl_hours.toFixed(2) : ""),
        esc(days !== null ? days.toFixed(2) : ""),
      ].join(","),
    );
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `spoilsense_history_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

export function HistoryPage({ onHistoryChanged }: HistoryPageProps) {
  const [entries, setEntries] = useState<PredictionHistoryEntry[]>(() => loadPredictionHistory());
  const [stageFilter, setStageFilter] = useState<string>("all");
  const [dateFilter, setDateFilter] = useState<string>("");
  const [selectedEntry, setSelectedEntry] = useState<PredictionHistoryEntry | null>(null);
  const [confirmClear, setConfirmClear] = useState<boolean>(false);

  const filtered = useMemo(() => {
    return entries.filter((e) => {
      if (stageFilter !== "all" && String(e.prediction.predicted_stage) !== stageFilter) {
        return false;
      }
      if (dateFilter && !e.createdAtIso.startsWith(dateFilter)) {
        return false;
      }
      return true;
    });
  }, [entries, stageFilter, dateFilter]);

  const handleDelete = (id: string) => {
    const next = deleteHistoryEntry(id);
    setEntries(next);
    if (selectedEntry?.id === id) setSelectedEntry(null);
    onHistoryChanged();
  };

  const handleConfirmClear = () => {
    const next = clearAllHistory();
    setEntries(next);
    setSelectedEntry(null);
    setConfirmClear(false);
    onHistoryChanged();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <h1>Prediction History</h1>
        <p>
          Browser-local history stored in <code>localStorage</code> (maximum 50 recent entries; no
          external database required). Inspect full results, filter by date or stage, and export PDFs.
        </p>
      </div>

      {/* Filters & Clear Controls */}
      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
          <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", alignItems: "center" }}>
            <label style={{ fontSize: "0.82rem", fontWeight: 600 }}>
              Stage:{" "}
              <select
                className="field-select"
                aria-label="Filter prediction history by spoilage stage"
                value={stageFilter}
                onChange={(e) => setStageFilter(e.target.value)}
              >
                <option value="all">All Stages</option>
                <option value="0">Stage 0 — Fresh</option>
                <option value="1">Stage 1 — Consume Soon</option>
                <option value="2">Stage 2 — Early Spoilage</option>
                <option value="3">Stage 3 — Spoiled</option>
              </select>
            </label>

            <label style={{ fontSize: "0.82rem", fontWeight: 600 }}>
              Date:{" "}
              <input
                type="date"
                className="field-input"
                aria-label="Filter prediction history by date"
                value={dateFilter}
                onChange={(e) => setDateFilter(e.target.value)}
              />
            </label>

            {(stageFilter !== "all" || dateFilter !== "") && (
              <button
                type="button"
                className="chip-btn"
                onClick={() => {
                  setStageFilter("all");
                  setDateFilter("");
                }}
              >
                Reset Filters
              </button>
            )}
          </div>

          {entries.length > 0 && (
            <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => downloadHistoryCsv(filtered)}
              >
                <Download size={13} />
                Export History CSV
              </button>
              {confirmClear ? (
                <>
                  <span style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--danger-text)" }}>
                    Delete all {entries.length} records?
                  </span>
                  <button type="button" className="danger-btn" onClick={handleConfirmClear}>
                    Confirm Clear All
                  </button>
                  <button type="button" className="chip-btn" onClick={() => setConfirmClear(false)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button type="button" className="danger-btn" onClick={() => setConfirmClear(true)}>
                  <Trash2 size={13} />
                  Clear History
                </button>
              )}
            </div>
          )}
        </div>
      </section>

      {selectedEntry && (
        <section className="card" style={{ borderColor: "var(--accent)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.9rem" }}>
            <h2 className="card-title" style={{ marginBottom: 0 }}>
              Saved Prediction Detail — {selectedEntry.prediction.filename}
            </h2>
            <button type="button" className="chip-btn" onClick={() => setSelectedEntry(null)}>
              <X size={14} style={{ verticalAlign: "text-bottom", marginRight: 3 }} />
              Close Detail
            </button>
          </div>
          <PredictionDetailsView result={selectedEntry.prediction} createdAtIso={selectedEntry.createdAtIso} />
        </section>
      )}

      {filtered.length === 0 ? (
        <div className="card" style={{ textAlign: "center", padding: "2.25rem", color: "var(--text-muted)" }}>
          <History size={28} style={{ opacity: 0.7, marginBottom: "0.45rem" }} />
          <div style={{ fontWeight: 600, color: "var(--text)" }}>No Saved History Matches</div>
          <p style={{ margin: "0.3rem auto 0", fontSize: "0.88rem" }}>
            {entries.length === 0
              ? "Analyze an image in the Analyzer tab to automatically record predictions here."
              : "Adjust your stage or date filter to see stored entries."}
          </p>
        </div>
      ) : (
        <section className="card">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Image</th>
                  <th>Timestamp</th>
                  <th>Filename</th>
                  <th>Stage</th>
                  <th>Confidence</th>
                  <th>Uncertainty</th>
                  <th>Heuristic RSL</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((entry) => {
                  const p = entry.prediction;
                  const days =
                    p.rsl_days !== undefined && p.rsl_days !== null
                      ? p.rsl_days
                      : p.rsl_hours !== null
                        ? p.rsl_hours / 24.0
                        : null;
                  return (
                    <tr key={entry.id}>
                      <td>
                        {entry.thumbnailDataUrl ? (
                          <img
                            src={entry.thumbnailDataUrl}
                            alt={p.filename}
                            style={{ width: 44, height: 44, borderRadius: 6, objectFit: "cover", border: "1px solid var(--border)" }}
                          />
                        ) : (
                          "—"
                        )}
                      </td>
                      <td style={{ fontSize: "0.8rem" }}>{new Date(entry.createdAtIso).toLocaleString()}</td>
                      <td className="mono">{p.filename}</td>
                      <td>
                        <span className={`stage-badge stage-${p.predicted_stage}`}>Stage {p.predicted_stage}</span>
                      </td>
                      <td className="mono">{((p.top_confidence ?? 0) * 100).toFixed(1)}%</td>
                      <td className="mono">
                        {(p.fused_entropy_bits ?? 0).toFixed(3)}b
                        {p.review_required ? " (Review)" : ""}
                      </td>
                      <td className="mono">
                        {p.rsl_hours !== null && days !== null
                          ? `${p.rsl_hours.toFixed(1)}h / ${days.toFixed(2)}d`
                          : "Visual-only"}
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: "0.35rem" }}>
                          <button
                            type="button"
                            className="chip-btn"
                            onClick={() => setSelectedEntry(entry)}
                            aria-label={`Open prediction details for ${p.filename}`}
                          >
                            <Eye size={13} style={{ verticalAlign: "text-bottom", marginRight: 3 }} />
                            Open
                          </button>
                          <button
                            type="button"
                            className="chip-btn"
                            onClick={() => downloadPredictionPdf(p, entry.createdAtIso)}
                            aria-label={`Download PDF report for ${p.filename}`}
                          >
                            <Download size={13} />
                          </button>
                          <button
                            type="button"
                            className="danger-btn"
                            onClick={() => handleDelete(entry.id)}
                            aria-label={`Delete history entry ${p.filename}`}
                          >
                            <Trash2 size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
