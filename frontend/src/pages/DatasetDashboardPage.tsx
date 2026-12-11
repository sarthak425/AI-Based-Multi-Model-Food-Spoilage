import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, ClipboardCheck, Database, Download, RefreshCw, ShieldCheck, Thermometer } from "lucide-react";
import {
  API_BASE,
  fetchDatasetStats,
  fetchReviewQueue,
  fetchRslObservations,
  submitManualReview,
  submitRslObservation,
  trainRslRegressor,
} from "../services/api";
import type { DatasetStatsResponse, ReviewQueueItem, StorageObservationsResponse } from "../types/api";

export function DatasetDashboardPage() {
  const [stats, setStats] = useState<DatasetStatsResponse | null>(null);
  const [statsError, setStatsError] = useState<string | null>(null);

  const [queueItems, setQueueItems] = useState<ReviewQueueItem[]>([]);
  const [queueTotal, setQueueTotal] = useState<number>(0);
  const [queueAvailable, setQueueAvailable] = useState<boolean>(false);
  const [queueError, setQueueError] = useState<string | null>(null);

  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [reasonFilter, setReasonFilter] = useState<string>("all");
  const [reviewerId, setReviewerId] = useState<string>("authorized_reviewer");
  const [draftStages, setDraftStages] = useState<Record<string, number>>({});
  const [draftNotes, setDraftNotes] = useState<Record<string, string>>({});
  const [savingId, setSavingId] = useState<string | null>(null);
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null);

  const [rslObs, setRslObs] = useState<StorageObservationsResponse | null>(null);
  const [obsSpecimen, setObsSpecimen] = useState<string>("");
  const [obsCategory, setObsCategory] = useState<string>("tomato");
  const [obsStage, setObsStage] = useState<number>(0);
  const [obsPSpoil, setObsPSpoil] = useState<number>(0.02);
  const [obsTemp, setObsTemp] = useState<number>(10.0);
  const [obsHours, setObsHours] = useState<number>(120.0);
  const [obsEndpoint, setObsEndpoint] = useState<string>("50% surface spoilage onset");
  const [obsFeedback, setObsFeedback] = useState<string | null>(null);
  const [regressorMsg, setRegressorMsg] = useState<string | null>(null);

  const loadAll = async (sFilter = statusFilter, rFilter = reasonFilter) => {
    try {
      const ds = await fetchDatasetStats();
      setStats(ds);
      setStatsError(null);
    } catch (err) {
      setStatsError(err instanceof Error ? err.message : "Failed to load dataset statistics.");
    }

    try {
      const rq = await fetchReviewQueue(sFilter, rFilter, 30, 0);
      setQueueAvailable(rq.available);
      setQueueTotal(rq.total);
      setQueueItems(rq.items);
      setQueueError(null);
    } catch (err) {
      setQueueError(err instanceof Error ? err.message : "Failed to load review queue.");
    }

    try {
      const obs = await fetchRslObservations();
      setRslObs(obs);
    } catch {
      // Optional endpoint fallback
    }
  };

  const handleLogObservation = async () => {
    if (!obsSpecimen.trim()) {
      setObsFeedback("Enter a genuine specimen identifier before logging an endpoint record.");
      return;
    }
    setObsFeedback(null);
    try {
      await submitRslObservation({
        specimen_id: obsSpecimen.trim(),
        food_category: obsCategory,
        predicted_stage: obsStage,
        p_spoil: obsPSpoil,
        storage_temp_celsius: obsTemp,
        observed_remaining_hours: obsHours,
        endpoint_definition: obsEndpoint.trim() || "observed endpoint",
        observer_id: reviewerId.trim() || "research_observer",
        notes: "",
      });
      setObsSpecimen("");
      setObsFeedback("Storage observation recorded cleanly in data/manifests/storage_observations.{json,csv}.");
      const obs = await fetchRslObservations();
      setRslObs(obs);
    } catch (err) {
      setObsFeedback(err instanceof Error ? err.message : "Failed saving storage observation.");
    }
  };

  const handleTrainRegressor = async () => {
    setRegressorMsg(null);
    try {
      const res = await trainRslRegressor();
      if (res.trained) {
        setRegressorMsg(
          `Empirical Ridge regressor cross-validated: MAE=${Number(res.cv_mae_hours).toFixed(2)}h, RMSE=${Number(res.cv_rmse_hours).toFixed(2)}h (n=${res.n_samples}).`,
        );
      } else {
        setRegressorMsg(String(res.message ?? "Insufficient real observations to train empirical regressor."));
      }
      const obs = await fetchRslObservations();
      setRslObs(obs);
    } catch (err) {
      setRegressorMsg(err instanceof Error ? err.message : "Failed regressor training request.");
    }
  };

  useEffect(() => {
    void loadAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSaveReview = async (item: ReviewQueueItem, targetStage: number) => {
    setSavingId(item.image_id);
    setSaveFeedback(null);
    try {
      const res = await submitManualReview({
        image_id: item.image_id,
        reviewed_stage_label: targetStage,
        reviewer_id: reviewerId.trim() || "authorized_reviewer",
        review_notes: draftNotes[item.image_id] ?? "",
      });
      setSaveFeedback(
        `Saved ${res.record.review_status} label Stage ${res.record.reviewed_stage_label} for ${item.image_id} (original manifest unchanged).`,
      );
      await loadAll(statusFilter, reasonFilter);
    } catch (err) {
      setQueueError(err instanceof Error ? err.message : "Failed to save review record.");
    } finally {
      setSavingId(null);
    }
  };

  const splitMeta = stats?.split_summary;
  const datasetMeta = stats?.metadata;
  const revStats = stats?.review_stats;
  const maxStageCount = datasetMeta
    ? Math.max(1, ...Object.values(datasetMeta.four_stage_distribution))
    : 1;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <h1>Dataset Statistics &amp; Stage 1 / Stage 2 Manual Review</h1>
        <p>
          Genuine counts read directly from curated FruQ-DB manifests and non-destructive reviewer
          records (original labels inside <code>splits.csv</code> are never overwritten).
        </p>
      </div>

      {statsError && (
        <div className="banner danger" role="alert">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{statsError}</span>
        </div>
      )}

      {stats?.available && datasetMeta && splitMeta && (
        <>
          <section className="card">
            <h2 className="card-title">
              <Database size={18} />
              Curated Dataset Summary ({String(datasetMeta.provenance?.dataset_name ?? "FruQ-DB")})
            </h2>
            <div className="kpi-grid-4">
              <div className="kpi-box">
                <div className="kpi-label">Curated Unique Images</div>
                <div className="kpi-value">{datasetMeta.final_image_count.toLocaleString()}</div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  From {datasetMeta.total_valid_before_dedup.toLocaleString()} raw images
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Duplicates Removed</div>
                <div className="kpi-value">{datasetMeta.exact_duplicates_removed.toLocaleString()}</div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  {datasetMeta.unique_specimen_clusters} dHash ≤ {datasetMeta.hamming_threshold} clusters
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Class Imbalance Ratio</div>
                <div className="kpi-value">{splitMeta.overall_class_imbalance_ratio.toFixed(2)}×</div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  Max / min stage support
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Reviewed / Pending Queue</div>
                <div className="kpi-value">
                  {revStats ? `${revStats.reviewed_count} / ${revStats.unreviewed_count}` : "—"}
                </div>
                <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                  Approved: {revStats?.approved_count ?? 0} · Corrected: {revStats?.corrected_count ?? 0}
                </div>
              </div>
            </div>

            <div className="grid-2" style={{ marginTop: "1.15rem" }}>
              <div>
                <div style={{ fontSize: "0.86rem", fontWeight: 700, marginBottom: "0.6rem" }}>
                  Four-Stage Class Distribution
                </div>
                {Object.entries(datasetMeta.four_stage_distribution).map(([label, cnt]) => (
                  <div key={label} className="bar-row">
                    <div className="bar-header">
                      <span>{label}</span>
                      <span className="mono">{cnt.toLocaleString()}</span>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${(cnt / maxStageCount) * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>

              <div>
                <div style={{ fontSize: "0.86rem", fontWeight: 700, marginBottom: "0.6rem" }}>
                  Leakage-Free Split Breakdown (seed = {splitMeta.seed})
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Split</th>
                        <th>Images</th>
                        <th>Clusters</th>
                        <th>S0 / S1 / S2 / S3</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(splitMeta.splits).map(([sName, info]) => (
                        <tr key={sName}>
                          <td className="mono" style={{ fontWeight: 700 }}>
                            {sName}
                          </td>
                          <td className="mono">
                            {info.num_images} ({(info.fraction * 100).toFixed(1)}%)
                          </td>
                          <td className="mono">{info.num_groups}</td>
                          <td className="mono">
                            {[0, 1, 2, 3].map((c) => info.class_counts[String(c)] ?? 0).join(" / ")}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div style={{ marginTop: "0.6rem", fontSize: "0.78rem", color: "#15803d", fontWeight: 600 }}>
                  <ShieldCheck size={14} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                  Leakage Checks: group={splitMeta.leakage_checks.group_overlap ?? 0}, sha256=
                  {splitMeta.leakage_checks.sha256_overlap ?? 0}, phash_cluster=
                  {splitMeta.leakage_checks.phash_cluster_overlap ?? 0}
                </div>
              </div>
            </div>
          </section>

          {/* Class-Weighted Loss Experiment Results */}
          {stats.class_weight_comparison && (
            <section className="card">
              <h2 className="card-title">
                Unweighted vs. Inverse-Frequency Class-Weighted CE Comparison (Test Split ={" "}
                {stats.class_weight_comparison.test_samples})
              </h2>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>System</th>
                      <th>Loss Mode</th>
                      <th>Accuracy</th>
                      <th>Macro F1</th>
                      <th>Stage 1 F1</th>
                      <th>Stage 2 F1</th>
                      <th>ECE ↓</th>
                      <th>NLL ↓</th>
                    </tr>
                  </thead>
                  <tbody>
                    {stats.class_weight_comparison.comparison_rows.map((r, i) => (
                      <tr key={`${r.system}-${r.loss_mode}-${i}`}>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {r.system}
                        </td>
                        <td className="mono">{r.loss_mode}</td>
                        <td className="mono">{(r.accuracy * 100).toFixed(2)}%</td>
                        <td className="mono">{(r.macro_f1 * 100).toFixed(2)}%</td>
                        <td className="mono">{(r.stage_1_f1 * 100).toFixed(2)}%</td>
                        <td className="mono">{(r.stage_2_f1 * 100).toFixed(2)}%</td>
                        <td className="mono">{r.ece.toFixed(4)}</td>
                        <td className="mono">{r.nll.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}

      {/* Stage 1 & Stage 2 Manual Review Queue */}
      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.9rem" }}>
          <h2 className="card-title" style={{ marginBottom: 0 }}>
            <ClipboardCheck size={18} />
            Stage 1 &amp; Stage 2 Manual Review Queue ({queueTotal} matching)
          </h2>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <a className="secondary-btn" href={`${API_BASE}/api/review-queue/export?format=csv`} download="manual_review_audit.csv">
              <Download size={14} />
              Export Audit CSV
            </a>
            <a className="secondary-btn" href={`${API_BASE}/api/review-queue/export?format=json`} download="manual_review_audit.json">
              <Download size={14} />
              Export Audit JSON
            </a>
          </div>
        </div>

        <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", alignItems: "center", marginBottom: "1rem" }}>
          <select
            className="field-select"
            aria-label="Filter queue by review status"
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              void loadAll(e.target.value, reasonFilter);
            }}
          >
            <option value="all">All Statuses</option>
            <option value="pending">Pending Only</option>
            <option value="approved">Approved Only</option>
            <option value="corrected">Corrected Only</option>
          </select>

          <select
            className="field-select"
            aria-label="Filter queue by ambiguity reason"
            value={reasonFilter}
            onChange={(e) => {
              setReasonFilter(e.target.value);
              void loadAll(statusFilter, e.target.value);
            }}
          >
            <option value="all">All Ambiguity Triggers</option>
            <option value="model_disagreement">Model Disagreement</option>
            <option value="stage1_or_stage2_reconciled">Stage 1 / Stage 2 Reconciled</option>
            <option value="high_entropy">High Entropy</option>
            <option value="low_confidence">Low Confidence</option>
            <option value="misclassified">Misclassified vs Reconciled</option>
          </select>

          <input
            type="text"
            className="field-input"
            aria-label="Authorized reviewer ID"
            placeholder="Reviewer ID"
            value={reviewerId}
            onChange={(e) => setReviewerId(e.target.value)}
          />

          <button type="button" className="chip-btn" onClick={() => void loadAll()}>
            <RefreshCw size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
            Refresh Queue
          </button>
        </div>

        {saveFeedback && (
          <div className="banner info" role="status" style={{ marginBottom: "0.9rem" }}>
            <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{saveFeedback}</span>
          </div>
        )}

        {queueError && (
          <div className="banner danger" role="alert" style={{ marginBottom: "0.9rem" }}>
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{queueError}</span>
          </div>
        )}

        {!queueAvailable ? (
          <div style={{ color: "var(--text-muted)", fontSize: "0.88rem" }}>
            No review queue CSV generated yet. Run{" "}
            <code>.\.venv\Scripts\python.exe scripts\audit_ambiguity.py</code> to populate candidates.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
            {queueItems.map((item) => {
              const draftStage = draftStages[item.image_id] ?? item.reviewed_stage_label ?? item.original_stage_label;
              return (
                <article
                  key={item.image_id}
                  style={{
                    border: "1px solid var(--border)",
                    borderRadius: 10,
                    padding: "0.9rem",
                    background: "var(--surface-subtle)",
                    display: "flex",
                    gap: "1rem",
                    flexWrap: "wrap",
                    alignItems: "flex-start",
                  }}
                >
                  <img
                    src={`${API_BASE}/api/review-queue/image/${item.image_id}`}
                    alt={`Queue sample ${item.image_filename}`}
                    style={{ width: 96, height: 96, borderRadius: 8, objectFit: "cover", border: "1px solid var(--border-strong)" }}
                  />
                  <div style={{ flex: 1, minWidth: 260 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem" }}>
                      <span className="mono" style={{ fontWeight: 700, fontSize: "0.84rem" }}>
                        {item.image_id} · {item.image_filename} ({item.split})
                      </span>
                      <span className={`tag-pill ${item.review_status === "pending" ? "placeholder" : ""}`}>
                        {item.review_status.toUpperCase()}
                      </span>
                    </div>
                    <div style={{ fontSize: "0.81rem", marginTop: 4 }}>
                      <strong>Dataset Label:</strong> {item.raw_label} → Stage {item.original_stage_label} (prog=
                      {item.progression_score.toFixed(2)}) · <strong>Ensemble:</strong> Stage {item.ensemble_pred_stage}{" "}
                      ({(item.top_confidence * 100).toFixed(1)}%, H={item.fused_entropy_bits.toFixed(3)}b)
                    </div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 3 }}>
                      Models:{" "}
                      {Object.entries(item.individual_predictions)
                        .map(([m, info]) => `${m}=S${info.stage} (${(info.confidence * 100).toFixed(0)}%)`)
                        .join(" · ")}{" "}
                      | Triggers: {item.priority_reasons.join(", ")}
                    </div>

                    <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center", marginTop: "0.6rem" }}>
                      <select
                        className="field-select"
                        aria-label={`Select reviewed stage for ${item.image_id}`}
                        value={draftStage}
                        onChange={(e) =>
                          setDraftStages((prev) => ({ ...prev, [item.image_id]: Number(e.target.value) }))
                        }
                      >
                        <option value={0}>Stage 0: Fresh</option>
                        <option value={1}>Stage 1: Consume Soon</option>
                        <option value={2}>Stage 2: Early Spoilage</option>
                        <option value={3}>Stage 3: Spoiled</option>
                      </select>
                      <input
                        type="text"
                        className="field-input"
                        placeholder="Reviewer notes..."
                        value={draftNotes[item.image_id] ?? item.review_notes}
                        onChange={(e) =>
                          setDraftNotes((prev) => ({ ...prev, [item.image_id]: e.target.value }))
                        }
                        style={{ flex: 1, minWidth: 160 }}
                      />
                      <button
                        type="button"
                        className="secondary-btn"
                        disabled={savingId === item.image_id}
                        onClick={() => void handleSaveReview(item, draftStage)}
                      >
                        {savingId === item.image_id
                          ? "Saving..."
                          : draftStage === item.original_stage_label
                            ? "Approve Original"
                            : "Record Correction"}
                      </button>
                    </div>
                    {item.correction_history.length > 0 && (
                      <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: 4 }}>
                        History ({item.correction_history.length}): last action `{item.correction_history[item.correction_history.length - 1].action}` by{" "}
                        {item.correction_history[item.correction_history.length - 1].reviewer_id}
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Storage Observations & Empirical RSL Calibration Gate */}
      <section className="card">
        <h2 className="card-title">
          <Thermometer size={18} />
          Longitudinal Storage Endpoint Records &amp; Empirical RSL Calibration
        </h2>
        <p style={{ marginTop: 0, fontSize: "0.86rem", color: "var(--text-muted)" }}>
          Record real storage-time observations until quality endpoint to validate heuristic Q10 MAE/RMSE and unlock Ridge regression calibration (requires ≥15 genuine paired records; zero synthetic data is fabricated).
        </p>

        {rslObs && (
          <div className="kpi-grid-4" style={{ marginBottom: "0.9rem" }}>
            <div className="kpi-box">
              <div className="kpi-label">Logged Observations</div>
              <div className="kpi-value">{rslObs.summary.total_records}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Validation Status</div>
              <div className="kpi-value" style={{ fontSize: "0.95rem" }}>{rslObs.summary.validation_status}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Heuristic MAE (h)</div>
              <div className="kpi-value">
                {rslObs.summary.heuristic_validation ? rslObs.summary.heuristic_validation.mae_hours.toFixed(2) : "—"}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Heuristic RMSE (h)</div>
              <div className="kpi-value">
                {rslObs.summary.heuristic_validation ? rslObs.summary.heuristic_validation.rmse_hours.toFixed(2) : "—"}
              </div>
            </div>
          </div>
        )}

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap", alignItems: "center", marginBottom: "0.75rem" }}>
          <input
            type="text"
            className="field-input"
            placeholder="Specimen ID (e.g., tomato_lotA_01)"
            value={obsSpecimen}
            onChange={(e) => setObsSpecimen(e.target.value)}
            style={{ minWidth: 190 }}
          />
          <select className="field-select" aria-label="Observation food category" value={obsCategory} onChange={(e) => setObsCategory(e.target.value)}>
            <option value="generic">generic</option>
            <option value="strawberry">strawberry</option>
            <option value="leafy_greens">leafy_greens</option>
            <option value="banana">banana</option>
            <option value="tomato">tomato</option>
            <option value="cucumber">cucumber</option>
            <option value="bell_pepper">bell_pepper</option>
            <option value="apple">apple</option>
            <option value="citrus">citrus</option>
            <option value="potato">potato</option>
          </select>
          <select className="field-select" aria-label="Observed initial stage" value={obsStage} onChange={(e) => setObsStage(Number(e.target.value))}>
            <option value={0}>Stage 0</option>
            <option value={1}>Stage 1</option>
            <option value={2}>Stage 2</option>
            <option value={3}>Stage 3</option>
          </select>
          <label style={{ fontSize: "0.78rem" }}>
            P_spoil{" "}
            <input type="number" className="field-input" step={0.05} min={0} max={1} value={obsPSpoil} onChange={(e) => setObsPSpoil(Number(e.target.value))} style={{ width: 64 }} />
          </label>
          <label style={{ fontSize: "0.78rem" }}>
            T(°C){" "}
            <input type="number" className="field-input" step={1} value={obsTemp} onChange={(e) => setObsTemp(Number(e.target.value))} style={{ width: 64 }} />
          </label>
          <label style={{ fontSize: "0.78rem" }}>
            Obs Hours{" "}
            <input type="number" className="field-input" step={1} min={0} value={obsHours} onChange={(e) => setObsHours(Number(e.target.value))} style={{ width: 76 }} />
          </label>
          <input
            type="text"
            className="field-input"
            placeholder="Endpoint criteria"
            value={obsEndpoint}
            onChange={(e) => setObsEndpoint(e.target.value)}
            style={{ minWidth: 180 }}
          />
          <button type="button" className="secondary-btn" onClick={() => void handleLogObservation()}>
            Log Endpoint Observation
          </button>
          <button type="button" className="chip-btn" onClick={() => void handleTrainRegressor()}>
            Train Empirical Regressor (Gate ≥15)
          </button>
        </div>

        {obsFeedback && (
          <div className="banner info" style={{ marginBottom: "0.5rem" }}>
            <span>{obsFeedback}</span>
          </div>
        )}
        {regressorMsg && (
          <div className="banner warn" style={{ marginBottom: "0.5rem" }}>
            <span>{regressorMsg}</span>
          </div>
        )}
      </section>
    </div>
  );
}
