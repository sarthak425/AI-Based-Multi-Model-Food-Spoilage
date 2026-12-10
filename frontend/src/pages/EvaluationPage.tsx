import { useState } from "react";
import { Activity, BarChart3, Cpu, FileCheck2, Flame, GitCompare, Layers, ShieldCheck } from "lucide-react";
import type { EvaluationResponse, HealthResponse, SystemEvalMetrics } from "../types/api";

interface EvaluationPageProps {
  health: HealthResponse | null;
  evalData: EvaluationResponse | null;
  evalError: string | null;
}

const CHART_COLORS = {
  accuracy: "#0f6b47",
  macro_precision: "#2563eb",
  macro_recall: "#d97706",
  macro_f1: "#7c3aed",
};

function ModelComparisonBarChart({ systems }: { systems: Record<string, SystemEvalMetrics> }) {
  const entries = Object.entries(systems);
  if (entries.length === 0) return null;

  const width = 760;
  const height = 270;
  const pad = { top: 20, right: 20, bottom: 72, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const groupW = plotW / entries.length;
  const metricsKeys: Array<keyof typeof CHART_COLORS> = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
  ];
  const barW = Math.min(18, (groupW - 16) / metricsKeys.length);

  return (
    <div>
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", marginBottom: "0.5rem", fontSize: "0.8rem" }}>
        {metricsKeys.map((k) => (
          <span key={k} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 11, height: 11, borderRadius: 2, background: CHART_COLORS[k], display: "inline-block" }} />
            {k.replace("_", " ")}
          </span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        role="img"
        aria-label="Grouped bar chart comparing Accuracy, Macro Precision, Macro Recall, and Macro F1 across models and ensembles"
      >
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = pad.top + (1 - tick) * plotH;
          return (
            <g key={tick}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#e3e8e2" />
              <text x={8} y={y + 4} fontSize="10" fill="#526158">
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {entries.map(([name, m], gIdx) => {
          const startX = pad.left + gIdx * groupW + (groupW - barW * metricsKeys.length) / 2;
          return (
            <g key={name}>
              {metricsKeys.map((mk, mIdx) => {
                const val = Number(m[mk] ?? 0);
                const barH = Math.max(2, val * plotH);
                const x = startX + mIdx * barW;
                const y = pad.top + plotH - barH;
                return (
                  <rect key={mk} x={x} y={y} width={barW - 2} height={barH} rx="2" fill={CHART_COLORS[mk]}>
                    <title>{`${name} ${mk}: ${(val * 100).toFixed(2)}%`}</title>
                  </rect>
                );
              })}
              <text
                x={pad.left + gIdx * groupW + groupW / 2}
                y={height - pad.bottom + 15}
                textAnchor="middle"
                fontSize="9.5"
                fill="#121c17"
              >
                {name.replace("_ensemble", "").replace("_", " ")}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function LatencyBarChart({
  gpuLatency,
  cpuLatency,
}: {
  gpuLatency?: Record<string, { mean_ms: number; p95_ms: number }>;
  cpuLatency?: Record<string, { mean_ms: number; p95_ms: number }>;
}) {
  const keys = Object.keys(gpuLatency ?? cpuLatency ?? {});
  if (keys.length === 0) return null;
  const maxMs = Math.max(
    10,
    ...keys.map((k) => gpuLatency?.[k]?.mean_ms ?? 0),
    ...keys.map((k) => cpuLatency?.[k]?.mean_ms ?? 0),
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem" }}>
      {keys.map((k) => {
        const gpuVal = gpuLatency?.[k]?.mean_ms;
        const cpuVal = cpuLatency?.[k]?.mean_ms;
        return (
          <div key={k}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.81rem", marginBottom: 3 }}>
              <span className="mono" style={{ fontWeight: 600 }}>
                {k}
              </span>
              <span className="mono" style={{ color: "var(--text-muted)" }}>
                {gpuVal !== undefined ? `CUDA: ${gpuVal.toFixed(1)}ms` : ""}
                {cpuVal !== undefined ? ` · CPU: ${cpuVal.toFixed(1)}ms` : ""}
              </span>
            </div>
            {gpuVal !== undefined && (
              <div className="bar-track" style={{ height: 7, marginBottom: 3 }}>
                <div
                  className="bar-fill"
                  style={{ width: `${Math.min(100, (gpuVal / maxMs) * 100)}%`, background: "#0f6b47" }}
                />
              </div>
            )}
            {cpuVal !== undefined && (
              <div className="bar-track" style={{ height: 7 }}>
                <div
                  className="bar-fill"
                  style={{ width: `${Math.min(100, (cpuVal / maxMs) * 100)}%`, background: "#d97706" }}
                />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function EvaluationPage({ health, evalData, evalError }: EvaluationPageProps) {
  const report = evalData?.available ? evalData.report : null;
  const systemKeys = report ? Object.keys(report.systems) : [];
  const [selectedCmSystem, setSelectedCmSystem] = useState<string>("calibrated_dynamic_ensemble");

  const activeCmKey = report && report.systems[selectedCmSystem] ? selectedCmSystem : systemKeys[0];
  const activeCm = report && activeCmKey ? report.systems[activeCmKey].confusion_matrix : null;
  const stageLabels = ["Stage 0", "Stage 1", "Stage 2", "Stage 3"];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <h1>Models &amp; Experimental Evaluation</h1>
        <p>
          Software-only RGB evaluation results loaded strictly from saved backend artifacts
          (no placeholder or guessed metrics).
        </p>
      </div>

      {/* Architecture Specs */}
      <section className="card">
        <h2 className="card-title">
          <Layers size={18} />
          Ensemble Backbones (Dropout = 0.35, 4 Canonical Stages)
        </h2>
        <div className="grid-3">
          {(health?.backbones ?? [
            { name: "efficientnet_b0", feature_dim: 1280, total_params: 4012672, trainable_params: 4012672 },
            { name: "mobilenet_v2", feature_dim: 1280, total_params: 2228996, trainable_params: 2228996 },
            { name: "densenet121", feature_dim: 1024, total_params: 6957956, trainable_params: 6957956 },
          ]).map((b) => (
            <div key={b.name} className="kpi-box">
              <div className="kpi-label">{b.name}</div>
              <div className="kpi-value">{b.total_params ? b.total_params.toLocaleString() : "—"}</div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                Feature dim: {b.feature_dim}-D → 7×7 map → 4 logits
              </div>
            </div>
          ))}
        </div>
      </section>

      {evalError && (
        <div className="banner danger" role="alert">
          <span>Unable to query /api/evaluation: {evalError}</span>
        </div>
      )}

      {!report ? (
        <section className="card">
          <h2 className="card-title">
            <FileCheck2 size={18} />
            No Evaluation Report Available Yet
          </h2>
          <p style={{ color: "var(--text-muted)", marginTop: 0 }}>
            {evalData?.message ??
              "Curate the dataset, train all three backbones, and run evaluation to populate empirical test metrics here."}
          </p>
          <pre
            style={{
              background: "var(--surface-subtle)",
              border: "1px solid var(--border)",
              borderRadius: 10,
              padding: "1rem",
              overflowX: "auto",
              fontSize: "0.82rem",
              margin: 0,
            }}
          >{`# 1. Train EfficientNetB0, MobileNetV2, and DenseNet121
.\\.venv\\Scripts\\python.exe scripts\\train_backbone.py --config configs\\default.yaml --splits data\\manifests\\splits.csv --backbone all

# 2. Reproduce held-out test evaluation, calibration, Grad-CAM++ & latency suite
.\\.venv\\Scripts\\python.exe scripts\\run_reproducible_eval.py --config configs\\default.yaml --splits data\\manifests\\splits.csv`}</pre>
        </section>
      ) : (
        <>
          {/* Interactive Bar Chart + Table */}
          <section className="card">
            <h2 className="card-title">
              <BarChart3 size={18} />
              Model &amp; Ensemble Comparison Chart ({report.uncertainty_diagnostics.num_samples} Held-Out Test Images)
            </h2>
            <ModelComparisonBarChart systems={report.systems} />
          </section>

          <section className="card">
            <h2 className="card-title">
              <FileCheck2 size={18} />
              Untouched Test Partition Metrics Table
            </h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>System</th>
                    <th>Accuracy</th>
                    <th>Macro P</th>
                    <th>Macro R</th>
                    <th>Macro F1</th>
                    <th>ROC-AUC (OvR)</th>
                    <th>ECE ↓</th>
                    <th>Brier ↓</th>
                    <th>NLL ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.systems).map(([name, m]) => (
                    <tr key={name}>
                      <td className="mono" style={{ fontWeight: 700 }}>
                        {name}
                      </td>
                      <td className="mono">{(m.accuracy * 100).toFixed(2)}%</td>
                      <td className="mono">{(m.macro_precision * 100).toFixed(2)}%</td>
                      <td className="mono">{(m.macro_recall * 100).toFixed(2)}%</td>
                      <td className="mono">{(m.macro_f1 * 100).toFixed(2)}%</td>
                      <td className="mono">
                        {m.roc_auc_macro_ovr !== null ? m.roc_auc_macro_ovr.toFixed(4) : "N/A"}
                      </td>
                      <td className="mono">{m.calibration.ece.toFixed(4)}</td>
                      <td className="mono">{m.calibration.brier_score.toFixed(4)}</td>
                      <td className="mono">{m.calibration.nll.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Confusion Matrix & Equal-vs-Dynamic Diagnostics */}
          <div className="grid-2">
            <section className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.75rem" }}>
                <h3 className="card-title" style={{ marginBottom: 0 }}>
                  Confusion Matrix (Held-Out Test)
                </h3>
                <select
                  className="field-select"
                  aria-label="Select model confusion matrix"
                  value={activeCmKey}
                  onChange={(e) => setSelectedCmSystem(e.target.value)}
                >
                  {systemKeys.map((k) => (
                    <option key={k} value={k}>
                      {k}
                    </option>
                  ))}
                </select>
              </div>
              {activeCm && (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>True \ Pred</th>
                        {stageLabels.map((lbl) => (
                          <th key={lbl}>{lbl}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeCm.map((row, rIdx) => {
                        const rowSum = Math.max(1, row.reduce((a, b) => a + b, 0));
                        return (
                          <tr key={rIdx}>
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {stageLabels[rIdx]}
                            </td>
                            {row.map((val, cIdx) => {
                              const alpha = (val / rowSum) * 0.45;
                              return (
                                <td
                                  key={cIdx}
                                  className="cm-cell"
                                  style={{
                                    background:
                                      rIdx === cIdx
                                        ? `rgba(15, 107, 71, ${Math.max(0.08, alpha)})`
                                        : val > 0
                                          ? `rgba(217, 119, 6, ${Math.max(0.06, alpha)})`
                                          : "transparent",
                                  }}
                                >
                                  {val}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section className="card">
              <h3 className="card-title">
                <GitCompare size={17} />
                Equal-Weight vs. Dynamic Fusion &amp; Disagreement
              </h3>
              <div className="bar-row">
                <div className="bar-header">
                  <span>Inter-Model Disagreement Rate</span>
                  <span className="mono">{(report.uncertainty_diagnostics.disagreement_rate * 100).toFixed(2)}%</span>
                </div>
              </div>
              <div className="bar-row">
                <div className="bar-header">
                  <span>Lowest-Entropy Model Wrong on Disagreement</span>
                  <span className="mono">
                    {(report.uncertainty_diagnostics.dominant_lowest_entropy_wrong_rate_on_disagreement * 100).toFixed(2)}%
                  </span>
                </div>
              </div>
              {report.uncertainty_diagnostics.equal_vs_dynamic_comparison && (
                <div className="kpi-grid" style={{ marginTop: "0.75rem" }}>
                  <div className="kpi-box">
                    <div className="kpi-label">Agreement Rate</div>
                    <div className="kpi-value">
                      {(report.uncertainty_diagnostics.equal_vs_dynamic_comparison.agreement_rate * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Dyn-Only Wins</div>
                    <div className="kpi-value">
                      {report.uncertainty_diagnostics.equal_vs_dynamic_comparison.dynamic_only_correct}
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Equal-Only Wins</div>
                    <div className="kpi-value">
                      {report.uncertainty_diagnostics.equal_vs_dynamic_comparison.equal_only_correct}
                    </div>
                  </div>
                </div>
              )}
            </section>
          </div>

          {/* Calibration & Latency */}
          <div className="grid-2">
            {report.calibration_analysis && (
              <section className="card">
                <h2 className="card-title">
                  <ShieldCheck size={18} />
                  Temperature Calibration &amp; Entropy Correlation
                </h2>
                <div className="preset-row" style={{ marginBottom: "0.9rem" }}>
                  {Object.entries(report.calibration_analysis.temperatures).map(([name, t]) => (
                    <span key={name} className="tag-pill mono">
                      {name}: T = {t.toFixed(3)}
                    </span>
                  ))}
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Strategy</th>
                        <th>Acc</th>
                        <th>ECE ↓</th>
                        <th>NLL ↓</th>
                        <th>Entropy ρ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(report.calibration_analysis.fusion_comparison).map(([name, s]) => (
                        <tr key={name}>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {name}
                          </td>
                          <td className="mono">{(s.accuracy * 100).toFixed(1)}%</td>
                          <td className="mono">{s.ece.toFixed(4)}</td>
                          <td className="mono">{s.nll.toFixed(4)}</td>
                          <td className="mono">
                            {s.entropy_accuracy?.spearman_entropy_vs_correctness != null
                              ? s.entropy_accuracy.spearman_entropy_vs_correctness.toFixed(3)
                              : "N/A"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {(report.benchmarks_batch1 || report.benchmarks_batch1_cpu) && (
              <section className="card">
                <h3 className="card-title">
                  <Cpu size={17} />
                  Batch=1 Inference Latency Chart (CUDA vs CPU ms)
                </h3>
                <LatencyBarChart
                  gpuLatency={report.benchmarks_batch1?.latency_ms}
                  cpuLatency={report.benchmarks_batch1_cpu?.latency_ms}
                />
              </section>
            )}
          </div>

          {/* Grad-CAM++ Faithfulness Results */}
          {report.gradcam_verification && (
            <section className="card">
              <h2 className="card-title">
                <Flame size={18} />
                Grad-CAM++ Deletion &amp; Insertion Faithfulness Results
              </h2>
              <p style={{ marginTop: 0, fontSize: "0.84rem", color: "var(--text-muted)" }}>
                {report.gradcam_verification.note}
              </p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Sample #</th>
                      <th>Bucket</th>
                      <th>True → Pred</th>
                      <th>EffNet Del/Ins</th>
                      <th>MobileNet Del/Ins</th>
                      <th>DenseNet Del/Ins</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.gradcam_verification.faithfulness_samples.map((s) => (
                      <tr key={s.sample_index}>
                        <td className="mono">{s.sample_index}</td>
                        <td>
                          <span className={`tag-pill ${s.bucket === "failures" ? "placeholder" : ""}`}>
                            {s.bucket}
                          </span>
                        </td>
                        <td className="mono">
                          Stage {s.true_stage} → Stage {s.predicted_stage}
                        </td>
                        <td className="mono">
                          {s.faithfulness_by_model.efficientnet_b0
                            ? `${s.faithfulness_by_model.efficientnet_b0.deletion_auc.toFixed(3)} / ${s.faithfulness_by_model.efficientnet_b0.insertion_auc.toFixed(3)}`
                            : "—"}
                        </td>
                        <td className="mono">
                          {s.faithfulness_by_model.mobilenet_v2
                            ? `${s.faithfulness_by_model.mobilenet_v2.deletion_auc.toFixed(3)} / ${s.faithfulness_by_model.mobilenet_v2.insertion_auc.toFixed(3)}`
                            : "—"}
                        </td>
                        <td className="mono">
                          {s.faithfulness_by_model.densenet121
                            ? `${s.faithfulness_by_model.densenet121.deletion_auc.toFixed(3)} / ${s.faithfulness_by_model.densenet121.insertion_auc.toFixed(3)}`
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Perturbation Robustness */}
          {report.robustness && (
            <section className="card">
              <h2 className="card-title">
                <Activity size={18} />
                Robustness Stress Tests &amp; OOD Uncertainty Rejection
              </h2>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Condition</th>
                      <th>Dyn Ensemble Acc</th>
                      <th>Equal Ensemble Acc</th>
                      <th>Mean Entropy (bits)</th>
                      <th>Manual Review Flagged</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(report.robustness).map(([cond, r]) => (
                      <tr key={cond}>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {cond}
                        </td>
                        <td className="mono">{(r.dynamic_ensemble_accuracy * 100).toFixed(2)}%</td>
                        <td className="mono">{(r.equal_ensemble_accuracy * 100).toFixed(2)}%</td>
                        <td className="mono">{r.mean_fused_entropy_bits.toFixed(3)}</td>
                        <td className="mono">{(r.manual_review_rate * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {report.ood_uncertainty && (
                <div className="banner info" style={{ marginTop: "0.9rem", marginBottom: 0 }}>
                  <span>
                    <strong>Synthetic OOD Probes ({report.ood_uncertainty.num_ood_probes}):</strong>{" "}
                    Mean entropy = {report.ood_uncertainty.mean_fused_entropy_bits.toFixed(3)} bits ·
                    Mean top confidence = {(report.ood_uncertainty.mean_top_confidence * 100).toFixed(1)}% ·
                    Flagged for manual review ={" "}
                    {(report.ood_uncertainty.manual_review_rejection_rate * 100).toFixed(1)}%
                  </span>
                </div>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}
