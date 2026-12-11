import { useEffect, useState } from "react";
import { Activity, BarChart3, Cpu, FileCheck2, Flame, GitCompare, Globe, Layers, ShieldCheck } from "lucide-react";
import { fetchExternalEvaluation, fetchFoodValidatorEvaluation } from "../services/api";
import type { EvaluationResponse, FoodValidatorEvalResponse, HealthResponse, SystemEvalMetrics } from "../types/api";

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
  weighted_f1: "#0891b2",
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
    "weighted_f1",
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
  const [extEval, setExtEval] = useState<EvaluationResponse | null>(null);
  const [foodGateEval, setFoodGateEval] = useState<FoodValidatorEvalResponse | null>(null);

  useEffect(() => {
    fetchExternalEvaluation()
      .then((res) => setExtEval(res))
      .catch(() => {
        // Optional external report
      });
    fetchFoodValidatorEvaluation()
      .then((res) => setFoodGateEval(res))
      .catch(() => {
        // Optional food gate report
      });
  }, []);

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
                    <th>Weighted F1</th>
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
                      <td className="mono">{(m.weighted_f1 * 100).toFixed(2)}%</td>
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
              {report.uncertainty_diagnostics.equal_vs_dynamic_comparison?.mcnemar_equal_vs_dynamic && (
                <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "0.7rem" }}>
                  <strong>McNemar Paired Test:</strong> exact{" "}
                  <span className="mono">
                    p = {report.uncertainty_diagnostics.equal_vs_dynamic_comparison.mcnemar_equal_vs_dynamic.exact_p_value.toFixed(4)}
                  </span>{" "}
                  ({report.uncertainty_diagnostics.equal_vs_dynamic_comparison.mcnemar_equal_vs_dynamic.discordant_pairs} discordant pairs)
                </div>
              )}
              <div style={{ marginTop: "0.8rem" }}>
                <div style={{ fontSize: "0.82rem", fontWeight: 700, marginBottom: "0.4rem" }}>
                  Per-Backbone Mean Dynamic Contribution &amp; Predictive Entropy
                </div>
                {Object.entries(report.uncertainty_diagnostics.mean_dynamic_weight_per_model).map(([name, w]) => (
                  <div key={name} className="bar-row">
                    <div className="bar-header">
                      <span className="mono">{name}</span>
                      <span className="mono">
                        W = {(w * 100).toFixed(1)}% · H ={" "}
                        {(report.uncertainty_diagnostics.mean_entropy_per_model[name] ?? 0).toFixed(3)} b
                      </span>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${Math.min(100, w * 100)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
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
                  Batch=1 Inference Latency &amp; Memory Benchmarks (ms &amp; MB)
                </h3>
                <LatencyBarChart
                  gpuLatency={report.benchmarks_batch1?.latency_ms}
                  cpuLatency={report.benchmarks_batch1_cpu?.latency_ms}
                />
                {(report.benchmarks_batch1?.memory_mb || report.benchmarks_batch1_cpu?.memory_mb) && (
                  <div className="table-wrap" style={{ marginTop: "0.9rem" }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Pipeline Stage</th>
                          <th>CUDA Peak Alloc (MB)</th>
                          <th>CUDA Peak Reserved (MB)</th>
                          <th>CPU Traced Peak (MB)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(report.benchmarks_batch1?.memory_mb ?? report.benchmarks_batch1_cpu?.memory_mb ?? {}).map(([k, mem]) => (
                          <tr key={k}>
                            <td className="mono" style={{ fontWeight: 600 }}>{k}</td>
                            <td className="mono">
                              {mem.cuda_peak_allocated_mb !== null ? mem.cuda_peak_allocated_mb.toFixed(1) : "—"}
                            </td>
                            <td className="mono">
                              {mem.cuda_peak_reserved_mb !== null ? mem.cuda_peak_reserved_mb.toFixed(1) : "—"}
                            </td>
                            <td className="mono">
                              {(report.benchmarks_batch1_cpu?.memory_mb?.[k]?.cpu_tracemalloc_peak_mb ?? mem.cpu_tracemalloc_peak_mb).toFixed(2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            )}
          </div>

          {/* Monte Carlo Dropout & Per-Category / Cluster Breakdown */}
          {(report.mc_dropout_analysis || report.per_category || report.per_visual_cluster) && (
            <div className="grid-2">
              {report.mc_dropout_analysis && (
                <section className="card">
                  <h2 className="card-title">
                    <ShieldCheck size={18} />
                    Monte Carlo Dropout Epistemic Diagnostics (T = {report.mc_dropout_analysis.mc_samples})
                  </h2>
                  <div className="kpi-grid-4">
                    <div className="kpi-box">
                      <div className="kpi-label">MC Accuracy</div>
                      <div className="kpi-value">{(report.mc_dropout_analysis.accuracy * 100).toFixed(2)}%</div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">MC ECE ↓</div>
                      <div className="kpi-value">{report.mc_dropout_analysis.calibration.ece.toFixed(4)}</div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">Mean Epistemic MI</div>
                      <div className="kpi-value">{report.mc_dropout_analysis.mean_mutual_information_bits.toFixed(4)} b</div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">MI Correct vs Wrong</div>
                      <div className="kpi-value" style={{ fontSize: "0.95rem" }}>
                        {report.mc_dropout_analysis.mean_mi_correct !== null
                          ? `${report.mc_dropout_analysis.mean_mi_correct.toFixed(4)} / ${report.mc_dropout_analysis.mean_mi_incorrect?.toFixed(4) ?? "—"}`
                          : "—"}
                      </div>
                    </div>
                  </div>
                </section>
              )}

              {(report.per_category || report.per_visual_cluster) && (
                <section className="card">
                  <h2 className="card-title">
                    <Layers size={18} />
                    Per-Category &amp; Per-Visual-Cluster Performance
                  </h2>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Group / Category</th>
                          <th>Count</th>
                          <th>Accuracy</th>
                          <th>Macro F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(report.per_category ?? {}).map(([cat, stats]) => (
                          <tr key={`cat-${cat}`}>
                            <td className="mono" style={{ fontWeight: 700 }}>Category: {cat}</td>
                            <td className="mono">{stats.count}</td>
                            <td className="mono">{(stats.accuracy * 100).toFixed(2)}%</td>
                            <td className="mono">{(stats.macro_f1 * 100).toFixed(2)}%</td>
                          </tr>
                        ))}
                        {Object.entries(report.per_visual_cluster ?? {}).map(([cl, stats]) => (
                          <tr key={`cl-${cl}`}>
                            <td className="mono">{cl}</td>
                            <td className="mono">{stats.count}</td>
                            <td className="mono">{(stats.accuracy * 100).toFixed(2)}%</td>
                            <td className="mono">{(stats.macro_f1 * 100).toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </div>
          )}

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
                  <div>
                    <strong>Synthetic OOD Probes ({report.ood_uncertainty.num_ood_probes}):</strong>{" "}
                    Mean entropy = {report.ood_uncertainty.mean_fused_entropy_bits.toFixed(3)} bits ·
                    Mean top confidence = {(report.ood_uncertainty.mean_top_confidence * 100).toFixed(1)}% ·
                    Flagged for manual review ={" "}
                    {(report.ood_uncertainty.manual_review_rejection_rate * 100).toFixed(1)}%
                    {report.ood_uncertainty.ood_separation && (
                      <div style={{ marginTop: 4, fontSize: "0.8rem" }}>
                        <strong>ID vs. OOD Separation AUROC:</strong>{" "}
                        Entropy = {report.ood_uncertainty.ood_separation.auroc_fused_entropy.toFixed(4)} (FPR@95TPR ={" "}
                        {(report.ood_uncertainty.ood_separation.fpr95_fused_entropy * 100).toFixed(1)}%) · Free Energy ={" "}
                        {report.ood_uncertainty.ood_separation.auroc_free_energy.toFixed(4)}
                        {report.ood_uncertainty.ood_separation.auroc_mc_mutual_information !== undefined &&
                          ` · MC Epistemic MI = ${report.ood_uncertainty.ood_separation.auroc_mc_mutual_information.toFixed(4)}`}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </section>
          )}

          {/* Food vs Non-Food Gate Evaluation */}
          {foodGateEval?.available && foodGateEval.report && (
            <section className="card">
              <h2 className="card-title">
                <ShieldCheck size={18} />
                Food vs. Non-Food Gate Evaluation ({foodGateEval.report.held_out_test_evaluation.total_samples} Held-Out Test Images)
              </h2>
              <div className="kpi-grid-4" style={{ marginBottom: "0.9rem" }}>
                <div className="kpi-box">
                  <div className="kpi-label">Gate Accuracy</div>
                  <div className="kpi-value">
                    {(foodGateEval.report.held_out_test_evaluation.gate_accuracy * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Non-Food F1</div>
                  <div className="kpi-value">
                    {(foodGateEval.report.held_out_test_evaluation.non_food_metrics.f1_score * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Non-Food FAR ↓</div>
                  <div className="kpi-value">
                    {(foodGateEval.report.held_out_test_evaluation.false_acceptance_rate_non_food * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">ROC-AUC</div>
                  <div className="kpi-value">
                    {foodGateEval.report.held_out_test_evaluation.roc_auc !== null
                      ? foodGateEval.report.held_out_test_evaluation.roc_auc.toFixed(4)
                      : "—"}
                  </div>
                </div>
              </div>
              {foodGateEval.report.held_out_test_evaluation.per_domain && (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Domain</th>
                        <th>True Label</th>
                        <th>Count</th>
                        <th>Accepted</th>
                        <th>Rejected</th>
                        <th>Uncertain</th>
                        <th>Recall / FAR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(foodGateEval.report.held_out_test_evaluation.per_domain).map(([dom, st]) => (
                        <tr key={dom}>
                          <td className="mono">{dom}</td>
                          <td>{st.true_label}</td>
                          <td className="mono">{st.count}</td>
                          <td className="mono">{st.accepted_count}</td>
                          <td className="mono">{st.rejected_count}</td>
                          <td className="mono">{st.uncertain_count}</td>
                          <td className="mono">
                            {st.true_label === "non_food" && st.false_acceptance_rate !== null
                              ? `FAR ${(st.false_acceptance_rate * 100).toFixed(2)}%`
                              : `Recall ${(st.acceptance_rate * 100).toFixed(2)}%`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {/* External Dataset Validation Status */}
          <section className="card">
            <h2 className="card-title">
              <Globe size={18} />
              Independent External Dataset Evaluation Status
            </h2>
            {extEval?.available && extEval.report ? (
              <div className="kpi-grid-4">
                <div className="kpi-box">
                  <div className="kpi-label">External Dataset</div>
                  <div className="kpi-value" style={{ fontSize: "0.95rem" }}>
                    {String(extEval.report.external_provenance?.dataset_name ?? "Custom External")}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Dyn Ensemble Acc</div>
                  <div className="kpi-value">
                    {(extEval.report.systems.dynamic_entropy_ensemble.accuracy * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Dyn Macro F1</div>
                  <div className="kpi-value">
                    {(extEval.report.systems.dynamic_entropy_ensemble.macro_f1 * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Zero-Leakage Screened</div>
                  <div className="kpi-value">
                    {extEval.report.cross_dataset_leakage_audit?.zero_leakage_verified ? "YES" : "N/A"}
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ fontSize: "0.86rem", color: "var(--text-muted)" }}>
                No external dataset evaluation artifact generated yet. Run{" "}
                <code>.\.venv\Scripts\python.exe scripts\evaluate_external.py --input-dir path\to\external_images</code>{" "}
                for isolated cross-dataset benchmarking without contaminating training splits.
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
