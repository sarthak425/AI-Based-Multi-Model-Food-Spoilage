import { Activity, Cpu, FileCheck2, Layers, ShieldCheck } from "lucide-react";
import type { EvaluationResponse, HealthResponse } from "../types/api";

interface EvaluationPageProps {
  health: HealthResponse | null;
  evalData: EvaluationResponse | null;
  evalError: string | null;
}

export function EvaluationPage({ health, evalData, evalError }: EvaluationPageProps) {
  const report = evalData?.available ? evalData.report : null;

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
              <div className="kpi-value">
                {b.total_params ? b.total_params.toLocaleString() : "—"}
              </div>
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
          >{`# 1. Curate FruQ-DB & create leakage-free 70/15/15 grouped splits
.\\.venv\\Scripts\\python.exe scripts\\curate_fruq_db.py

# 2. Train EfficientNetB0, MobileNetV2, and DenseNet121
.\\.venv\\Scripts\\python.exe scripts\\train_backbone.py --config configs\\default.yaml --splits data\\manifests\\splits.csv --backbone all

# 3. Run full test-set evaluation, calibration & robustness suite
.\\.venv\\Scripts\\python.exe scripts\\evaluate_ensemble.py --config configs\\default.yaml --splits data\\manifests\\splits.csv`}</pre>
        </section>
      ) : (
        <>
          {/* Held-out Test Metrics */}
          <section className="card">
            <h2 className="card-title">
              <FileCheck2 size={18} />
              Untouched Test Partition Comparison ({report.uncertainty_diagnostics.num_samples} samples)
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
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Calibration & Fusion Strategy Validation */}
          {report.calibration_analysis && (
            <section className="card">
              <h2 className="card-title">
                <ShieldCheck size={18} />
                Temperature Calibration &amp; Uncertainty Fusion Validation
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
                      <th>Fusion Strategy</th>
                      <th>Accuracy</th>
                      <th>ECE ↓</th>
                      <th>Brier ↓</th>
                      <th>NLL ↓</th>
                      <th>Entropy-Correct Spearman</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(report.calibration_analysis.fusion_comparison).map(([name, s]) => (
                      <tr key={name}>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {name}
                        </td>
                        <td className="mono">{(s.accuracy * 100).toFixed(2)}%</td>
                        <td className="mono">{s.ece.toFixed(4)}</td>
                        <td className="mono">{s.brier_score.toFixed(4)}</td>
                        <td className="mono">{s.nll.toFixed(4)}</td>
                        <td className="mono">
                          {s.entropy_accuracy?.spearman_entropy_vs_correctness !== null &&
                          s.entropy_accuracy?.spearman_entropy_vs_correctness !== undefined
                            ? s.entropy_accuracy.spearman_entropy_vs_correctness.toFixed(4)
                            : "N/A"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Perturbation Robustness & OOD */}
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

          {/* Disagreement & Latency */}
          <div className="grid-2">
            <section className="card">
              <h3 className="card-title">Disagreement Diagnostics</h3>
              <div className="bar-row">
                <div className="bar-header">
                  <span>Inter-Model Disagreement Rate</span>
                  <span className="mono">
                    {(report.uncertainty_diagnostics.disagreement_rate * 100).toFixed(2)}%
                  </span>
                </div>
              </div>
              <div className="bar-row">
                <div className="bar-header">
                  <span>Lowest-Entropy Model Wrong on Disagreement</span>
                  <span className="mono">
                    {(
                      report.uncertainty_diagnostics
                        .dominant_lowest_entropy_wrong_rate_on_disagreement * 100
                    ).toFixed(2)}
                    %
                  </span>
                </div>
              </div>
            </section>

            {report.benchmarks_batch1 && (
              <section className="card">
                <h3 className="card-title">
                  <Cpu size={17} />
                  Batch=1 Software Inference Latency ({report.benchmarks_batch1.device})
                </h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Pipeline</th>
                        <th>Mean (ms)</th>
                        <th>p95 (ms)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(report.benchmarks_batch1.latency_ms).map(([k, v]) => (
                        <tr key={k}>
                          <td className="mono">{k}</td>
                          <td className="mono">{v.mean_ms.toFixed(2)}</td>
                          <td className="mono">{v.p95_ms.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </div>
        </>
      )}
    </div>
  );
}
