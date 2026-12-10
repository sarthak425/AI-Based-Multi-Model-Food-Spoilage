import { Cpu, FileCheck2, Info, Layers } from "lucide-react";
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
          Verified backbone architecture specifications and real test-partition benchmarks loaded
          directly from <code>outputs/evaluation/evaluation_report.json</code> (no fabricated metrics).
        </p>
      </div>

      {/* Architecture Specs */}
      <section className="card">
        <h2 className="card-title">
          <Layers size={18} />
          Configured Ensemble Backbones (Dropout = 0.35, 4-Stage Output)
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
        <div className="banner danger">
          <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>Unable to query /api/evaluation: {evalError}</span>
        </div>
      )}

      {!report ? (
        <section className="card">
          <h2 className="card-title">
            <FileCheck2 size={18} />
            No Real Evaluation Report Generated Yet
          </h2>
          <p style={{ color: "var(--text-muted)", marginTop: 0 }}>
            {evalData?.message ??
              "Prepare a labeled dataset, train all three CNN backbones, and run evaluation to populate empirical test metrics here."}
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
          >{`# 1. Index, deduplicate & create 70/15/15 grouped splits
.\\.venv\\Scripts\\python.exe scripts\\prepare_data.py --config configs\\default.yaml --raw-dir data\\raw\\my_dataset

# 2. Train EfficientNetB0, MobileNetV2, and DenseNet121
.\\.venv\\Scripts\\python.exe scripts\\train_backbone.py --config configs\\default.yaml --splits data\\manifests\\splits.csv --backbone all

# 3. Evaluate all 5 systems (3 models + Equal Baseline + Dynamic Entropy Ensemble)
.\\.venv\\Scripts\\python.exe scripts\\evaluate_ensemble.py \\
  --config configs\\default.yaml \\
  --splits data\\manifests\\splits.csv \\
  --effnet-ckpt outputs\\efficientnet_b0\\checkpoints\\best_efficientnet_b0.pt \\
  --mobilenet-ckpt outputs\\mobilenet_v2\\checkpoints\\best_mobilenet_v2.pt \\
  --densenet-ckpt outputs\\densenet121\\checkpoints\\best_densenet121.pt`}</pre>
        </section>
      ) : (
        <>
          {/* Real Benchmark Table */}
          <section className="card">
            <h2 className="card-title">
              <FileCheck2 size={18} />
              Held-Out Test Partition Comparison ({report.uncertainty_diagnostics.num_samples} samples)
            </h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>System</th>
                    <th>Accuracy</th>
                    <th>Macro Precision</th>
                    <th>Macro Recall</th>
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

          {/* Uncertainty Diagnostics & Latency */}
          <div className="grid-2">
            <section className="card">
              <h3 className="card-title">Uncertainty &amp; Disagreement Diagnostics</h3>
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
                  Batch=1 Inference Latency ({report.benchmarks_batch1.device})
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
