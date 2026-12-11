import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  GitCompare,
  Info,
  ShieldAlert,
  SlidersHorizontal,
  Thermometer,
} from "lucide-react";
import { evaluateLocalizationBoxes } from "../services/api";
import type { FaithfulnessCurveData, LocalizationEvalResponse, PredictionResponse, RSLCurvePoint } from "../types/api";
import { downloadPredictionPdf } from "../utils/pdfReport";

interface PredictionDetailsViewProps {
  result: PredictionResponse;
  createdAtIso?: string;
  sourceFile?: File | null;
  foodCategory?: string;
}

export function RslCurveChart({
  curve,
  currentTemp,
  currentRsl,
}: {
  curve: RSLCurvePoint[];
  currentTemp: number;
  currentRsl: number;
}) {
  if (curve.length === 0) return null;

  const width = 560;
  const height = 185;
  const pad = { top: 18, right: 20, bottom: 30, left: 46 };
  const minT = Math.min(...curve.map((c) => c.t_amb_celsius));
  const maxT = Math.max(...curve.map((c) => c.t_amb_celsius));
  const maxRsl = Math.max(10, ...curve.map((c) => c.rsl_hours), currentRsl);

  const sx = (t: number) =>
    pad.left + ((t - minT) / Math.max(maxT - minT, 1)) * (width - pad.left - pad.right);
  const sy = (r: number) =>
    height - pad.bottom - (r / maxRsl) * (height - pad.top - pad.bottom);

  const pathD = curve
    .map(
      (pt, i) =>
        `${i === 0 ? "M" : "L"} ${sx(pt.t_amb_celsius).toFixed(1)} ${sy(pt.rsl_hours).toFixed(1)}`,
    )
    .join(" ");

  const clampedTemp = Math.min(maxT, Math.max(minT, currentTemp));

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: "100%", height: "auto", display: "block" }}
      role="img"
      aria-label="Q10 heuristic remaining shelf-life curve across ambient temperatures"
    >
      <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="#c2ccc0" />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#c2ccc0" />
      <path d={pathD} fill="none" stroke="#0f6b47" strokeWidth="2.5" />
      {curve.map((pt) => (
        <circle key={pt.t_amb_celsius} cx={sx(pt.t_amb_celsius)} cy={sy(pt.rsl_hours)} r="3.2" fill="#0f6b47" />
      ))}
      <circle cx={sx(clampedTemp)} cy={sy(currentRsl)} r="5.5" fill="#b45309" stroke="#fff" strokeWidth="1.5" />
      <text x={pad.left} y={height - 8} fontSize="11" fill="#526158">
        {minT}°C
      </text>
      <text x={width - pad.right - 28} y={height - 8} fontSize="11" fill="#526158">
        {maxT}°C
      </text>
      <text x={6} y={pad.top + 8} fontSize="11" fill="#526158">
        {maxRsl.toFixed(0)}h
      </text>
      <text x={14} y={height - pad.bottom} fontSize="11" fill="#526158">
        0h
      </text>
    </svg>
  );
}

function FaithfulnessCurveChart({ data }: { data: FaithfulnessCurveData }) {
  const fracs = data.fractions ?? [];
  const delPts = data.deletion_curve ?? [];
  const insPts = data.insertion_curve ?? [];
  if (fracs.length < 2 || delPts.length !== fracs.length || insPts.length !== fracs.length) {
    return null;
  }

  const width = 420;
  const height = 165;
  const pad = { top: 16, right: 16, bottom: 28, left: 40 };
  const sx = (f: number) => pad.left + f * (width - pad.left - pad.right);
  const sy = (p: number) => height - pad.bottom - p * (height - pad.top - pad.bottom);

  const delPath = fracs.map((f, i) => `${i === 0 ? "M" : "L"} ${sx(f).toFixed(1)} ${sy(delPts[i]).toFixed(1)}`).join(" ");
  const insPath = fracs.map((f, i) => `${i === 0 ? "M" : "L"} ${sx(f).toFixed(1)} ${sy(insPts[i]).toFixed(1)}`).join(" ");

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: "100%", height: "auto", display: "block" }}
      role="img"
      aria-label="Grad-CAM++ Deletion and Insertion faithfulness curve"
    >
      <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="#c2ccc0" />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#c2ccc0" />
      <path d={delPath} fill="none" stroke="#dc2626" strokeWidth="2.2" />
      <path d={insPath} fill="none" stroke="#0f6b47" strokeWidth="2.2" />
      <text x={pad.left} y={height - 8} fontSize="10" fill="#526158">
        0% pixels
      </text>
      <text x={width - pad.right - 46} y={height - 8} fontSize="10" fill="#526158">
        100% pixels
      </text>
      <text x={8} y={pad.top + 8} fontSize="10" fill="#526158">
        1.0
      </text>
      <text x={8} y={height - pad.bottom} fontSize="10" fill="#526158">
        0.0
      </text>
    </svg>
  );
}

export function PredictionDetailsView({
  result,
  createdAtIso,
  sourceFile = null,
  foodCategory = "generic",
}: PredictionDetailsViewProps) {
  const [compareTarget, setCompareTarget] = useState<string>("ensemble");
  const [compareMode, setCompareMode] = useState<"overlay" | "raw">("overlay");
  const [splitPct, setSplitPct] = useState<number>(50);
  const [boxCoords, setBoxCoords] = useState<[number, number, number, number]>([0.2, 0.2, 0.8, 0.8]);
  const [locThreshold, setLocThreshold] = useState<number>(0.5);
  const [locLoading, setLocLoading] = useState<boolean>(false);
  const [locError, setLocError] = useState<string | null>(null);
  const [locResult, setLocResult] = useState<LocalizationEvalResponse | null>(null);

  const handleEvaluateLocalization = async () => {
    if (!sourceFile) return;
    setLocLoading(true);
    setLocError(null);
    try {
      const res = await evaluateLocalizationBoxes(sourceFile, [boxCoords], locThreshold, foodCategory, false);
      setLocResult(res);
    } catch (err) {
      setLocError(err instanceof Error ? err.message : "Failed to compute localization metrics.");
    } finally {
      setLocLoading(false);
    }
  };

  const fusedEnt = result.fused_entropy_bits ?? 0;
  const topConf = result.top_confidence ?? 0;
  const spoilProb = result.p_spoil ?? 0;
  const normUncPct =
    result.normalized_uncertainty !== undefined && result.normalized_uncertainty !== null
      ? result.normalized_uncertainty * 100
      : (fusedEnt / 2.0) * 100;

  const modelKeys = Object.keys(result.dynamic_weights);

  // Determine image shown in the Original-vs-Heatmap comparison slider
  const resolveRightImage = (): string | null => {
    if (compareTarget === "ensemble") {
      return compareMode === "raw"
        ? result.visualizations.ensemble_raw_heatmap ?? result.visualizations.ensemble_overlay
        : result.visualizations.ensemble_overlay;
    }
    if (compareMode === "raw") {
      return (
        result.visualizations.raw_heatmaps_by_model?.[compareTarget] ??
        result.visualizations.overlays_by_model[compareTarget] ??
        null
      );
    }
    return result.visualizations.overlays_by_model[compareTarget] ?? null;
  };
  const compareHeatmapUrl = resolveRightImage();

  const rslDays =
    result.rsl_days !== undefined && result.rsl_days !== null
      ? result.rsl_days
      : result.rsl_hours !== null
        ? result.rsl_hours / 24.0
        : null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      {result.warning_banner && (
        <div className="banner warn" style={{ marginBottom: 0 }}>
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{result.warning_banner}</span>
        </div>
      )}

      {result.image_quality?.has_warnings && (
        <div className="banner warn" style={{ marginBottom: 0 }}>
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Image Quality Advisory (Non-blocking):</strong>
            <ul style={{ margin: "0.25rem 0 0", paddingLeft: "1.1rem" }}>
              {result.image_quality.warnings.map((w) => (
                <li key={w.code}>{w.message}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {result.review_required && (
        <div className="banner warn" role="status" style={{ marginBottom: 0 }}>
          <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Uncertain / Needs Manual Review:</strong> Ensemble uncertainty exceeded the
            abstention threshold ({result.review_reason}). Do not rely on this output without human
            inspection.
          </div>
        </div>
      )}

      {/* Visual Classification Verdict & Separated Confidence vs Uncertainty */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
          <div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600 }}>
              VISUAL APPEARANCE STAGE — {result.filename}
              {createdAtIso ? ` · ${new Date(createdAtIso).toLocaleString()}` : ""}
            </div>
            <h2 style={{ margin: "0.2rem 0 0", fontSize: "1.35rem" }}>{result.predicted_label}</h2>
          </div>
          <div style={{ display: "flex", gap: "0.55rem", alignItems: "center", flexWrap: "wrap" }}>
            <span className={`stage-badge stage-${result.predicted_stage}`}>
              <CheckCircle2 size={15} />
              Stage {result.predicted_stage}
            </span>
            {result.review_required && (
              <span className="tag-pill placeholder">Manual Review Flagged</span>
            )}
            <button
              type="button"
              className="secondary-btn"
              onClick={() => downloadPredictionPdf(result, createdAtIso)}
            >
              <Download size={14} />
              Download PDF Report
            </button>
          </div>
        </div>

        <div className="kpi-grid-4">
          <div className="kpi-box">
            <div className="kpi-label">Ensemble Confidence</div>
            <div className="kpi-value">{(topConf * 100).toFixed(1)}%</div>
            <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
              {result.calibrated ? "Calibrated softmax" : "Uncalibrated softmax"}
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Shannon Entropy</div>
            <div className="kpi-value">{fusedEnt.toFixed(3)} b</div>
            <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
              Range: 0.000 – 2.000 bits
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Normalized Uncertainty</div>
            <div className="kpi-value">{normUncPct.toFixed(1)}%</div>
            <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
              {result.review_required ? "Needs Manual Review" : "Within Bounds"}
            </div>
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Spoilage Prob (P2+P3)</div>
            <div className="kpi-value">{(spoilProb * 100).toFixed(1)}%</div>
            <div style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
              Early + Spoiled sum
            </div>
          </div>
        </div>

        <div style={{ fontSize: "0.79rem", color: "var(--text-muted)", marginTop: "0.65rem" }}>
          <Info size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
          {result.confidence_note ??
            "Model confidence is a normalized class score across RGB appearance classes — NOT food-safety probability or a scientifically verified freshness percentage."}
        </div>

        <div style={{ marginTop: "1rem" }}>
          <div style={{ fontSize: "0.84rem", fontWeight: 700, marginBottom: "0.55rem" }}>
            Fused Four-Stage Probability Distribution (P<sub>fused</sub>)
          </div>
          {Object.entries(result.fused_probabilities).map(([label, prob]) => (
            <div key={label} className="bar-row">
              <div className="bar-header">
                <span>{label}</span>
                <span className="mono">{(prob * 100).toFixed(2)}%</span>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${Math.min(100, prob * 100)}%` }} />
              </div>
            </div>
          ))}
        </div>

        {result.mc_dropout && (
          <div
            style={{
              marginTop: "1rem",
              padding: "0.85rem",
              background: "var(--surface-subtle)",
              border: "1px solid var(--border)",
              borderRadius: 9,
            }}
          >
            <div style={{ fontSize: "0.83rem", fontWeight: 700, marginBottom: "0.5rem" }}>
              Monte Carlo Dropout Decomposition (T = {result.mc_dropout.mc_samples} stochastic passes)
            </div>
            <div className="kpi-grid">
              <div className="kpi-box">
                <div className="kpi-label">Epistemic Mutual Info</div>
                <div className="kpi-value">{result.mc_dropout.epistemic_mutual_information_bits.toFixed(4)} b</div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Aleatoric Entropy</div>
                <div className="kpi-value">{result.mc_dropout.aleatoric_expected_entropy_bits.toFixed(4)} b</div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Mean Class Prob Std</div>
                <div className="kpi-value">{(result.mc_dropout.mean_prob_std * 100).toFixed(2)}%</div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Equal-Weight vs Dynamic Fusion & Per-Backbone Table */}
      <div className="card">
        <h3 className="card-title">
          <GitCompare size={17} />
          Equal-Weight vs. Dynamic Entropy Fusion &amp; Individual Model Outputs
        </h3>

        {result.equal_weight_prediction && result.ensemble_comparison && (
          <div className="grid-2" style={{ marginBottom: "1rem" }}>
            <div className="kpi-box">
              <div className="kpi-label">Equal-Weight Fusion (1/3 each)</div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 6 }}>
                <span className={`stage-badge stage-${result.equal_weight_prediction.predicted_stage}`}>
                  Stage {result.equal_weight_prediction.predicted_stage}
                </span>
                <span className="mono" style={{ fontWeight: 700 }}>
                  {(result.equal_weight_prediction.top_confidence * 100).toFixed(2)}%
                </span>
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 4 }}>
                {result.equal_weight_prediction.predicted_label}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Dynamic Entropy Fusion &amp; Agreement</div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 6 }}>
                <span className={`stage-badge stage-${result.predicted_stage}`}>
                  Stage {result.predicted_stage}
                </span>
                <span className={`tag-pill ${result.ensemble_comparison.methods_agree ? "" : "placeholder"}`}>
                  {result.ensemble_comparison.methods_agree ? "Methods Agree" : "Methods Differ"}
                </span>
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 4 }}>
                {result.ensemble_comparison.agreement_summary}
              </div>
            </div>
          </div>
        )}

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Backbone</th>
                <th>Pred Stage</th>
                <th>Confidence</th>
                <th>Entropy H(P<sub>i</sub>)</th>
                <th>Norm. Uncert</th>
                <th>Dynamic W<sub>i</sub></th>
              </tr>
            </thead>
            <tbody>
              {modelKeys.map((name) => {
                const probs = Object.values(result.individual_probabilities[name] ?? {});
                const topProb = probs.length > 0 ? Math.max(...probs) : 0;
                const predStage = result.individual_predicted_stages[name];
                const ent = result.entropies_bits[name] ?? 0;
                return (
                  <tr key={name}>
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {name}
                    </td>
                    <td>
                      <span className={`stage-badge stage-${predStage}`}>Stage {predStage}</span>
                    </td>
                    <td className="mono">{(topProb * 100).toFixed(2)}%</td>
                    <td className="mono">{ent.toFixed(4)} b</td>
                    <td className="mono">{((ent / 2.0) * 100).toFixed(1)}%</td>
                    <td className="mono" style={{ fontWeight: 700 }}>
                      {(result.dynamic_weights[name] * 100).toFixed(2)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Optional Manual-Temperature RSL Card */}
      {result.rsl_hours !== null && result.t_amb_celsius !== null && rslDays !== null ? (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
            <h3 className="card-title" style={{ marginBottom: 0 }}>
              <Thermometer size={17} />
              Remaining Shelf-Life Estimate (Manual T<sub>amb</sub> = {result.t_amb_celsius.toFixed(1)}°C)
            </h3>
            <span className="tag-pill placeholder">
              {result.rsl_assumptions?.heuristic_banner ?? "HEURISTIC ESTIMATE - NOT EXPERIMENTALLY VALIDATED"}
            </span>
          </div>

          <div className="kpi-grid">
            <div className="kpi-box">
              <div className="kpi-label">Estimated Remaining Hours</div>
              <div className="kpi-value">{result.rsl_hours.toFixed(1)} h</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Estimated Remaining Days</div>
              <div className="kpi-value">{rslDays.toFixed(2)} days</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Calculation Basis</div>
              <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: 4 }}>
                Stage {result.predicted_stage} ({result.rsl_assumptions?.food_category ?? "generic"}) base ={" "}
                <strong>{result.rsl_assumptions?.rsl_base_stage_hours ?? "—"}h</strong> · Q<sub>10</sub> ={" "}
                <strong>{result.rsl_assumptions?.q10 ?? 2.1}</strong> · T<sub>ref</sub> ={" "}
                <strong>{result.rsl_assumptions?.t_ref_celsius ?? 4.0}°C</strong>
              </div>
            </div>
          </div>

          {result.rsl_assumptions && (
            <div
              style={{
                marginTop: "0.85rem",
                padding: "0.8rem",
                background: "var(--surface-subtle)",
                border: "1px solid var(--border)",
                borderRadius: 9,
                fontSize: "0.81rem",
              }}
            >
              <div className="mono" style={{ fontWeight: 700, marginBottom: 6 }}>
                {result.rsl_assumptions.formula}
              </div>
              <div style={{ color: "var(--text-muted)", marginBottom: 6 }}>
                {result.rsl_assumptions.disclosure}
              </div>
              <ul style={{ margin: 0, paddingLeft: "1.15rem", color: "var(--text-muted)" }}>
                {result.rsl_assumptions.limitations.map((lim) => (
                  <li key={lim}>{lim}</li>
                ))}
              </ul>
            </div>
          )}

          {result.rsl_warnings.length > 0 && (
            <div className="banner warn" style={{ marginTop: "0.85rem", marginBottom: 0 }}>
              <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                {result.rsl_warnings.map((w) => (
                  <div key={w}>{w}</div>
                ))}
              </div>
            </div>
          )}

          {result.rsl_curve.length > 0 && (
            <div style={{ marginTop: "0.9rem" }}>
              <RslCurveChart curve={result.rsl_curve} currentTemp={result.t_amb_celsius} currentRsl={result.rsl_hours} />
            </div>
          )}
        </div>
      ) : (
        <div className="card" style={{ padding: "1rem 1.25rem", background: "var(--surface-subtle)" }}>
          <div style={{ fontSize: "0.86rem", color: "var(--text-muted)" }}>
            <strong>Visual Classification Only:</strong> No ambient temperature was supplied, so
            heuristic shelf-life estimation was skipped. Enable manual temperature entry to compute a{" "}
            Q<sub>10</sub> estimate.
          </div>
        </div>
      )}

      {/* Grad-CAM++ Visualization, Split Comparison & Faithfulness */}
      {result.gradcam_status === "ok" &&
        (result.visualizations.ensemble_overlay || Object.keys(result.visualizations.overlays_by_model).length > 0) && (
          <div className="card">
            <h3 className="card-title">
              <SlidersHorizontal size={17} />
              Grad-CAM++ Visual Explanation &amp; Original Comparison
            </h3>

            <div className="banner info" style={{ marginBottom: "1rem", fontSize: "0.82rem" }}>
              <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>Explanation Limitation:</strong>{" "}
                {result.heatmap_legend?.explanation_disclaimer ??
                  "Grad-CAM++ highlights coarse spatial regions (7x7 upsampled gradients) influencing model logits. Highlighted regions are model explanations — NOT verified biological spoilage boundaries or pathogen detection."}
              </span>
            </div>

            {/* Interactive Original vs Heatmap Comparison Slider */}
            {compareHeatmapUrl && (
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  gap: "1.25rem",
                  alignItems: "center",
                  padding: "0.9rem",
                  background: "var(--surface-subtle)",
                  border: "1px solid var(--border)",
                  borderRadius: 10,
                  marginBottom: "1rem",
                }}
              >
                <div className="cam-compare-box" aria-label="Original image versus Grad-CAM++ heatmap split comparison">
                  <img src={result.visualizations.input_rgb} alt="Original RGB input" />
                  <img
                    src={compareHeatmapUrl}
                    alt={`${compareTarget} Grad-CAM++ view`}
                    style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
                  />
                  <div className="cam-divider-line" style={{ left: `${splitPct}%` }} />
                </div>

                <div style={{ flex: 1, minWidth: 230 }}>
                  <div style={{ fontWeight: 700, fontSize: "0.88rem", marginBottom: "0.45rem" }}>
                    Original (Left) vs. Grad-CAM++ (Right) Comparison
                  </div>
                  <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.6rem" }}>
                    <select
                      className="field-select"
                      aria-label="Select Grad-CAM++ target model"
                      value={compareTarget}
                      onChange={(e) => setCompareTarget(e.target.value)}
                    >
                      <option value="ensemble">Ensemble Composite</option>
                      {Object.keys(result.visualizations.overlays_by_model).map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      className={`chip-btn ${compareMode === "overlay" ? "active" : ""}`}
                      onClick={() => setCompareMode("overlay")}
                    >
                      Blended Overlay
                    </button>
                    <button
                      type="button"
                      className={`chip-btn ${compareMode === "raw" ? "active" : ""}`}
                      onClick={() => setCompareMode("raw")}
                    >
                      Raw Heatmap
                    </button>
                  </div>

                  <label className="control-label" htmlFor="cam-split-range">
                    <span>Reveal Split</span>
                    <span className="mono">{splitPct}% Original</span>
                  </label>
                  <input
                    id="cam-split-range"
                    type="range"
                    min={0}
                    max={100}
                    value={splitPct}
                    onChange={(e) => setSplitPct(Number(e.target.value))}
                    style={{ width: "100%" }}
                  />

                  {/* Colorbar Legend */}
                  <div style={{ marginTop: "0.65rem" }}>
                    <div className="heatmap-legend-bar" aria-label="Jet heatmap intensity colorbar" />
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", color: "var(--text-muted)", marginTop: 3 }}>
                      <span>{result.heatmap_legend?.min_label ?? "0.0 (Low attribution)"}</span>
                      <span>{result.heatmap_legend?.max_label ?? "1.0 (Peak contribution)"}</span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Gallery of all 5 panels */}
            <div className="cam-grid">
              <div className="cam-card">
                <img src={result.visualizations.input_rgb} alt="Preprocessed 224x224 input" />
                <div className="cam-caption">
                  <strong>Input (224×224)</strong>
                </div>
              </div>
              {Object.entries(result.visualizations.overlays_by_model).map(([name, url]) => (
                <div key={name} className="cam-card">
                  <img src={url} alt={`${name} Grad-CAM++ explanation overlay`} />
                  <div className="cam-caption">
                    <div className="mono" style={{ fontWeight: 700 }}>
                      {name}
                    </div>
                    <div>
                      W={(result.dynamic_weights[name] * 100).toFixed(1)}% · H={result.entropies_bits[name].toFixed(2)}b
                    </div>
                  </div>
                </div>
              ))}
              {result.visualizations.ensemble_overlay && (
                <div className="cam-card" style={{ borderColor: "var(--accent)" }}>
                  <img src={result.visualizations.ensemble_overlay} alt="Entropy-weighted ensemble Grad-CAM++ overlay" />
                  <div className="cam-caption">
                    <strong>Ensemble Weighted</strong>
                    <div>Stage {result.predicted_stage} Composite</div>
                  </div>
                </div>
              )}
            </div>

            {result.faithfulness_metrics && (
              <div style={{ marginTop: "1rem", paddingTop: "0.9rem", borderTop: "1px solid var(--border)" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
                  <strong>On-Image Deletion &amp; Insertion Faithfulness</strong>
                  <div style={{ display: "flex", gap: "0.5rem" }}>
                    <span className="tag-pill mono">
                      Deletion AUC ↓: {result.faithfulness_metrics.deletion_auc.toFixed(4)}
                    </span>
                    <span className="tag-pill mono">
                      Insertion AUC ↑: {result.faithfulness_metrics.insertion_auc.toFixed(4)}
                    </span>
                  </div>
                </div>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", margin: "0.35rem 0 0.6rem" }}>
                  Red: Deletion curve (sharper drop when removing top-attributed pixels = better faithfulness). Green: Insertion curve.
                </div>
                <FaithfulnessCurveChart data={result.faithfulness_metrics} />
              </div>
            )}

            {sourceFile && (
              <div style={{ marginTop: "1rem", paddingTop: "0.9rem", borderTop: "1px solid var(--border)" }}>
                <div style={{ fontWeight: 700, fontSize: "0.86rem", marginBottom: "0.45rem" }}>
                  Manual Defect Bounding Box Localization Benchmark (IoU / Dice vs. Grad-CAM++)
                </div>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginBottom: "0.6rem" }}>
                  Enter a normalized ground-truth defect bounding box [x1, y1, x2, y2] (0.0–1.0) to measure Grad-CAM++ attribution overlap without treating attribution maps as true defect segmentation.
                </div>
                <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", alignItems: "center" }}>
                  {(["x1", "y1", "x2", "y2"] as const).map((coord, cIdx) => (
                    <label key={coord} style={{ fontSize: "0.78rem", fontWeight: 600 }}>
                      {coord}{" "}
                      <input
                        type="number"
                        className="field-input"
                        step={0.05}
                        min={0}
                        max={1}
                        aria-label={`Defect box ${coord}`}
                        value={boxCoords[cIdx]}
                        onChange={(e) => {
                          const next = [...boxCoords] as [number, number, number, number];
                          next[cIdx] = Number(e.target.value);
                          setBoxCoords(next);
                        }}
                        style={{ width: 68 }}
                      />
                    </label>
                  ))}
                  <label style={{ fontSize: "0.78rem", fontWeight: 600 }}>
                    Thresh{" "}
                    <input
                      type="number"
                      className="field-input"
                      step={0.05}
                      min={0.1}
                      max={0.9}
                      aria-label="Heatmap threshold"
                      value={locThreshold}
                      onChange={(e) => setLocThreshold(Number(e.target.value))}
                      style={{ width: 64 }}
                    />
                  </label>
                  <button
                    type="button"
                    className="secondary-btn"
                    disabled={locLoading}
                    onClick={() => void handleEvaluateLocalization()}
                  >
                    {locLoading ? "Computing..." : "Compute IoU & Dice"}
                  </button>
                </div>
                {locError && (
                  <div className="banner danger" style={{ marginTop: "0.6rem", marginBottom: 0 }}>
                    <span>{locError}</span>
                  </div>
                )}
                {locResult && (
                  <div style={{ marginTop: "0.75rem" }}>
                    <div className="kpi-grid-4">
                      <div className="kpi-box">
                        <div className="kpi-label">Ensemble IoU (@{locResult.threshold})</div>
                        <div className="kpi-value">{locResult.ensemble_localization.iou.toFixed(3)}</div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Ensemble Dice</div>
                        <div className="kpi-value">{locResult.ensemble_localization.dice.toFixed(3)}</div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Pointing Game</div>
                        <div className="kpi-value">{locResult.ensemble_localization.pointing_game_hit ? "HIT" : "MISS"}</div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Energy In Box</div>
                        <div className="kpi-value">{(locResult.ensemble_localization.energy_inside_mask_ratio * 100).toFixed(1)}%</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

      {result.gradcam_status === "failed" && (
        <div className="banner warn" style={{ marginBottom: 0 }}>
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            Grad-CAM++ heatmap generation failed for this request; classification metrics above remain unaffected.
          </span>
        </div>
      )}

      <div className="banner danger" style={{ marginBottom: 0 }}>
        <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <span>
          <strong>Food-Safety Limitation:</strong> {result.safety_disclaimer}
        </span>
      </div>
    </div>
  );
}
