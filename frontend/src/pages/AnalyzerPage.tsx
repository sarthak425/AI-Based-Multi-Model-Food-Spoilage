import { useEffect, useState, type ChangeEvent, type DragEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  Flame,
  Info,
  Thermometer,
  Upload,
} from "lucide-react";
import { predictSpoilage, simulateRsl } from "../services/api";
import type { HealthResponse, PredictionResponse, RSLCurvePoint } from "../types/api";

interface AnalyzerPageProps {
  health: HealthResponse | null;
  healthError: string | null;
}

const TEMP_PRESETS = [
  { label: "4°C Cold Storage", value: 4 },
  { label: "12°C Cellar", value: 12 },
  { label: "22°C Room Temp", value: 22 },
  { label: "32°C Warm", value: 32 },
];

function RslCurveChart({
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
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.t_amb_celsius).toFixed(1)} ${sy(pt.rsl_hours).toFixed(1)}`)
    .join(" ");

  const clampedTemp = Math.min(maxT, Math.max(minT, currentTemp));

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: "100%", height: "auto", display: "block" }}
      role="img"
      aria-label="Q10 remaining shelf-life curve across ambient temperatures"
    >
      <line
        x1={pad.left}
        y1={height - pad.bottom}
        x2={width - pad.right}
        y2={height - pad.bottom}
        stroke="#c2ccc0"
      />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#c2ccc0" />
      <path d={pathD} fill="none" stroke="#0f6b47" strokeWidth="2.5" />
      {curve.map((pt) => (
        <circle
          key={pt.t_amb_celsius}
          cx={sx(pt.t_amb_celsius)}
          cy={sy(pt.rsl_hours)}
          r="3.2"
          fill="#0f6b47"
        />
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

export function AnalyzerPage({ health, healthError }: AnalyzerPageProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [tAmb, setTAmb] = useState<number>(4.0);
  const [explain, setExplain] = useState<boolean>(true);
  const [dragging, setDragging] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFile = (file: File | null) => {
    if (!file) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setError(null);
  };

  const onFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    handleFile(e.target.files?.[0] ?? null);
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    handleFile(e.dataTransfer.files?.[0] ?? null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const pred = await predictSpoilage(selectedFile, tAmb, explain);
      setResult(pred);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleTemperatureChange = async (nextTemp: number) => {
    setTAmb(nextTemp);
    if (!result) return;
    try {
      const probs = Object.values(result.fused_probabilities);
      const sim = await simulateRsl(probs, nextTemp);
      setResult((prev) =>
        prev
          ? {
              ...prev,
              t_amb_celsius: sim.t_amb_celsius,
              rsl_hours: sim.rsl_hours,
              rsl_warnings: sim.warnings,
              rsl_curve: sim.rsl_curve,
            }
          : prev,
      );
    } catch {
      // Non-blocking: user can still re-run Analyze
    }
  };

  return (
    <div>
      <div className="page-header">
        <h1>Multi-Model Food Spoilage Analyzer</h1>
        <p>
          Runs EfficientNetB0, MobileNetV2, and DenseNet121 in parallel, fuses predictions via inverse
          Shannon entropy weighting, renders Grad-CAM++ localization, and estimates Q10 shelf life.
        </p>
      </div>

      {healthError && (
        <div className="banner danger">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>FastAPI Backend Disconnected:</strong> {healthError}. Start the server with{" "}
            <code>.\.venv\Scripts\python.exe scripts\serve_api.py --allow-untrained-demo</code> (or with trained checkpoints).
          </div>
        </div>
      )}

      {health && !health.models_loaded && (
        <div className="banner warn">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>No Trained Checkpoints Loaded:</strong> Inference is disabled until checkpoints exist under{" "}
            <code>outputs/&lt;backbone&gt;/checkpoints/best_*.pt</code>, or you launch{" "}
            <code>scripts\serve_api.py --allow-untrained-demo</code> for pipeline testing.
          </div>
        </div>
      )}

      {health && health.models_loaded && !health.models_trained && (
        <div className="banner warn">
          <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Untrained Sanity-Demo Mode Active:</strong> The backend is running with randomly
            initialized 4-class heads for pipeline/UI testing only. Train on a real dataset before drawing
            scientific conclusions.
          </div>
        </div>
      )}

      <div className="grid-sidebar">
        {/* Left Controls Column */}
        <section className="card">
          <h2 className="card-title">
            <Upload size={18} />
            Sample Input &amp; Storage Conditions
          </h2>

          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => document.getElementById("food-image-input")?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                document.getElementById("food-image-input")?.click();
              }
            }}
          >
            <input
              id="food-image-input"
              type="file"
              accept="image/*"
              onChange={onFileInput}
              hidden
            />
            <div style={{ fontWeight: 600 }}>
              {selectedFile ? selectedFile.name : "Drop a food image or click to browse"}
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 4 }}>
              RGB images resized to 224×224 with ImageNet normalization
            </div>
            {previewUrl && <img src={previewUrl} alt="Selected sample preview" className="preview-thumb" />}
          </div>

          <div className="control-group">
            <label className="control-label" htmlFor="temp-slider">
              <span>
                <Thermometer size={14} style={{ verticalAlign: "text-bottom" }} /> Ambient Temperature (T<sub>amb</sub>)
              </span>
              <span className="mono">{tAmb.toFixed(1)} °C</span>
            </label>
            <input
              id="temp-slider"
              type="range"
              min={-10}
              max={45}
              step={0.5}
              value={tAmb}
              onChange={(e) => void handleTemperatureChange(Number(e.target.value))}
              style={{ width: "100%" }}
            />
            <div className="preset-row">
              {TEMP_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className={`chip-btn ${Math.abs(tAmb - preset.value) < 0.2 ? "active" : ""}`}
                  onClick={() => void handleTemperatureChange(preset.value)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="control-group" style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
            <input
              id="gradcam-toggle"
              type="checkbox"
              checked={explain}
              onChange={(e) => setExplain(e.target.checked)}
            />
            <label htmlFor="gradcam-toggle" style={{ fontSize: "0.86rem", fontWeight: 600 }}>
              Generate Grad-CAM++ visual heatmaps
            </label>
          </div>

          <button
            type="button"
            className="primary-btn"
            disabled={!selectedFile || loading || !health?.models_loaded}
            onClick={() => void handleAnalyze()}
          >
            <Flame size={17} />
            {loading ? "Running 3-CNN Ensemble..." : "Run Spoilage & RSL Analysis"}
          </button>

          {error && (
            <div className="banner danger" style={{ marginTop: "1rem", marginBottom: 0 }}>
              <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{error}</span>
            </div>
          )}
        </section>

        {/* Right Results Column */}
        <section style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
          {!result ? (
            <div className="card" style={{ padding: "2.5rem 1.5rem", textAlign: "center", color: "var(--text-muted)" }}>
              <Eye size={30} style={{ marginBottom: "0.5rem", opacity: 0.7 }} />
              <div style={{ fontWeight: 600, color: "var(--text)" }}>No Sample Analyzed Yet</div>
              <p style={{ margin: "0.35rem auto 0", maxWidth: "48ch", fontSize: "0.9rem" }}>
                Upload an image and click <strong>Run Spoilage &amp; RSL Analysis</strong> to inspect
                per-backbone probabilities, Shannon entropies, dynamic weights, Grad-CAM++ overlays, and Q10 shelf life.
              </p>
            </div>
          ) : (
            <>
              {result.warning_banner && (
                <div className="banner warn" style={{ marginBottom: 0 }}>
                  <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>{result.warning_banner}</span>
                </div>
              )}

              {/* Verdict Card */}
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
                  <div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600 }}>
                      ENSEMBLE PREDICTION — {result.filename}
                    </div>
                    <h2 style={{ margin: "0.2rem 0 0", fontSize: "1.35rem" }}>{result.predicted_label}</h2>
                  </div>
                  <span className={`stage-badge stage-${result.predicted_stage}`}>
                    <CheckCircle2 size={15} />
                    Stage {result.predicted_stage}
                  </span>
                </div>

                <div className="kpi-grid">
                  <div className="kpi-box">
                    <div className="kpi-label">Remaining Shelf Life</div>
                    <div className="kpi-value">{result.rsl_hours.toFixed(1)} h</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      {(result.rsl_hours / 24).toFixed(2)} days @ {result.t_amb_celsius.toFixed(1)}°C
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Spoilage Risk (p_spoil)</div>
                    <div className="kpi-value">{(result.p_spoil * 100).toFixed(1)}%</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      P(Stage 2) + P(Stage 3)
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Model Mode</div>
                    <div className="kpi-value" style={{ fontSize: "1rem", paddingTop: 4 }}>
                      {result.models_trained ? "Trained" : "Untrained Demo"}
                    </div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      ε = 1e-6, Q10 = 2.1
                    </div>
                  </div>
                </div>

                {result.rsl_warnings.length > 0 && (
                  <div className="banner warn" style={{ marginTop: "1rem", marginBottom: 0 }}>
                    <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
                    <div>
                      {result.rsl_warnings.map((w) => (
                        <div key={w}>{w}</div>
                      ))}
                    </div>
                  </div>
                )}

                <div style={{ marginTop: "1.15rem" }}>
                  <div style={{ fontSize: "0.84rem", fontWeight: 700, marginBottom: "0.6rem" }}>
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
              </div>

              {/* Per-Backbone Uncertainty & Weight Table */}
              <div className="card">
                <h3 className="card-title">Uncertainty &amp; Inverse-Entropy Weight Breakdown</h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Backbone</th>
                        <th>Pred Stage</th>
                        <th>Shannon Entropy H(P<sub>i</sub>)</th>
                        <th>Dynamic Weight W<sub>i</sub></th>
                        <th>Top Class Prob</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.keys(result.dynamic_weights).map((name) => {
                        const probs = Object.values(result.individual_probabilities[name] ?? {});
                        const topProb = probs.length > 0 ? Math.max(...probs) : 0;
                        const predStage = result.individual_predicted_stages[name];
                        return (
                          <tr key={name}>
                            <td className="mono" style={{ fontWeight: 600 }}>
                              {name}
                            </td>
                            <td>
                              <span className={`stage-badge stage-${predStage}`}>Stage {predStage}</span>
                            </td>
                            <td className="mono">{result.entropies_bits[name].toFixed(4)} bits</td>
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {(result.dynamic_weights[name] * 100).toFixed(2)}%
                            </td>
                            <td className="mono">{(topProb * 100).toFixed(2)}%</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Grad-CAM++ Localization */}
              {(result.visualizations.ensemble_overlay ||
                Object.keys(result.visualizations.overlays_by_model).length > 0) && (
                <div className="card">
                  <h3 className="card-title">Grad-CAM++ Explainable Localization</h3>
                  <div className="cam-grid">
                    <div className="cam-card">
                      <img src={result.visualizations.input_rgb} alt="Preprocessed 224x224 input" />
                      <div className="cam-caption">
                        <strong>Input (224×224)</strong>
                      </div>
                    </div>
                    {Object.entries(result.visualizations.overlays_by_model).map(([name, url]) => (
                      <div key={name} className="cam-card">
                        <img src={url} alt={`${name} Grad-CAM++ overlay`} />
                        <div className="cam-caption">
                          <div className="mono" style={{ fontWeight: 700 }}>
                            {name}
                          </div>
                          <div>
                            W={(result.dynamic_weights[name] * 100).toFixed(1)}% · H=
                            {result.entropies_bits[name].toFixed(2)}b
                          </div>
                        </div>
                      </div>
                    ))}
                    {result.visualizations.ensemble_overlay && (
                      <div className="cam-card" style={{ borderColor: "var(--accent)" }}>
                        <img
                          src={result.visualizations.ensemble_overlay}
                          alt="Ensemble Grad-CAM++ overlay"
                        />
                        <div className="cam-caption">
                          <strong>Ensemble Weighted</strong>
                          <div>Stage {result.predicted_stage} Composite</div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Q10 Temperature Curve */}
              <div className="card">
                <h3 className="card-title">
                  Temperature Sensitivity Curve (Q<sub>10</sub> = 2.1, T<sub>ref</sub> = 4.0°C)
                </h3>
                <RslCurveChart
                  curve={result.rsl_curve}
                  currentTemp={result.t_amb_celsius}
                  currentRsl={result.rsl_hours}
                />
              </div>

              <div className="banner info" style={{ marginBottom: 0 }}>
                <Info size={17} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>{result.safety_disclaimer}</span>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
