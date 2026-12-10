import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Eye,
  Flame,
  Info,
  RefreshCw,
  ShieldAlert,
  Thermometer,
  Trash2,
  Upload,
} from "lucide-react";
import { predictSpoilage, simulateRsl } from "../services/api";
import type { HealthResponse, PredictionResponse, RSLCurvePoint } from "../types/api";

interface AnalyzerPageProps {
  health: HealthResponse | null;
  healthError: string | null;
  onRetryHealth?: () => void;
}

const TEMP_PRESETS = [
  { label: "4°C Cold Storage", value: 4 },
  { label: "12°C Cellar", value: 12 },
  { label: "22°C Room Temp", value: 22 },
  { label: "32°C Warm", value: 32 },
];

const MAX_FILE_BYTES = 20 * 1024 * 1024;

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
      <circle
        cx={sx(clampedTemp)}
        cy={sy(currentRsl)}
        r="5.5"
        fill="#b45309"
        stroke="#fff"
        strokeWidth="1.5"
      />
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

export function AnalyzerPage({ health, healthError, onRetryHealth }: AnalyzerPageProps) {
  const [inputMode, setInputMode] = useState<"upload" | "webcam">("upload");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [enableRsl, setEnableRsl] = useState<boolean>(false);
  const [tAmb, setTAmb] = useState<number>(20.0);
  const [explain, setExplain] = useState<boolean>(true);
  const [dragging, setDragging] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  // Webcam state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  useEffect(() => {
    return () => {
      stopWebcam();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl, stopWebcam]);

  const clearSelection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setError(null);
    setResult(null);
  };

  const handleFile = (file: File | null) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image file (JPEG, PNG, WEBP, or BMP).");
      return;
    }
    if (file.size === 0) {
      setError("The selected image file is empty.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setError("Image file exceeds the 20 MB upload limit.");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setError(null);
    setResult(null);
  };

  const onFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    handleFile(e.target.files?.[0] ?? null);
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    handleFile(e.dataTransfer.files?.[0] ?? null);
  };

  const startWebcam = async () => {
    setCameraError(null);
    setError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError(
        "Webcam capture is unavailable in this browser or context. Please use Image Upload instead.",
      );
      return;
    }
    try {
      stopWebcam();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err) {
      const msg =
        err instanceof Error && err.name === "NotAllowedError"
          ? "Camera permission was denied. Allow camera access or switch to Image Upload."
          : "Could not access a webcam device. Switch to Image Upload to continue.";
      setCameraError(msg);
      setCameraActive(false);
    }
  };

  useEffect(() => {
    if (cameraActive && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [cameraActive]);

  const captureFromWebcam = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      setCameraError("Camera stream is not ready yet. Please wait a moment and try again.");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      setCameraError("Could not capture image frame from webcam.");
      return;
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setCameraError("Failed to encode captured webcam frame.");
          return;
        }
        const capturedFile = new File([blob], `webcam-capture-${Date.now()}.png`, {
          type: "image/png",
        });
        stopWebcam();
        handleFile(capturedFile);
      },
      "image/png",
    );
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const pred = await predictSpoilage(selectedFile, enableRsl ? tAmb : null, explain);
      setResult(pred);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleTemperatureChange = async (nextTemp: number) => {
    setTAmb(nextTemp);
    if (!result || !enableRsl) return;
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
      // Non-blocking: user can click Analyze again
    }
  };

  const handleToggleRsl = async (checked: boolean) => {
    setEnableRsl(checked);
    if (!result) return;
    if (!checked) {
      setResult((prev) =>
        prev
          ? { ...prev, t_amb_celsius: null, rsl_hours: null, rsl_warnings: [], rsl_curve: [] }
          : prev,
      );
      return;
    }
    try {
      const probs = Object.values(result.fused_probabilities);
      const sim = await simulateRsl(probs, tAmb);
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
      // Non-blocking
    }
  };

  return (
    <div>
      <div className="page-header">
        <h1>RGB Food Spoilage &amp; Uncertainty Analyzer</h1>
        <p>
          Software-only RGB image classification via EfficientNetB0, MobileNetV2, and DenseNet121
          with inverse-entropy weighting, Grad-CAM++ localization, and optional manual-temperature RSL.
        </p>
      </div>

      {healthError && (
        <div className="banner danger" role="alert">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ flex: 1 }}>
            <strong>FastAPI Backend Disconnected:</strong> {healthError}. Start the server with{" "}
            <code>.\.venv\Scripts\python.exe scripts\serve_api.py</code>.
          </div>
          {onRetryHealth && (
            <button type="button" className="chip-btn" onClick={onRetryHealth}>
              <RefreshCw size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
              Retry
            </button>
          )}
        </div>
      )}

      {health && !health.models_loaded && (
        <div className="banner warn" role="status">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>No Trained Checkpoints Loaded:</strong> Inference is disabled until trained
            checkpoints exist under <code>outputs/&lt;backbone&gt;/checkpoints/best_*.pt</code>, or
            you launch <code>scripts\serve_api.py --allow-untrained-demo</code> for pipeline checks.
          </div>
        </div>
      )}

      {health && health.models_loaded && !health.models_trained && (
        <div className="banner warn" role="status">
          <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Untrained Sanity-Demo Mode Active:</strong> Predictions come from uninitialized
            4-class heads for pipeline testing only — not real accuracy.
          </div>
        </div>
      )}

      <div className="grid-sidebar">
        {/* Left Controls Column */}
        <section className="card" aria-label="Input image and analysis settings">
          <h2 className="card-title">
            <Upload size={18} />
            1. RGB Image Input (Upload or Webcam)
          </h2>

          <div className="nav-tabs" style={{ marginBottom: "0.85rem", width: "100%" }} role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "upload"}
              className={`nav-tab ${inputMode === "upload" ? "active" : ""}`}
              style={{ flex: 1, justifyContent: "center" }}
              onClick={() => {
                stopWebcam();
                setInputMode("upload");
                setCameraError(null);
              }}
            >
              <Upload size={15} />
              Image Upload
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "webcam"}
              className={`nav-tab ${inputMode === "webcam" ? "active" : ""}`}
              style={{ flex: 1, justifyContent: "center" }}
              onClick={() => {
                setInputMode("webcam");
                if (!selectedFile) void startWebcam();
              }}
            >
              <Camera size={15} />
              Webcam Capture
            </button>
          </div>

          {inputMode === "upload" && !previewUrl && (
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
              aria-label="Upload food image by clicking or dropping a file"
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  document.getElementById("food-image-input")?.click();
                }
              }}
            >
              <input
                id="food-image-input"
                type="file"
                accept="image/png,image/jpeg,image/webp,image/bmp"
                onChange={onFileInput}
                hidden
              />
              <div style={{ fontWeight: 600 }}>Drop a food image or click to browse</div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: 4 }}>
                Supports JPEG, PNG, WEBP, BMP (≤ 20 MB) · Resized to 224×224 RGB
              </div>
            </div>
          )}

          {inputMode === "webcam" && !previewUrl && (
            <div>
              {cameraError && (
                <div className="banner danger" role="alert" style={{ marginBottom: "0.75rem" }}>
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <div>{cameraError}</div>
                    <button
                      type="button"
                      className="chip-btn"
                      style={{ marginTop: "0.5rem" }}
                      onClick={() => {
                        stopWebcam();
                        setInputMode("upload");
                      }}
                    >
                      Fallback to Image Upload
                    </button>
                  </div>
                </div>
              )}

              {cameraActive ? (
                <div>
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="preview-thumb"
                    style={{ marginTop: 0 }}
                    aria-label="Live webcam preview"
                  />
                  <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.6rem" }}>
                    <button
                      type="button"
                      className="primary-btn"
                      style={{ marginTop: 0 }}
                      onClick={captureFromWebcam}
                    >
                      <Camera size={16} />
                      Capture Frame
                    </button>
                    <button type="button" className="chip-btn" onClick={stopWebcam}>
                      Stop
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  className="chip-btn"
                  style={{ width: "100%", padding: "0.65rem" }}
                  onClick={() => void startWebcam()}
                >
                  <Camera size={15} style={{ verticalAlign: "text-bottom", marginRight: 6 }} />
                  Start Camera Preview
                </button>
              )}
            </div>
          )}

          {previewUrl && (
            <div style={{ border: "1px solid var(--border)", borderRadius: 10, padding: "0.75rem", background: "var(--surface-subtle)" }}>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, wordBreak: "break-word" }}>
                Selected: {selectedFile?.name}
              </div>
              <img src={previewUrl} alt="Selected food sample preview" className="preview-thumb" />
              <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.65rem" }}>
                <button
                  type="button"
                  className="chip-btn"
                  style={{ flex: 1 }}
                  onClick={() => {
                    clearSelection();
                    if (inputMode === "webcam") void startWebcam();
                  }}
                >
                  <RefreshCw size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                  {inputMode === "webcam" ? "Retake Photo" : "Replace Image"}
                </button>
                <button
                  type="button"
                  className="chip-btn"
                  onClick={clearSelection}
                  aria-label="Remove selected image"
                >
                  <Trash2 size={13} style={{ verticalAlign: "text-bottom", marginRight: 4 }} />
                  Remove
                </button>
              </div>
            </div>
          )}

          {/* Optional Manual Temperature (Clearly Separated from Visual Classification) */}
          <div className="control-group" style={{ borderTop: "1px solid var(--border)", paddingTop: "1rem" }}>
            <div style={{ display: "flex", alignItems: "flex-start", gap: "0.55rem" }}>
              <input
                id="rsl-toggle"
                type="checkbox"
                checked={enableRsl}
                onChange={(e) => void handleToggleRsl(e.target.checked)}
                style={{ marginTop: 3 }}
              />
              <label htmlFor="rsl-toggle" style={{ fontSize: "0.86rem", fontWeight: 600 }}>
                Compute optional heuristic RSL (manual ambient temperature entry; no hardware sensors)
              </label>
            </div>

            {enableRsl && (
              <div style={{ marginTop: "0.8rem", paddingLeft: "0.25rem" }}>
                <label className="control-label" htmlFor="temp-slider">
                  <span>
                    <Thermometer size={14} style={{ verticalAlign: "text-bottom" }} /> Manual T<sub>amb</sub> (°C)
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
            )}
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
            {loading ? "Running 3-CNN Ensemble..." : "Analyze Freshness Stage"}
          </button>

          {error && (
            <div className="banner danger" role="alert" style={{ marginTop: "1rem", marginBottom: 0 }}>
              <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ flex: 1 }}>{error}</div>
              {selectedFile && health?.models_loaded && (
                <button type="button" className="chip-btn" onClick={() => void handleAnalyze()}>
                  Retry
                </button>
              )}
            </div>
          )}
        </section>

        {/* Right Results Column */}
        <section style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }} aria-live="polite">
          {!result ? (
            <div className="card" style={{ padding: "2.5rem 1.5rem", textAlign: "center", color: "var(--text-muted)" }}>
              <Eye size={30} style={{ marginBottom: "0.5rem", opacity: 0.7 }} />
              <div style={{ fontWeight: 600, color: "var(--text)" }}>No Sample Analyzed Yet</div>
              <p style={{ margin: "0.35rem auto 0", maxWidth: "52ch", fontSize: "0.9rem" }}>
                Upload a file or capture a webcam photo, optionally enable manual storage temperature
                for heuristic RSL estimation, and click <strong>Analyze Freshness Stage</strong>.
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

              {result.review_required && (
                <div className="banner warn" role="status" style={{ marginBottom: 0 }}>
                  <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Uncertain / Needs Manual Review:</strong> Ensemble uncertainty exceeded
                    the abstention threshold ({result.review_reason}). Do not rely on this automated
                    prediction without human visual inspection.
                  </div>
                </div>
              )}

              {/* Visual Classification Verdict Card */}
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
                  <div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 600 }}>
                      VISUAL APPEARANCE STAGE — {result.filename}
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
                    <div className="kpi-label">Top-Class Confidence</div>
                    <div className="kpi-value">{(result.top_confidence * 100).toFixed(1)}%</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      {result.calibrated ? "Calibrated softmax" : "Uncalibrated softmax"}
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Fused Uncertainty</div>
                    <div className="kpi-value">{result.fused_entropy_bits.toFixed(3)} b</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      Max 2.000 bits · {result.review_required ? "Review Flagged" : "Within Bounds"}
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">Spoilage Probability</div>
                    <div className="kpi-value">{(result.p_spoil * 100).toFixed(1)}%</div>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      P(Stage 2) + P(Stage 3)
                    </div>
                  </div>
                </div>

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

              {/* Optional Manual-Temperature RSL Card */}
              {result.rsl_hours !== null && result.t_amb_celsius !== null ? (
                <div className="card">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
                    <h3 className="card-title" style={{ marginBottom: 0 }}>
                      <Thermometer size={17} />
                      Remaining Shelf-Life Estimate (Manual T<sub>amb</sub> = {result.t_amb_celsius.toFixed(1)}°C)
                    </h3>
                    <span className="tag-pill placeholder">
                      {result.rsl_validation_status === "empirically_validated"
                        ? "Empirically Validated"
                        : "Heuristic / Unvalidated Estimate"}
                    </span>
                  </div>

                  <div className="kpi-grid">
                    <div className="kpi-box">
                      <div className="kpi-label">Estimated RSL</div>
                      <div className="kpi-value">{result.rsl_hours.toFixed(1)} h</div>
                      <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                        {(result.rsl_hours / 24).toFixed(2)} days
                      </div>
                    </div>
                    <div className="kpi-box" style={{ gridColumn: "span 2" }}>
                      <div className="kpi-label">Model Assumptions &amp; Scope</div>
                      <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginTop: 4 }}>
                        {result.rsl_disclosure}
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

                  {result.rsl_curve.length > 0 && (
                    <div style={{ marginTop: "1rem" }}>
                      <RslCurveChart
                        curve={result.rsl_curve}
                        currentTemp={result.t_amb_celsius}
                        currentRsl={result.rsl_hours}
                      />
                    </div>
                  )}
                </div>
              ) : (
                <div className="card" style={{ padding: "1rem 1.25rem", background: "var(--surface-subtle)" }}>
                  <div style={{ fontSize: "0.86rem", color: "var(--text-muted)" }}>
                    <strong>Visual Classification Only:</strong> No ambient temperature was supplied,
                    so heuristic shelf-life estimation was skipped. Enable the manual temperature
                    checkbox in the left panel to compute a Q<sub>10</sub> estimate.
                  </div>
                </div>
              )}

              {/* Per-Backbone Uncertainty & Weight Table */}
              <div className="card">
                <h3 className="card-title">Per-Backbone Predictions, Entropy &amp; Ensemble Weights</h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Backbone</th>
                        <th>Pred Stage</th>
                        <th>Entropy H(P<sub>i</sub>)</th>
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
              {result.gradcam_status === "ok" &&
                (result.visualizations.ensemble_overlay ||
                  Object.keys(result.visualizations.overlays_by_model).length > 0) && (
                  <div className="card">
                    <h3 className="card-title">Grad-CAM++ Visual Explanation</h3>
                    <div className="banner info" style={{ marginBottom: "1rem", fontSize: "0.83rem" }}>
                      <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                      <span>
                        <strong>Explanation Limitation:</strong> Grad-CAM++ upsamples coarse 7×7
                        convolutional gradients to highlight regions influencing Stage{" "}
                        {result.predicted_stage}. It is an explanatory aid — not pixel-exact
                        segmentation or proof of pathogen/toxin presence.
                      </span>
                    </div>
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
                            alt="Entropy-weighted ensemble Grad-CAM++ overlay"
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

              {result.gradcam_status === "failed" && (
                <div className="banner warn" style={{ marginBottom: 0 }}>
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>
                    Grad-CAM++ heatmap generation failed for this request; classification metrics
                    above remain unaffected.
                  </span>
                </div>
              )}

              <div className="banner danger" style={{ marginBottom: 0 }}>
                <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <strong>Food-Safety Limitation:</strong> {result.safety_disclaimer}
                </span>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
