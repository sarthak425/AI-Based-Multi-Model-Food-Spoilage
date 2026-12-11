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
  ShieldCheck,
  ShieldOff,
  Thermometer,
  Trash2,
  Upload,
} from "lucide-react";
import { AssistantPanel } from "../components/AssistantPanel";
import { PredictionDetailsView } from "../components/PredictionDetailsView";
import { predictSpoilage, simulateRsl } from "../services/api";
import type { HealthResponse, PredictionResponse } from "../types/api";
import { appendHistoryEntry } from "../utils/historyStorage";
import { inspectClientImageFile, type ClientImageQualityWarning } from "../utils/imageQuality";

interface AnalyzerPageProps {
  health: HealthResponse | null;
  healthError: string | null;
  onRetryHealth?: () => void;
  onHistoryUpdated?: () => void;
  initialPrediction?: PredictionResponse | null;
}

const TEMP_PRESETS = [
  { label: "4°C Cold Storage", value: 4 },
  { label: "12°C Cellar", value: 12 },
  { label: "22°C Room Temp", value: 22 },
  { label: "32°C Warm", value: 32 },
];

const FOOD_CATEGORY_OPTIONS = [
  { value: "generic", label: "Generic Produce (Default Baseline)" },
  { value: "strawberry", label: "Strawberry / Berries" },
  { value: "leafy_greens", label: "Leafy Greens" },
  { value: "banana", label: "Banana (Chilling-Sensitive)" },
  { value: "tomato", label: "Tomato" },
  { value: "cucumber", label: "Cucumber" },
  { value: "bell_pepper", label: "Bell Pepper" },
  { value: "apple", label: "Apple" },
  { value: "citrus", label: "Citrus (Orange / Lemon)" },
  { value: "potato", label: "Potato / Tuber" },
];

const MAX_FILE_BYTES = 20 * 1024 * 1024;

export function AnalyzerPage({
  health,
  healthError,
  onRetryHealth,
  onHistoryUpdated,
  initialPrediction = null,
}: AnalyzerPageProps) {
  const [inputMode, setInputMode] = useState<"upload" | "webcam">("upload");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [clientQualityWarnings, setClientQualityWarnings] = useState<ClientImageQualityWarning[]>([]);
  const [enableRsl, setEnableRsl] = useState<boolean>(false);
  const [tAmb, setTAmb] = useState<number>(20.0);
  const [foodCategory, setFoodCategory] = useState<string>("generic");
  const [explain, setExplain] = useState<boolean>(true);
  const [computeFaithfulness, setComputeFaithfulness] = useState<boolean>(false);
  const [useMcDropout, setUseMcDropout] = useState<boolean>(false);
  const [dragging, setDragging] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(initialPrediction);

  useEffect(() => {
    if (initialPrediction) {
      setResult(initialPrediction);
    }
  }, [initialPrediction]);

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
    setClientQualityWarnings([]);
    setError(null);
    setResult(null);
  };

  const handleFile = (file: File | null) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Unsupported file format. Please select a valid JPEG, PNG, WEBP, or BMP image.");
      return;
    }
    if (file.size === 0) {
      setError("The selected image file is empty (0 bytes).");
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
    void inspectClientImageFile(file).then(setClientQualityWarnings);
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
          : err instanceof Error && err.name === "NotFoundError"
            ? "No physical webcam device was detected. Please use Image Upload."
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
      setCameraError("Camera stream is not ready yet. Wait a second and capture again.");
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
      const pred = await predictSpoilage(
        selectedFile,
        enableRsl ? tAmb : null,
        explain,
        explain && computeFaithfulness,
        useMcDropout ? 10 : 0,
        foodCategory,
      );
      setResult(pred);
      if (pred.food_accepted !== false && pred.predicted_stage !== null) {
        appendHistoryEntry(pred);
        onHistoryUpdated?.();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleTemperatureChange = async (nextTemp: number, nextCategory = foodCategory) => {
    setTAmb(nextTemp);
    if (!result || !enableRsl) return;
    try {
      const probs = Object.values(result.fused_probabilities);
      const sim = await simulateRsl(probs, nextTemp, nextCategory);
      setResult((prev) =>
        prev
          ? {
              ...prev,
              t_amb_celsius: sim.t_amb_celsius,
              rsl_hours: sim.rsl_hours,
              rsl_days: sim.rsl_days,
              rsl_validation_status: sim.validation_status,
              rsl_assumptions: sim.assumptions,
              rsl_warnings: sim.warnings,
              rsl_curve: sim.rsl_curve,
            }
          : prev,
      );
    } catch {
      // Non-blocking
    }
  };

  const handleCategoryChange = async (nextCat: string) => {
    setFoodCategory(nextCat);
    if (!result || !enableRsl) return;
    await handleTemperatureChange(tAmb, nextCat);
  };

  const handleToggleRsl = async (checked: boolean) => {
    setEnableRsl(checked);
    if (!result) return;
    if (!checked) {
      setResult((prev) =>
        prev
          ? {
              ...prev,
              t_amb_celsius: null,
              rsl_hours: null,
              rsl_days: null,
              rsl_assumptions: null,
              rsl_warnings: [],
              rsl_curve: [],
            }
          : prev,
      );
      return;
    }
    try {
      const probs = Object.values(result.fused_probabilities);
      const sim = await simulateRsl(probs, tAmb, foodCategory);
      setResult((prev) =>
        prev
          ? {
              ...prev,
              t_amb_celsius: sim.t_amb_celsius,
              rsl_hours: sim.rsl_hours,
              rsl_days: sim.rsl_days,
              rsl_validation_status: sim.validation_status,
              rsl_assumptions: sim.assumptions,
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

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.5rem",
              fontSize: "0.78rem",
              color: "var(--text-muted)",
              marginBottom: "0.75rem",
              padding: "0.45rem 0.65rem",
              borderRadius: 8,
              background: "var(--surface-subtle)",
              border: "1px solid var(--border)",
            }}
          >
            <span>
              <ShieldCheck size={13} style={{ verticalAlign: "text-bottom", marginRight: 4, color: "#0f6b47" }} />
              Pre-Gate:{" "}
              {health?.food_validator_loaded
                ? "Food vs. Non-Food + OOD Validator Active"
                : "Food Gate Waiting / Not Loaded"}
            </span>
          </div>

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
                Supports JPEG, PNG, WEBP, BMP (≤ 20 MB) · Recommended ≥ 224×224 RGB
              </div>
            </div>
          )}

          {inputMode === "webcam" && !previewUrl && (
            <div>
              <div className="banner info" style={{ marginBottom: "0.75rem", fontSize: "0.8rem" }}>
                <Info size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <strong>Webcam Capture Guidance:</strong> Center the food surface in even,
                  glare-free lighting (~20–30 cm away) and hold steady to avoid motion blur.
                </span>
              </div>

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

              {clientQualityWarnings.length > 0 && (
                <div className="banner warn" style={{ marginTop: "0.65rem", marginBottom: 0, fontSize: "0.79rem", padding: "0.6rem 0.75rem" }}>
                  <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Pre-Analysis Image Quality Warning:</strong>
                    {clientQualityWarnings.map((w) => (
                      <div key={w.code}>• {w.message}</div>
                    ))}
                  </div>
                </div>
              )}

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

          {/* Optional Manual Temperature */}
          <div className="control-group" style={{ borderTop: "1px solid var(--border)", paddingTop: "1rem" }}>
            <div style={{ display: "flex", alignItems: "flex-start", gap: "0.55rem" }}>
              <input
                id="rsl-toggle"
                type="checkbox"
                checked={enableRsl}
                onChange={(e) => void handleToggleRsl(e.target.checked)}
                style={{ marginTop: 3 }}
              />
              <label htmlFor="rsl-toggle" style={{ fontSize: "0.85rem", fontWeight: 600 }}>
                Compute optional heuristic RSL (manual temperature entry; no sensors)
              </label>
            </div>

            {enableRsl && (
              <div style={{ marginTop: "0.8rem", paddingLeft: "0.25rem" }}>
                <label className="control-label" htmlFor="food-category-select">
                  <span>Food-Specific Baseline Profile (Heuristic Prior)</span>
                </label>
                <select
                  id="food-category-select"
                  className="field-select"
                  style={{ width: "100%", marginBottom: "0.75rem" }}
                  value={foodCategory}
                  onChange={(e) => void handleCategoryChange(e.target.value)}
                >
                  {FOOD_CATEGORY_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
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
            <label htmlFor="gradcam-toggle" style={{ fontSize: "0.85rem", fontWeight: 600 }}>
              Generate Grad-CAM++ visual heatmaps
            </label>
          </div>

          {explain && (
            <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", marginTop: "0.45rem", paddingLeft: "1.25rem" }}>
              <input
                id="faithfulness-toggle"
                type="checkbox"
                checked={computeFaithfulness}
                onChange={(e) => setComputeFaithfulness(e.target.checked)}
              />
              <label htmlFor="faithfulness-toggle" style={{ fontSize: "0.81rem", color: "var(--text-muted)" }}>
                Evaluate Deletion/Insertion faithfulness curves
              </label>
            </div>
          )}

          <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", marginTop: "0.65rem" }}>
            <input
              id="mc-dropout-toggle"
              type="checkbox"
              checked={useMcDropout}
              onChange={(e) => setUseMcDropout(e.target.checked)}
            />
            <label htmlFor="mc-dropout-toggle" style={{ fontSize: "0.83rem", fontWeight: 600 }}>
              Monte Carlo Dropout epistemic uncertainty (T=10 passes)
            </label>
          </div>

          <button
            type="button"
            className="primary-btn"
            disabled={!selectedFile || loading || !health?.models_loaded}
            onClick={() => void handleAnalyze()}
          >
            {loading ? <span className="spinner" aria-hidden="true" /> : <Flame size={17} />}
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
        <section aria-live="polite">
          {!result ? (
            <div className="card" style={{ padding: "2.5rem 1.5rem", textAlign: "center", color: "var(--text-muted)" }}>
              <Eye size={30} style={{ marginBottom: "0.5rem", opacity: 0.7 }} />
              <div style={{ fontWeight: 600, color: "var(--text)" }}>No Sample Analyzed Yet</div>
              <p style={{ margin: "0.35rem auto 0", maxWidth: "52ch", fontSize: "0.9rem" }}>
                Upload a file or capture a webcam photo, optionally enable manual storage temperature
                for heuristic RSL estimation, and click <strong>Analyze Freshness Stage</strong>.
              </p>
            </div>
          ) : result.food_accepted === false ? (
            <div className="card" style={{ borderColor: result.validation_status === "uncertain" ? "#d97706" : "#dc2626" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.65rem", marginBottom: "0.85rem" }}>
                <span
                  className="stage-badge"
                  style={{
                    background: result.validation_status === "uncertain" ? "#fef3c7" : "#fee2e2",
                    color: result.validation_status === "uncertain" ? "#92400e" : "#991b1b",
                  }}
                >
                  {result.validation_status === "uncertain" ? <ShieldAlert size={16} /> : <ShieldOff size={16} />}
                  Food Validation:{" "}
                  {result.validation_status === "uncertain"
                    ? "UNCERTAIN — Retake or Manual Review"
                    : "REJECTED — Non-Food Image"}
                </span>
                <span className="tag-pill placeholder">Freshness Stage Skipped</span>
              </div>

              <div
                className={`banner ${result.validation_status === "uncertain" ? "warn" : "danger"}`}
                role="alert"
              >
                <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <div style={{ fontWeight: 700, fontSize: "1rem" }}>
                    {result.food_validation?.user_message ??
                      "Invalid image. Please upload or capture an image containing food."}
                  </div>
                  <div style={{ marginTop: "0.3rem", fontSize: "0.86rem" }}>
                    <strong>Reason:</strong> {result.food_validation?.reason ?? result.review_reason}
                  </div>
                </div>
              </div>

              <div className="kpi-grid">
                <div className="kpi-box">
                  <div className="kpi-label">Food Probability</div>
                  <div className="kpi-value">
                    {result.food_validation?.food_probability !== null && result.food_validation?.food_probability !== undefined
                      ? `${(result.food_validation.food_probability * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Gate Entropy</div>
                  <div className="kpi-value">
                    {result.food_validation?.entropy_bits !== null && result.food_validation?.entropy_bits !== undefined
                      ? `${result.food_validation.entropy_bits.toFixed(3)} b`
                      : "—"}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">OOD Cosine Dist</div>
                  <div className="kpi-value">
                    {result.food_validation?.ood_distance !== null && result.food_validation?.ood_distance !== undefined
                      ? result.food_validation.ood_distance.toFixed(3)
                      : "—"}
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                    {result.food_validation?.is_ood ? "Out-of-Distribution" : "Within boundary"}
                  </div>
                </div>
              </div>

              {result.image_quality?.has_warnings && (
                <div className="banner warn" style={{ marginTop: "0.85rem", marginBottom: 0 }}>
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Image Quality Notes:</strong>{" "}
                    {result.image_quality.warnings.map((w) => w.message).join(" ")}
                  </div>
                </div>
              )}

              <div style={{ display: "flex", alignItems: "center", gap: "1rem", flexWrap: "wrap", marginTop: "1rem" }}>
                {result.visualizations?.input_rgb && (
                  <img
                    src={result.visualizations.input_rgb}
                    alt="Rejected or uncertain input preview"
                    style={{ width: 96, height: 96, borderRadius: 8, objectFit: "cover", border: "1px solid var(--border)" }}
                  />
                )}
                <div style={{ flex: 1, minWidth: 220 }}>
                  <p style={{ margin: "0 0 0.65rem", fontSize: "0.84rem", color: "var(--text-muted)" }}>
                    The 3-CNN freshness ensemble did not run, and this image was NOT recorded in prediction
                    history or PDF reports.
                  </p>
                  <button type="button" className="secondary-btn" onClick={clearSelection}>
                    <RefreshCw size={14} />
                    Upload or Capture a Food Image
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
              {result.food_validation && (
                <div
                  className="card"
                  style={{
                    padding: "0.75rem 1rem",
                    borderColor: "#15803d",
                    background: "var(--surface)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: "0.5rem",
                  }}
                >
                  <span style={{ fontWeight: 700, fontSize: "0.86rem", color: "#15803d" }}>
                    <CheckCircle2 size={15} style={{ verticalAlign: "text-bottom", marginRight: 5 }} />
                    Food Validation: Accepted
                  </span>
                  <span style={{ fontSize: "0.8rem", color: "var(--text-muted)" }} className="mono">
                    {result.food_validation.food_probability !== null
                      ? `P(food) = ${(result.food_validation.food_probability * 100).toFixed(1)}%`
                      : "Gate bypassed/not loaded"}
                    {result.food_validation.ood_distance !== null
                      ? ` · OOD dist = ${result.food_validation.ood_distance.toFixed(3)}`
                      : ""}
                  </span>
                </div>
              )}
              <PredictionDetailsView result={result} sourceFile={selectedFile} foodCategory={foodCategory} />
            </div>
          )}
          <div style={{ marginTop: "1rem" }}>
            <AssistantPanel prediction={result} />
          </div>
        </section>
      </div>
    </div>
  );
}
