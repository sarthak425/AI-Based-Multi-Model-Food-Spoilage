import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

function mockJsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const HEALTH_TRAINED = {
  status: "ok",
  scope: "software_only_rgb_vision",
  models_loaded: true,
  models_trained: true,
  calibrated: true,
  model_mode: "trained_checkpoints",
  device: "cuda",
  classes: [
    { index: 0, name: "Fresh (80-100%)", freshness_band_percent: [80, 100], visual_rubric: "Fresh" },
    { index: 1, name: "Consume Soon (50-79%)", freshness_band_percent: [50, 80], visual_rubric: "Consume" },
    { index: 2, name: "Early Spoilage (20-49%)", freshness_band_percent: [20, 50], visual_rubric: "Early" },
    { index: 3, name: "Spoiled (<20%)", freshness_band_percent: [0, 20], visual_rubric: "Spoiled" },
  ],
  checkpoints: {
    efficientnet_b0: { available: true },
    mobilenet_v2: { available: true },
    densenet121: { available: true },
  },
  backbones: [
    { name: "efficientnet_b0", feature_dim: 1280, total_params: 4012672, trainable_params: 4012672 },
    { name: "mobilenet_v2", feature_dim: 1280, total_params: 2228996, trainable_params: 2228996 },
    { name: "densenet121", feature_dim: 1024, total_params: 6957956, trainable_params: 6957956 },
  ],
  rsl_validation_status: "heuristic_unvalidated",
};

const PREDICT_NO_TEMP = {
  filename: "banana.png",
  models_trained: true,
  model_mode: "trained_checkpoints",
  warning_banner: null,
  predicted_stage: 1,
  predicted_label: "Consume Soon (50-79%)",
  fused_probabilities: {
    "Fresh (80-100%)": 0.15,
    "Consume Soon (50-79%)": 0.44,
    "Early Spoilage (20-49%)": 0.31,
    "Spoiled (<20%)": 0.10,
  },
  individual_probabilities: {
    efficientnet_b0: { "Fresh (80-100%)": 0.1, "Consume Soon (50-79%)": 0.5, "Early Spoilage (20-49%)": 0.3, "Spoiled (<20%)": 0.1 },
    mobilenet_v2: { "Fresh (80-100%)": 0.2, "Consume Soon (50-79%)": 0.4, "Early Spoilage (20-49%)": 0.3, "Spoiled (<20%)": 0.1 },
    densenet121: { "Fresh (80-100%)": 0.15, "Consume Soon (50-79%)": 0.42, "Early Spoilage (20-49%)": 0.33, "Spoiled (<20%)": 0.1 },
  },
  individual_predicted_stages: { efficientnet_b0: 1, mobilenet_v2: 1, densenet121: 1 },
  entropies_bits: { efficientnet_b0: 1.68, mobilenet_v2: 1.84, densenet121: 1.78 },
  fused_entropy_bits: 1.79,
  top_confidence: 0.44,
  review_required: true,
  review_reason: "fused entropy 1.790 > 1.250 bits; top probability 0.440 < 0.450",
  dynamic_weights: { efficientnet_b0: 0.35, mobilenet_v2: 0.32, densenet121: 0.33 },
  calibrated: true,
  temperatures: { efficientnet_b0: 1.1, mobilenet_v2: 1.2, densenet121: 1.15 },
  p_spoil: 0.41,
  t_amb_celsius: null,
  rsl_hours: null,
  rsl_validation_status: "heuristic_unvalidated",
  rsl_disclosure: null,
  rsl_warnings: [],
  gradcam_status: "ok",
  safety_disclaimer: "Appearance-Only Decision Support: cannot detect invisible pathogens.",
  rsl_curve: [],
  visualizations: {
    input_rgb: "data:image/png;base64,AAA",
    overlays_by_model: { efficientnet_b0: "data:image/png;base64,BBB" },
    ensemble_overlay: "data:image/png;base64,CCC",
  },
};

describe("SpoilSense React App", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("shows API error banner when backend is unreachable", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Connection refused"));
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/FastAPI Backend Disconnected/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Retry/i })).toBeInTheDocument();
  });

  it("handles image upload preview, removal, visual-only prediction, and manual-review banner", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return mockJsonResponse(HEALTH_TRAINED);
      if (url.endsWith("/api/evaluation")) return mockJsonResponse({ available: false, report: null, message: "No report yet." });
      if (url.endsWith("/api/predict")) return mockJsonResponse(PREDICT_NO_TEMP);
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Trained Models \(cuda · Calibrated\)/i)).toBeInTheDocument();
    });

    const fileInput = container.querySelector("#food-image-input") as HTMLInputElement;
    const sampleFile = new File(["fake-png"], "banana.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [sampleFile] } });

    expect(screen.getByText(/Selected: banana\.png/i)).toBeInTheDocument();

    // Remove and re-add verifies preview removal
    fireEvent.click(screen.getByRole("button", { name: /Remove selected image/i }));
    expect(screen.queryByText(/Selected: banana\.png/i)).not.toBeInTheDocument();

    const fileInput2 = container.querySelector("#food-image-input") as HTMLInputElement;
    fireEvent.change(fileInput2, { target: { files: [sampleFile] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Freshness Stage/i }));

    await waitFor(() => {
      expect(screen.getByText(/Uncertain \/ Needs Manual Review/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Visual Classification Only:/i)).toBeInTheDocument();
    expect(screen.getByText(/Grad-CAM\+\+ Visual Explanation/i)).toBeInTheDocument();
    expect(screen.getByText(/Food-Safety Limitation:/i)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith("/api/predict", expect.objectContaining({ method: "POST" }));
  });

  it("shows fallback upload button when webcam permission is denied", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return mockJsonResponse(HEALTH_TRAINED);
      return mockJsonResponse({ available: false, report: null, message: "None" });
    });

    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockRejectedValue(Object.assign(new Error("Denied"), { name: "NotAllowedError" })),
      },
    });

    render(<App />);
    await waitFor(() => expect(screen.getByRole("tab", { name: /Webcam Capture/i })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("tab", { name: /Webcam Capture/i }));

    await waitFor(() => {
      expect(screen.getByText(/Camera permission was denied/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Fallback to Image Upload/i })).toBeInTheDocument();
  });

  it("renders Evaluation empty state and Credits page placeholders cleanly", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return mockJsonResponse(HEALTH_TRAINED);
      return mockJsonResponse({ available: false, report: null, message: "Not run yet." });
    });

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Evaluation & Models/i }));
    await waitFor(() => {
      expect(screen.getByText(/No Evaluation Report Available Yet/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /^Credits$/i }));
    expect(screen.getByText(/Project Team & Contributors/i)).toBeInTheDocument();
    expect(screen.getByText(/FruQ-DB/i)).toBeInTheDocument();
  });
});
