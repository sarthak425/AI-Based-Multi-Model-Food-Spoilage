import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { buildPredictionPdfDocument } from "../utils/pdfReport";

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
  normalized_uncertainty: 0.895,
  top_confidence: 0.44,
  review_required: true,
  review_reason: "fused entropy 1.790 > 1.250 bits; top probability 0.440 < 0.450",
  dynamic_weights: { efficientnet_b0: 0.35, mobilenet_v2: 0.32, densenet121: 0.33 },
  equal_weight_prediction: {
    predicted_stage: 1,
    predicted_label: "Consume Soon (50-79%)",
    probabilities: { "Fresh (80-100%)": 0.15, "Consume Soon (50-79%)": 0.44, "Early Spoilage (20-49%)": 0.31, "Spoiled (<20%)": 0.10 },
    top_confidence: 0.44,
  },
  ensemble_comparison: {
    methods_agree: true,
    dynamic_stage: 1,
    equal_weight_stage: 1,
    backbone_disagreement: false,
    unique_backbone_stages: [1],
    agreement_summary: "All backbones agree",
  },
  calibrated: true,
  temperatures: { efficientnet_b0: 1.1, mobilenet_v2: 1.2, densenet121: 1.15 },
  p_spoil: 0.41,
  t_amb_celsius: null,
  rsl_hours: null,
  rsl_days: null,
  rsl_validation_status: "heuristic_unvalidated",
  rsl_disclosure: null,
  rsl_assumptions: null,
  rsl_warnings: [],
  gradcam_status: "ok",
  image_quality: {
    has_warnings: true,
    warnings: [{ code: "blurry_image", severity: "warning", message: "Image appears blurry." }],
    metrics: { width: 224, height: 224, blur_score_laplacian_var: 25, mean_brightness: 110, saturated_fraction: 0 },
  },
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
    window.localStorage.clear();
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
      if (url.endsWith("/api/chat/status")) {
        return mockJsonResponse({
          ollama: { reachable: false, base_url: "http://127.0.0.1:11434", models: [], error: "offline" },
          default_model: "llama3.1:8b",
          fallback_mode: "deterministic_grounded_fallback",
        });
      }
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
      expect(screen.getByText(/Uncertain \/ Needs Manual Review:/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Visual Classification Only:/i)).toBeInTheDocument();
    expect(screen.getByText(/Grad-CAM\+\+ Visual Explanation & Original Comparison/i)).toBeInTheDocument();
    expect(screen.getByText(/Image Quality Advisory/i)).toBeInTheDocument();
    expect(screen.getByText(/Food-Safety Limitation:/i)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith("/api/predict", expect.objectContaining({ method: "POST" }));

    // Verify history auto-persisted cleanly and PDF report generator builds a valid PDF
    const doc = buildPredictionPdfDocument(PREDICT_NO_TEMP as never, "2026-12-10T12:00:00Z");
    const pdfBytes = doc.output("arraybuffer");
    const header = new TextDecoder().decode(pdfBytes.slice(0, 5));
    expect(header).toBe("%PDF-");

    fireEvent.click(screen.getByRole("button", { name: /History \(1\)/i }));
    await waitFor(() => expect(screen.getByText(/banana\.png/i)).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /Export History CSV/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Clear History/i }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm Clear All/i }));
    await waitFor(() => expect(screen.getByText(/No Saved History Matches/i)).toBeInTheDocument());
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
      if (url.endsWith("/api/evaluation/external")) return mockJsonResponse({ available: false, report: null, message: "No external" });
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
    expect(screen.getAllByText(/v0\.2\.0/i).length).toBeGreaterThan(0);
  });

  it("supports Batch Prediction resilience and Dataset & Review submission", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return mockJsonResponse(HEALTH_TRAINED);
      if (url.endsWith("/api/evaluation")) return mockJsonResponse({ available: false, report: null, message: "None" });
      if (url.endsWith("/api/chat/status")) {
        return mockJsonResponse({
          ollama: { reachable: false, base_url: "http://127.0.0.1:11434", models: [], error: "offline" },
          default_model: "llama3.1:8b",
          fallback_mode: "deterministic_grounded_fallback",
        });
      }
      if (url.endsWith("/api/predict/batch")) {
        return mockJsonResponse({
          models_trained: true,
          model_mode: "trained_checkpoints",
          batch_summary: {
            total_files: 2,
            succeeded: 1,
            failed: 1,
            review_required_count: 1,
            stage_distribution: { "Consume Soon (50-79%)": 1 },
            mean_confidence: 0.44,
            mean_entropy_bits: 1.79,
          },
          results: [
            { filename: "apple.png", status: "ok", error: null, prediction: PREDICT_NO_TEMP },
            { filename: "corrupt.jpg", status: "error", error: "Corrupted bytes", prediction: null },
          ],
        });
      }
      if (url.endsWith("/api/dataset-stats")) {
        return mockJsonResponse({
          available: true,
          metadata: {
            provenance: { dataset_name: "FruQ-DB" },
            total_valid_before_dedup: 5647,
            exact_duplicates_removed: 465,
            final_image_count: 5182,
            unique_specimen_clusters: 18,
            hamming_threshold: 6,
            corrupted_files_quarantined: 0,
            skipped_non_image_files: [],
            raw_class_distribution: {},
            four_stage_distribution: { "Fresh (80-100%)": 1717, "Spoiled (<20%)": 2101 },
          },
          split_summary: {
            seed: 42,
            total_images: 5182,
            total_groups: 18,
            overall_class_imbalance_ratio: 3.09,
            splits: { train: { num_images: 3441, fraction: 0.664, num_groups: 14, class_counts: { "0": 1256 } } },
            leakage_checks: { group_overlap: 0, sha256_overlap: 0, phash_cluster_overlap: 0 },
          },
          review_stats: {
            total_queue_candidates: 903,
            reviewed_count: 0,
            unreviewed_count: 903,
            approved_count: 0,
            corrected_count: 0,
          },
          ambiguity_audit: null,
          class_weight_comparison: null,
        });
      }
      if (url.includes("/api/review-queue?")) {
        return mockJsonResponse({
          available: true,
          total: 1,
          items: [
            {
              image_id: "abc123",
              image_filename: "Image1001.png",
              split: "val",
              raw_label: "Mild",
              original_stage_label: 1,
              original_stage_name: "Consume Soon (50-79%)",
              progression_score: 0.45,
              annotation_source: "fruqdb_mild_cluster_progression_early",
              individual_predictions: { mobilenet_v2: { stage: 0, confidence: 0.9 } },
              ensemble_pred_stage: 0,
              ensemble_pred_label: "Fresh (80-100%)",
              equal_weight_pred_stage: 0,
              top_confidence: 0.9,
              fused_entropy_bits: 0.3,
              normalized_uncertainty: 0.15,
              model_disagreement: false,
              priority_reasons: ["stage1_or_stage2_reconciled"],
              review_status: "pending",
              reviewed_stage_label: null,
              reviewed_stage_name: "",
              reviewer_id: "",
              review_notes: "",
              reviewed_at_utc: "",
              correction_history: [],
            },
          ],
          message: null,
        });
      }
      if (url.endsWith("/api/review-queue/review")) {
        return mockJsonResponse({
          status: "ok",
          record: { image_id: "abc123", review_status: "approved", reviewed_stage_label: 1 },
        });
      }
      if (url.endsWith("/api/rsl/observations")) {
        return mockJsonResponse({
          records: [],
          summary: {
            total_records: 0,
            categories: {},
            heuristic_validation: null,
            validation_status: "heuristic_unvalidated",
          },
          regressor: null,
        });
      }
      if (url.endsWith("/api/rsl/train-regressor")) {
        return mockJsonResponse({
          trained: false,
          validation_status: "insufficient_ground_truth_data",
          message: "Need at least 15 genuine observations.",
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const { container } = render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Trained Models \(cuda · Calibrated\)/i)).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /^Batch$/i }));
    const batchInput = container.querySelector("#batch-file-input") as HTMLInputElement;
    const f1 = new File(["a"], "apple.png", { type: "image/png" });
    const f2 = new File(["b"], "corrupt.jpg", { type: "image/jpeg" });
    fireEvent.change(batchInput, { target: { files: [f1, f2] } });
    fireEvent.click(screen.getByRole("button", { name: /Run Batch Ensemble Analysis/i }));
    await waitFor(() => expect(screen.getByText(/Corrupted bytes/i)).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /Dataset & Review/i }));
    await waitFor(() => expect(screen.getByText(/5,182/)).toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("button", { name: /Approve Original/i })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Approve Original/i }));
    await waitFor(() => expect(screen.getByText(/Saved approved label Stage 1/i)).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Train Empirical Regressor/i }));
    await waitFor(() => expect(screen.getByText(/Need at least 15 genuine observations/i)).toBeInTheDocument());
  });

  it("supports MC Dropout diagnostics, Defect Localization IoU/Dice, and Weighted-F1/Memory Eval charts", async () => {
    const mcPred = {
      ...PREDICT_NO_TEMP,
      mc_dropout: {
        mc_samples: 10,
        predictive_entropy_bits: 1.78,
        aleatoric_expected_entropy_bits: 1.62,
        epistemic_mutual_information_bits: 0.16,
        mean_prob_std: 0.042,
        per_model_mutual_information_bits: { efficientnet_b0: 0.12, mobilenet_v2: 0.14, densenet121: 0.11 },
        mc_fused_probabilities: PREDICT_NO_TEMP.fused_probabilities,
      },
    };
    const evalReportWithNewMetrics = {
      available: true,
      message: null,
      report: {
        environment: { selected_device: "cuda" },
        systems: {
          calibrated_dynamic_ensemble: {
            accuracy: 0.6667,
            macro_precision: 0.3521,
            macro_recall: 0.5,
            macro_f1: 0.395,
            weighted_f1: 0.57,
            roc_auc_macro_ovr: 0.8875,
            confusion_matrix: [[201, 0, 0, 0], [145, 0, 0, 0], [146, 0, 0, 0], [0, 0, 0, 381]],
            per_class: {},
            calibration: { ece: 0.2295, brier_score: 0.5457, nll: 1.1255 },
          },
        },
        uncertainty_diagnostics: {
          num_samples: 873,
          disagreement_rate: 0.0057,
          dominant_lowest_entropy_wrong_rate_on_disagreement: 0.0,
          mean_entropy_per_model: { densenet121: 0.18 },
          mean_dynamic_weight_per_model: { densenet121: 0.44 },
          equal_vs_dynamic_comparison: {
            agreement_rate: 1.0,
            dynamic_only_correct: 0,
            equal_only_correct: 0,
            dynamic_accuracy: 0.6667,
            equal_accuracy: 0.6667,
            dynamic_macro_f1: 0.395,
            equal_macro_f1: 0.395,
            mcnemar_equal_vs_dynamic: {
              n_samples: 873,
              both_correct: 582,
              only_a_correct: 0,
              only_b_correct: 0,
              both_wrong: 291,
              discordant_pairs: 0,
              chi2_continuity_corrected: 0,
              exact_p_value: 1.0,
              significant_at_0_05: false,
            },
          },
        },
        mc_dropout_analysis: {
          mc_samples: 10,
          num_samples: 873,
          accuracy: 0.6667,
          calibration: { ece: 0.22, brier_score: 0.54, nll: 1.11 },
          mean_predictive_entropy_bits: 0.48,
          mean_expected_entropy_bits: 0.44,
          mean_mutual_information_bits: 0.04,
          mean_mi_correct: 0.02,
          mean_mi_incorrect: 0.08,
        },
        benchmarks_batch1: {
          device: "cuda",
          batch_size: 1,
          parameters: {},
          latency_ms: { ensemble_no_gradcam: { mean_ms: 53.4, median_ms: 50.2, p95_ms: 70.2 } },
          memory_mb: {
            ensemble_no_gradcam: {
              process_rss_mb: 512,
              cpu_tracemalloc_peak_mb: 1.25,
              cuda_baseline_allocated_mb: 64,
              cuda_peak_allocated_mb: 89.5,
              cuda_peak_reserved_mb: 128.0,
            },
          },
        },
      },
    };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/health")) return mockJsonResponse(HEALTH_TRAINED);
      if (url.endsWith("/api/evaluation")) return mockJsonResponse(evalReportWithNewMetrics);
      if (url.endsWith("/api/evaluation/external")) return mockJsonResponse({ available: false, report: null, message: "None" });
      if (url.endsWith("/api/chat/status")) {
        return mockJsonResponse({
          ollama: { reachable: false, base_url: "http://127.0.0.1:11434", models: [], error: "offline" },
          default_model: "llama3.1:8b",
          fallback_mode: "deterministic_grounded_fallback",
        });
      }
      if (url.endsWith("/api/chat")) {
        return mockJsonResponse({
          source: "deterministic_grounded_fallback",
          ollama_reachable: false,
          model: null,
          reply: "Grounded explanation: Stage 1 entropy 1.79 bits triggers manual review.",
          notice: "Offline grounded fallback active.",
        });
      }
      if (url.endsWith("/api/predict")) return mockJsonResponse(mcPred);
      if (url.endsWith("/api/localization/evaluate")) {
        return mockJsonResponse({
          filename: "banana.png",
          saved_annotation: false,
          predicted_stage: 1,
          threshold: 0.5,
          ensemble_localization: {
            threshold: 0.5,
            iou: 0.421,
            dice: 0.593,
            pointing_game_hit: true,
            peak_yx: [100, 110],
            energy_inside_mask_ratio: 0.64,
            gt_defect_area_ratio: 0.36,
            best_sweep_threshold: 0.4,
            best_iou: 0.45,
            best_dice: 0.62,
            threshold_sweep: [],
            disclaimer: "Explanation overlap only",
          },
          per_model_localization: {},
          disclaimer: "Explanation overlap only",
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const { container } = render(<App />);
    await waitFor(() => expect(screen.getByText(/Trained Models/i)).toBeInTheDocument());
    fireEvent.click(container.querySelector("#mc-dropout-toggle") as HTMLInputElement);
    const fileInput = container.querySelector("#food-image-input") as HTMLInputElement;
    fireEvent.change(fileInput, { target: { files: [new File(["a"], "banana.png", { type: "image/png" })] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Freshness Stage/i }));

    await waitFor(() => expect(screen.getByText(/Epistemic Mutual Info/i)).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Explain confidence vs\. Shannon uncertainty/i }));
    await waitFor(() =>
      expect(screen.getByText(/Grounded explanation: Stage 1 entropy 1\.79 bits triggers manual review\./i)).toBeInTheDocument(),
    );
    fireEvent.click(screen.getByRole("button", { name: /Compute IoU & Dice/i }));
    await waitFor(() => expect(screen.getByText("0.421")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /Evaluation & Models/i }));
    await waitFor(() => expect(screen.getByRole("columnheader", { name: /Weighted F1/i })).toBeInTheDocument());
    expect(screen.getAllByText(/Weighted F1/i).length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/57\.00%/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/89\.5/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Monte Carlo Dropout Epistemic Diagnostics/i)).toBeInTheDocument();
  });
});
