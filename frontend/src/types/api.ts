export interface CheckpointAvailability {
  available: boolean;
}

export interface ClassMeta {
  index: number;
  name: string;
  freshness_band_percent: [number, number];
  visual_rubric: string;
}

export interface BackboneSpec {
  name: string;
  feature_dim: number;
  total_params: number | null;
  trainable_params: number | null;
}

export interface HealthResponse {
  status: string;
  scope: string;
  models_loaded: boolean;
  models_trained: boolean;
  calibrated: boolean;
  model_mode: "trained_checkpoints" | "untrained_demo" | "not_loaded";
  device: string;
  classes: ClassMeta[];
  checkpoints: Record<string, CheckpointAvailability>;
  backbones: BackboneSpec[];
  rsl_validation_status: "heuristic_unvalidated" | "empirically_validated";
}

export interface RSLCurvePoint {
  t_amb_celsius: number;
  rsl_hours: number;
}

export interface PredictionResponse {
  filename: string;
  models_trained: boolean;
  model_mode: string;
  warning_banner: string | null;
  predicted_stage: number;
  predicted_label: string;
  fused_probabilities: Record<string, number>;
  individual_probabilities: Record<string, Record<string, number>>;
  individual_predicted_stages: Record<string, number>;
  entropies_bits: Record<string, number>;
  fused_entropy_bits: number;
  top_confidence: number;
  review_required: boolean;
  review_reason: string;
  dynamic_weights: Record<string, number>;
  calibrated: boolean;
  temperatures: Record<string, number>;
  p_spoil: number;
  t_amb_celsius: number | null;
  rsl_hours: number | null;
  rsl_validation_status: string;
  rsl_disclosure: string | null;
  rsl_warnings: string[];
  gradcam_status: "ok" | "skipped" | "failed";
  safety_disclaimer: string;
  rsl_curve: RSLCurvePoint[];
  visualizations: {
    input_rgb: string;
    overlays_by_model: Record<string, string>;
    ensemble_overlay: string | null;
  };
}

export interface RSLSimulateResponse {
  predicted_stage: number;
  rsl_base_hours: number;
  p_spoil: number;
  t_amb_celsius: number;
  temperature_factor: number;
  rsl_hours: number;
  validation_status: string;
  assumptions: Record<string, unknown>;
  warnings: string[];
  rsl_curve: RSLCurvePoint[];
}

export interface CalibrationMetrics {
  ece: number;
  brier_score: number;
  nll: number;
}

export interface SystemEvalMetrics {
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc_macro_ovr: number | null;
  confusion_matrix: number[][];
  per_class: Record<
    string,
    { precision: number; recall: number; f1_score: number; support: number }
  >;
  calibration: CalibrationMetrics;
}

export interface EvaluationResponse {
  available: boolean;
  message: string | null;
  report: {
    dataset_provenance?: Record<string, unknown>;
    reproducibility?: Record<string, unknown>;
    environment: Record<string, unknown>;
    systems: Record<string, SystemEvalMetrics>;
    uncertainty_diagnostics: {
      num_samples: number;
      disagreement_rate: number;
      dominant_lowest_entropy_wrong_rate_on_disagreement: number;
      mean_entropy_per_model: Record<string, number>;
      mean_dynamic_weight_per_model: Record<string, number>;
    };
    calibration_analysis?: {
      temperatures: Record<string, number>;
      fusion_comparison: Record<
        string,
        {
          accuracy: number;
          ece: number;
          brier_score: number;
          nll: number;
          entropy_accuracy?: {
            spearman_entropy_vs_correctness: number | null;
            mean_entropy_correct: number | null;
            mean_entropy_incorrect: number | null;
          };
        }
      >;
      validation_abstention_curve?: Array<{
        entropy_threshold_bits: number;
        coverage: number;
        accepted_count: number;
        selective_accuracy: number;
      }>;
    };
    robustness?: Record<
      string,
      {
        num_samples: number;
        dynamic_ensemble_accuracy: number;
        dynamic_ensemble_macro_f1: number;
        equal_ensemble_accuracy: number;
        mean_fused_entropy_bits: number;
        manual_review_rate: number;
      }
    >;
    ood_uncertainty?: {
      num_ood_probes: number;
      probe_note: string;
      mean_fused_entropy_bits: number;
      mean_top_confidence: number;
      manual_review_rejection_rate: number;
    };
    per_category?: Record<string, { count: number; accuracy: number; macro_f1: number }>;
    benchmarks_batch1_cpu?: Record<string, unknown>;
    benchmarks_batch1_gpu?: Record<string, unknown>;
    benchmarks_batch1?: {
      device: string;
      batch_size: number;
      parameters: Record<string, { total: number; trainable: number }>;
      latency_ms: Record<
        string,
        { mean_ms: number; median_ms: number; p95_ms: number }
      >;
    };
  } | null;
}
