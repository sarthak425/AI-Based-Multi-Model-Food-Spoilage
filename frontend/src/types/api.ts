export interface CheckpointStatus {
  path: string;
  exists: boolean;
}

export interface BackboneSpec {
  name: string;
  feature_dim: number;
  total_params: number | null;
  trainable_params: number | null;
}

export interface HealthResponse {
  status: string;
  models_loaded: boolean;
  models_trained: boolean;
  model_mode: "trained_checkpoints" | "untrained_demo" | "not_loaded";
  device: string;
  checkpoints: Record<string, CheckpointStatus>;
  backbones: BackboneSpec[];
  environment: Record<string, unknown>;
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
  dynamic_weights: Record<string, number>;
  p_spoil: number;
  t_amb_celsius: number;
  rsl_hours: number;
  rsl_warnings: string[];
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
  report_path: string;
  message: string | null;
  report: {
    environment: Record<string, unknown>;
    systems: Record<string, SystemEvalMetrics>;
    uncertainty_diagnostics: {
      num_samples: number;
      disagreement_rate: number;
      dominant_lowest_entropy_wrong_rate_on_disagreement: number;
      mean_entropy_per_model: Record<string, number>;
      mean_dynamic_weight_per_model: Record<string, number>;
    };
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
