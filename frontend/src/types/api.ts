/**
 * Complete TypeScript interfaces aligned with FastAPI v0.2.0 payloads.
 */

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
  version?: string;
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

export interface ModelOutputDetail {
  backbone: string;
  predicted_stage: number;
  predicted_label: string;
  probabilities: Record<string, number>;
  confidence: number;
  entropy_bits: number;
  normalized_uncertainty: number;
  dynamic_weight: number;
  equal_weight: number;
}

export interface EqualWeightPrediction {
  predicted_stage: number;
  predicted_label: string;
  probabilities: Record<string, number>;
  top_confidence: number;
}

export interface EnsembleComparison {
  methods_agree: boolean;
  dynamic_stage: number;
  equal_weight_stage: number;
  backbone_disagreement: boolean;
  unique_backbone_stages: number[];
  agreement_summary: string;
}

export interface HeatmapLegend {
  min_value: number;
  max_value: number;
  min_label: string;
  max_label: string;
  colormap: string;
  explanation_disclaimer: string;
}

export interface FaithfulnessCurveData {
  deletion_auc: number;
  insertion_auc: number;
  fractions?: number[];
  deletion_curve?: number[];
  insertion_curve?: number[];
  note?: string;
}

export interface RSLAssumptions {
  formula: string;
  heuristic_banner: string;
  predicted_stage: number;
  rsl_base_stage_hours: number;
  rsl_base_hours_table: number[];
  p_spoil: number;
  q10: number;
  t_ref_celsius: number;
  t_amb_celsius: number;
  temperature_factor: number;
  rsl_hours: number;
  rsl_days: number;
  temperature_input_mode: string;
  validation_status: string;
  disclosure: string;
  limitations: string[];
}

export interface ImageQualityWarning {
  code: string;
  severity: string;
  message: string;
}

export interface ImageQualityReport {
  has_warnings: boolean;
  warnings: ImageQualityWarning[];
  metrics: {
    width: number;
    height: number;
    blur_score_laplacian_var: number;
    mean_brightness: number;
    saturated_fraction: number;
  };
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
  model_outputs?: ModelOutputDetail[];
  entropies_bits: Record<string, number>;
  fused_entropy_bits: number;
  normalized_uncertainty?: number;
  top_confidence: number;
  confidence_note?: string;
  review_required: boolean;
  review_reason: string;
  dynamic_weights: Record<string, number>;
  equal_weight_prediction?: EqualWeightPrediction;
  ensemble_comparison?: EnsembleComparison;
  calibrated: boolean;
  temperatures: Record<string, number>;
  p_spoil: number;
  t_amb_celsius: number | null;
  rsl_hours: number | null;
  rsl_days?: number | null;
  rsl_validation_status: string;
  rsl_disclosure: string | null;
  rsl_assumptions?: RSLAssumptions | null;
  rsl_warnings: string[];
  gradcam_status: "ok" | "skipped" | "failed";
  heatmap_legend?: HeatmapLegend;
  faithfulness_metrics?: FaithfulnessCurveData | null;
  image_quality?: ImageQualityReport;
  safety_disclaimer: string;
  rsl_curve: RSLCurvePoint[];
  visualizations: {
    input_rgb: string;
    overlays_by_model: Record<string, string>;
    raw_heatmaps_by_model?: Record<string, string>;
    ensemble_overlay: string | null;
    ensemble_raw_heatmap?: string | null;
  };
}

export interface BatchPredictionItem {
  filename: string;
  status: "ok" | "error";
  error: string | null;
  prediction: PredictionResponse | null;
}

export interface BatchPredictionResponse {
  models_trained: boolean;
  model_mode: string;
  batch_summary: {
    total_files: number;
    succeeded: number;
    failed: number;
    review_required_count: number;
    stage_distribution: Record<string, number>;
    mean_confidence: number | null;
    mean_entropy_bits: number | null;
  };
  results: BatchPredictionItem[];
}

export interface RSLSimulateResponse {
  predicted_stage: number;
  rsl_base_hours: number;
  p_spoil: number;
  t_amb_celsius: number;
  temperature_factor: number;
  rsl_hours: number;
  rsl_days: number;
  validation_status: string;
  assumptions: RSLAssumptions;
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
      equal_vs_dynamic_comparison?: {
        agreement_rate: number;
        dynamic_only_correct: number;
        equal_only_correct: number;
        dynamic_accuracy: number;
        equal_accuracy: number;
        dynamic_macro_f1: number;
        equal_macro_f1: number;
      };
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
    gradcam_verification?: {
      note: string;
      summary?: {
        num_evaluated_examples: number;
        mean_ensemble_deletion_auc: number | null;
        mean_ensemble_insertion_auc: number | null;
      };
      saved_panels: { correct: string[]; failures: string[] };
      faithfulness_samples: Array<{
        sample_index: number;
        bucket: string;
        true_stage: number;
        predicted_stage: number;
        faithfulness_by_model: Record<string, FaithfulnessCurveData>;
        ensemble_faithfulness?: FaithfulnessCurveData;
      }>;
    };
    per_category?: Record<string, { count: number; accuracy: number; macro_f1: number }>;
    benchmarks_batch1_cpu?: {
      device: string;
      latency_ms: Record<string, { mean_ms: number; median_ms: number; p95_ms: number }>;
    };
    benchmarks_batch1?: {
      device: string;
      batch_size: number;
      parameters: Record<string, { total: number; trainable: number }>;
      latency_ms: Record<string, { mean_ms: number; median_ms: number; p95_ms: number }>;
    };
  } | null;
}

export interface DatasetStatsResponse {
  available: boolean;
  message?: string;
  metadata?: {
    provenance: Record<string, unknown>;
    total_valid_before_dedup: number;
    exact_duplicates_removed: number;
    final_image_count: number;
    unique_specimen_clusters: number;
    hamming_threshold: number;
    corrupted_files_quarantined: number;
    skipped_non_image_files: string[];
    raw_class_distribution: Record<string, number>;
    four_stage_distribution: Record<string, number>;
  };
  split_summary?: {
    seed: number;
    total_images: number;
    total_groups: number;
    overall_class_imbalance_ratio: number;
    splits: Record<
      string,
      {
        num_images: number;
        fraction: number;
        num_groups: number;
        class_counts: Record<string, number>;
      }
    >;
    leakage_checks: Record<string, number>;
  };
  review_stats?: {
    total_queue_candidates: number;
    reviewed_count: number;
    unreviewed_count: number;
    approved_count: number;
    corrected_count: number;
  };
  ambiguity_audit?: {
    total_audited_samples: number;
    confusion_matrix: number[][];
    stage1_vs_stage2_confusion: Record<string, unknown>;
    ambiguity_statistics: Record<string, unknown>;
    review_summary: Record<string, unknown>;
  } | null;
  class_weight_comparison?: {
    test_samples: number;
    comparison_rows: Array<{
      system: string;
      loss_mode: string;
      accuracy: number;
      macro_precision: number;
      macro_recall: number;
      macro_f1: number;
      stage_1_f1: number;
      stage_2_f1: number;
      ece: number;
      brier_score: number;
      nll: number;
    }>;
  } | null;
}

export interface ReviewQueueItem {
  image_id: string;
  image_filename: string;
  split: string;
  raw_label: string;
  original_stage_label: number;
  original_stage_name: string;
  progression_score: number;
  annotation_source: string;
  individual_predictions: Record<string, { stage: number; confidence: number }>;
  ensemble_pred_stage: number;
  ensemble_pred_label: string;
  equal_weight_pred_stage: number;
  top_confidence: number;
  fused_entropy_bits: number;
  normalized_uncertainty: number;
  model_disagreement: boolean;
  priority_reasons: string[];
  review_status: "pending" | "approved" | "corrected";
  reviewed_stage_label: number | null;
  reviewed_stage_name: string;
  reviewer_id: string;
  review_notes: string;
  reviewed_at_utc: string;
  correction_history: Array<{
    timestamp_utc: string;
    reviewer_id: string;
    previous_stage_label: number;
    reviewed_stage_label: number;
    action: string;
    notes: string;
  }>;
}

export interface ReviewQueueResponse {
  available: boolean;
  total: number;
  items: ReviewQueueItem[];
  message: string | null;
}
