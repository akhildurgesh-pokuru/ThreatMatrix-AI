export type RiskLevel = "likely_safe" | "suspicious" | "likely_malicious";

export interface Prediction {
  model_id: string; model_name: string; model_version?: string; available: boolean;
  prediction: "benign" | "malicious"; malicious_probability: number | null; risk_level: RiskLevel;
  decision_threshold: number | null; risk_bands: { suspicious_from: number; malicious_from: number };
  inference_time_ms: number | null; calibration_method: string | null; analysed_form?: string;
  members?: Record<string, number> | null; saved_to_history?: boolean; error?: string;
}
export interface PredictAll {
  url: string; analysed_form: string; default_model: string; default_result: Prediction | null;
  results: Prediction[]; ensemble: Prediction | null; saved_to_history: boolean;
  agreement: { models_run: number; malicious_votes: number; benign_votes: number; unanimous: boolean; note: string };
}
export interface ModelEntry {
  model_id: string; display_name: string; model_type: string; available: boolean; training_status: string;
  training_samples?: number; decision_threshold?: number; calibration_method?: string; primary_research_model: boolean;
}
export interface ModelList { profile: string; default_model: string | null; default_model_reason?: string; models: ModelEntry[]; ensemble: { weights: Record<string, number>; used_in_production: boolean } | null }
export interface Indicator { indicator: string; type: "heuristic" }
export interface Features {
  analysed_form: string; https: boolean; https_note: string; parts: Record<string, string | boolean>;
  features: Record<string, number>; indicators: Indicator[];
}
export interface Attribution { feature: string; value: number; attribution: number; direction: string; description: string }
export interface Explanation {
  model_id: string; model_name: string; method: string; unit: string; analysed_form: string; prediction: Prediction;
  features: Attribution[]; characters: { index: number; char: string; attribution: number }[];
  segments: { text: string; part: string; attribution: number; direction: string; start: number }[];
  indicators: Indicator[]; branches?: { numeric_features: number; characters: number; meaning: string }; truncated?: boolean;
}
export interface ComparisonRow {
  model_id: string; model: string; status: string;
  [metric: string]: string | number | null;
}
export interface Comparison { profile: string; rows: ComparisonRow[]; ablation: ComparisonRow[]; default_model: { model_id: string; reason: string } | null; note: string }
export interface BinaryMetrics {
  samples: number; accuracy: number; precision: number; recall: number; f1: number; macro_f1: number;
  balanced_accuracy: number; roc_auc: number; average_precision: number; false_positive_rate: number;
  false_negative_rate: number; true_positives: number; true_negatives: number; false_positives: number;
  false_negatives: number; expected_calibration_error?: number; brier_score?: number;
}
export type Subset = "official" | "url_overlap_controlled" | "domain_overlap_controlled";
export interface MetricReport {
  model_id: string; display_name: string; status: string; profile: string;
  test: null | {
    subsets: Record<Subset, BinaryMetrics>; threshold: number;
    by_url_shape?: Record<string, BinaryMetrics>;
    by_source?: { source: string; samples: number; malicious_samples: number; accuracy: number; false_positive_rate: number | null; false_negative_rate: number | null }[];
    performance?: { cold_load_seconds: number; single_url_latency: { median_ms: number; p95_ms: number; mean_ms: number }; batch_inference_urls_per_second: number };
  };
  training?: {
    history?: { epoch: number; accuracy: number; val_accuracy: number; loss: number; val_loss: number }[] | null;
    sample_counts?: Record<string, number>; training_seconds?: number; artifact_bytes?: number; best_epoch?: number;
    hyperparameters?: Record<string, unknown>;
  };
  calibration?: { method: string; threshold: { threshold: number; rule: string } };
}
export interface Curves { models: { model_id: string; display_name: string; roc: [number, number][]; pr: [number, number][]; reliability: { mean_predicted: number; observed_rate: number }[] }[] }
export interface DatasetInfo {
  audit: null | { train: { rows: number; columns: number; labels: Record<string, number>; unique_registrable_domains: number }; test: { rows: number; labels: Record<string, number> }; overlap: Record<string, { rows: number }> | Record<string, unknown> };
  preparation: null | { training_pool: { eligible_rows: number; duplicate_rows_removed: number; conflicting_urls_removed: number } };
  split: null | { partitions: Record<string, { rows: number; benign: number; malicious: number }> };
}
export interface OverviewData {
  project: { name: string; version: string; academic: { title: string; institution: string; students: string[]; guide: string } };
  profile: string; models_available: number; models_total: number; default_model: string | null;
  default_model_reason: string | null; comparison: Comparison | null; dataset: DatasetInfo;
  history_enabled: boolean; total_scans: number | null;
}
export interface HistoryItem { id: number; timestamp: string; url: string; model_id: string; prediction: string; risk_level: RiskLevel; malicious_probability: number | null; inference_time_ms: number | null }
export interface GlobalExplanation {
  model_name: string; data: string;
  permutation_importance?: { features: { feature: string; importance: number }[] };
  shap?: { unit: string; mean_absolute_shap: { feature: string; importance: number }[] };
  coefficients?: { feature: string; coefficient: number }[];
}
