/** TypeScript interfaces aligned with EcoSort AI FastAPI schemas. */

export interface RootInfo {
  project_name: string
  api_version: string
  model_version: string | null
  status: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | 'error' | string
  service: string
  model_loaded: boolean
  model_version: string | null
  uptime_seconds: number
  timestamp: string
}

export interface ModelMetricsResponse {
  model_version: string
  training_date: string | null
  number_of_classes: number
  input_image_size: number
  accuracy: number | null
  precision: number | null
  recall: number | null
  f1_score: number | null
  class_names: string[] | null
}

export interface PredictionResponse {
  prediction: string
  confidence: number
  recommended_bin: string
  model_version: string
  processing_time_ms: number
  category?: string | null
  class_probabilities?: Record<string, number> | null
}

export interface UploadSummaryResponse {
  accepted: number
  rejected: number
  duplicates: number
  class_name: string | null
  saved_files: string[]
  errors: string[]
  upload_directory: string | null
}

export interface RetrainRequest {
  mode?: 'sync' | string
  epochs?: number
  dry_run?: boolean
  bump?: 'minor' | 'major' | string
}

export interface RetrainResponse {
  job_id: string
  status: string
  promoted: boolean
  model_version: string | null
  started_at_utc: string | null
  finished_at_utc: string | null
  candidate_metrics: Record<string, unknown> | null
  baseline_metrics: Record<string, unknown> | null
  acceptance_reasons: string[] | null
  uploaded_images_merged: number | null
  merged_train_size: number | null
  detail: Record<string, unknown> | null
}

export interface ModelInfoResponse {
  active_model: string
  model_version: string
  creation_date: string | null
  total_classes: number
  class_names: string[] | null
  input_dimensions: number[]
  training_metrics: Record<string, number | null>
}

export interface RuntimeMetrics {
  started_at_utc: string
  total_predictions: number
  total_prediction_time_ms: number
  failed_predictions: number
  total_uploads: number
  total_uploaded_files: number
  total_retrain_runs: number
  successful_retrains: number
  last_prediction_at_utc: string | null
  last_upload_at_utc: string | null
  last_retrain_at_utc: string | null
  current_model_version: string | null
  uptime_seconds: number
  average_prediction_time_ms: number
}

export interface ApiErrorBody {
  detail?: string
  error_type?: string
}

/** Session-local prediction log for dashboard analytics. */
export interface PredictionLogEntry {
  id: string
  prediction: string
  confidence: number
  category?: string | null
  timestamp: string
}

export const WASTE_CLASSES = [
  'cardboard',
  'glass',
  'metal',
  'paper',
  'plastic',
  'trash',
] as const

export type WasteClass = (typeof WASTE_CLASSES)[number]
