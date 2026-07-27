import axios, { AxiosError, type AxiosInstance } from 'axios'
import type {
  HealthResponse,
  ModelInfoResponse,
  ModelMetricsResponse,
  PredictionResponse,
  RetrainRequest,
  RetrainResponse,
  RuntimeMetrics,
  UploadSummaryResponse,
} from '../types/model'

const baseURL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '')

if (!baseURL) {
  console.warn(
    'VITE_API_URL is not set. Copy frontend/.env.example to frontend/.env and set the API URL.',
  )
}

const client: AxiosInstance = axios.create({
  baseURL: baseURL || 'http://127.0.0.1:8000',
  timeout: 120_000,
})

export class ApiClientError extends Error {
  status?: number
  errorType?: string

  constructor(message: string, status?: number, errorType?: string) {
    super(message)
    this.name = 'ApiClientError'
    this.status = status
    this.errorType = errorType
  }
}

function toApiError(error: unknown, fallback: string): ApiClientError {
  if (axios.isAxiosError(error)) {
    const ax = error as AxiosError<{ detail?: string; error_type?: string }>
    if (!ax.response) {
      return new ApiClientError(
        'Unable to reach the EcoSort AI API. Check that the backend is running and VITE_API_URL is correct.',
        undefined,
        'network_error',
      )
    }
    const detail = ax.response.data?.detail
    const message =
      typeof detail === 'string' && detail.trim()
        ? detail
        : ax.message || fallback
    return new ApiClientError(message, ax.response.status, ax.response.data?.error_type)
  }
  if (error instanceof Error) {
    return new ApiClientError(error.message)
  }
  return new ApiClientError(fallback)
}

/** GET /health */
export async function getHealth(): Promise<HealthResponse> {
  try {
    const { data } = await client.get<HealthResponse>('/health')
    return data
  } catch (error) {
    throw toApiError(error, 'Failed to fetch health status.')
  }
}

/** GET /metrics — model-card evaluation metrics */
export async function getMetrics(): Promise<ModelMetricsResponse> {
  try {
    const { data } = await client.get<ModelMetricsResponse>('/metrics')
    return data
  } catch (error) {
    throw toApiError(error, 'Failed to fetch model metrics.')
  }
}

/** GET /runtime-metrics — process counters for the dashboard */
export async function getRuntimeMetrics(): Promise<RuntimeMetrics> {
  try {
    const { data } = await client.get<RuntimeMetrics>('/runtime-metrics')
    return data
  } catch (error) {
    throw toApiError(error, 'Failed to fetch runtime metrics.')
  }
}

/** POST /predict — multipart image upload */
export async function predictImage(
  file: File,
  includeProbabilities = true,
  onUploadProgress?: (percent: number) => void,
): Promise<PredictionResponse> {
  const form = new FormData()
  form.append('file', file)

  try {
    const { data } = await client.post<PredictionResponse>('/predict', form, {
      params: { include_probabilities: includeProbabilities },
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (event) => {
        if (!onUploadProgress || !event.total) return
        onUploadProgress(Math.round((event.loaded / event.total) * 100))
      },
    })
    return data
  } catch (error) {
    throw toApiError(error, 'Prediction failed. Please try another image.')
  }
}

/** POST /upload-training-data */
export async function uploadTrainingData(
  files: File[],
  className: string,
  onUploadProgress?: (percent: number) => void,
): Promise<UploadSummaryResponse> {
  const form = new FormData()
  files.forEach((file) => form.append('files', file))
  form.append('class_name', className)

  try {
    const { data } = await client.post<UploadSummaryResponse>('/upload-training-data', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (event) => {
        if (!onUploadProgress || !event.total) return
        onUploadProgress(Math.round((event.loaded / event.total) * 100))
      },
    })
    return data
  } catch (error) {
    throw toApiError(error, 'Training data upload failed.')
  }
}

/** POST /retrain */
export async function triggerRetraining(
  body: RetrainRequest = {},
): Promise<RetrainResponse> {
  try {
    const { data } = await client.post<RetrainResponse>('/retrain', {
      mode: body.mode ?? 'sync',
      epochs: body.epochs ?? 3,
      dry_run: body.dry_run ?? false,
      bump: body.bump ?? 'minor',
    })
    return data
  } catch (error) {
    throw toApiError(error, 'Retraining failed. Check server logs and try again.')
  }
}

/** GET /model */
export async function getModelInfo(): Promise<ModelInfoResponse> {
  try {
    const { data } = await client.get<ModelInfoResponse>('/model')
    return data
  } catch (error) {
    throw toApiError(error, 'Failed to load model information.')
  }
}

export function getApiBaseUrl(): string {
  return baseURL || 'http://127.0.0.1:8000'
}
