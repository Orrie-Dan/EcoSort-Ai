import { useEffect, useState } from 'react'
import { AlertCircle, Loader2, Sparkles } from 'lucide-react'
import { Layout } from '../components/layout/Layout'
import { ConfidenceChart } from '../components/prediction/ConfidenceChart'
import { ImageUploader } from '../components/prediction/ImageUploader'
import { PredictionResult } from '../components/prediction/PredictionResult'
import { usePredictionHistory } from '../context/PredictionHistoryContext'
import { ApiClientError, predictImage } from '../services/api'
import type { PredictionResponse } from '../types/model'

export function Prediction() {
  const { addPrediction } = usePredictionHistory()
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const handleFileSelect = (next: File | null) => {
    setFile(next)
    setResult(null)
    setError(null)
    setUploadProgress(0)
  }

  const handlePredict = async () => {
    if (!file) {
      setError('Please select an image before running prediction.')
      return
    }
    setLoading(true)
    setError(null)
    setUploadProgress(0)
    try {
      const response = await predictImage(file, true, setUploadProgress)
      setResult(response)
      addPrediction(response)
    } catch (err) {
      setResult(null)
      setError(
        err instanceof ApiClientError
          ? err.message
          : 'Prediction failed. Please try again.',
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <Layout>
      <div className="mx-auto grid max-w-6xl grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="panel p-5">
          <div className="mb-4">
            <h2 className="font-display text-lg font-semibold text-ink">Upload image</h2>
            <p className="mt-1 text-sm text-ink-muted">
              Preview the image, then run inference against the production model.
            </p>
          </div>

          <ImageUploader
            file={file}
            previewUrl={previewUrl}
            disabled={loading}
            onFileSelect={handleFileSelect}
          />

          {loading ? (
            <div className="mt-4" aria-live="polite">
              <div className="mb-1 flex justify-between text-xs text-ink-muted">
                <span>Uploading & classifying…</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-border">
                <div
                  className="h-full rounded-full bg-brand transition-all"
                  style={{ width: `${Math.max(uploadProgress, 8)}%` }}
                />
              </div>
            </div>
          ) : null}

          <button
            type="button"
            onClick={() => void handlePredict()}
            disabled={!file || loading}
            className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-brand px-4 py-3 text-sm font-semibold text-white shadow-md shadow-brand/25 transition hover:bg-brand-dark disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            ) : (
              <Sparkles className="h-4 w-4" aria-hidden />
            )}
            {loading ? 'Predicting…' : 'Predict'}
          </button>

          {error ? (
            <div
              className="mt-4 flex items-start gap-2 rounded-lg border border-danger/30 bg-danger/5 px-3 py-2 text-sm text-danger"
              role="alert"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
              <span>{error}</span>
            </div>
          ) : null}
        </section>

        <div className="space-y-6">
          {result ? (
            <>
              <PredictionResult result={result} />
              <ConfidenceChart
                probabilities={result.class_probabilities}
                predictedClass={result.prediction}
              />
            </>
          ) : (
            <div className="panel flex min-h-72 flex-col items-center justify-center px-6 py-12 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-brand-soft text-brand">
                <Sparkles className="h-6 w-6" aria-hidden />
              </div>
              <p className="font-display text-base font-semibold text-ink">Awaiting prediction</p>
              <p className="mt-1 max-w-sm text-sm text-ink-muted">
                Results will show the predicted class, confidence, recommended disposal bin, model
                version, and processing time.
              </p>
            </div>
          )}
        </div>
      </div>
    </Layout>
  )
}
