import { useEffect, useState } from 'react'
import { Layout } from '../components/layout/Layout'
import { BinLegend } from '../components/prediction/BinLegend'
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
      setError('Choose a photo first.')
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
      setError(err instanceof ApiClientError ? err.message : 'Classification failed. Try again.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <Layout>
      <div className="grid grid-cols-1 gap-10 lg:grid-cols-[1.1fr_1fr]">
        <section aria-label="Photo">
          <ImageUploader
            file={file}
            previewUrl={previewUrl}
            disabled={loading}
            onFileSelect={handleFileSelect}
          />

          <button
            type="button"
            onClick={() => void handlePredict()}
            disabled={!file || loading}
            className="btn-primary mt-6 w-full py-3 text-[17px]"
          >
            {loading ? 'Classifying…' : 'Classify'}
          </button>

          {loading ? (
            <div className="mt-4 px-1" aria-live="polite">
              <div className="progress">
                <div style={{ width: `${Math.max(uploadProgress, 4)}%` }} />
              </div>
              <p className="footnote mt-2">
                {uploadProgress < 100 ? `Uploading… ${uploadProgress}%` : 'Waiting for the model…'}
              </p>
            </div>
          ) : null}

          {error ? (
            <p className="mt-4 px-1 text-[15px] text-red" role="alert">
              {error}
            </p>
          ) : null}
        </section>

        <div className="space-y-8">
          {result ? (
            <>
              <PredictionResult result={result} />
              <ConfidenceChart
                probabilities={result.class_probabilities}
                predictedClass={result.prediction}
              />
            </>
          ) : (
            <BinLegend />
          )}
        </div>
      </div>
    </Layout>
  )
}
