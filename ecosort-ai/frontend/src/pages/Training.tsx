import { useCallback, useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, Upload } from 'lucide-react'
import { Layout } from '../components/layout/Layout'
import { DatasetUploader } from '../components/training/DatasetUploader'
import { RetrainButton } from '../components/training/RetrainButton'
import { TrainingStatus } from '../components/training/TrainingStatus'
import {
  ApiClientError,
  getHealth,
  triggerRetraining,
  uploadTrainingData,
} from '../services/api'
import type { RetrainResponse, UploadSummaryResponse } from '../types/model'

export function Training() {
  const [className, setClassName] = useState('plastic')
  const [files, setFiles] = useState<File[]>([])
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadSummary, setUploadSummary] = useState<UploadSummaryResponse | null>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)

  const [currentVersion, setCurrentVersion] = useState<string | null>(null)
  const [epochs, setEpochs] = useState(3)
  const [dryRun, setDryRun] = useState(false)
  const [retraining, setRetraining] = useState(false)
  const [retrainResult, setRetrainResult] = useState<RetrainResponse | null>(null)
  const [retrainError, setRetrainError] = useState<string | null>(null)

  const refreshVersion = useCallback(async () => {
    try {
      const health = await getHealth()
      setCurrentVersion(health.model_version)
    } catch {
      /* version display is best-effort */
    }
  }, [])

  useEffect(() => {
    void refreshVersion()
  }, [refreshVersion])

  const handleUpload = async () => {
    if (!files.length) {
      setUploadError('Select at least one image to upload.')
      return
    }
    setUploading(true)
    setUploadError(null)
    setUploadSummary(null)
    setUploadProgress(0)
    try {
      const summary = await uploadTrainingData(files, className, setUploadProgress)
      setUploadSummary(summary)
      if (summary.accepted === 0 && summary.errors.length) {
        setUploadError(summary.errors.join(' · '))
      } else {
        setFiles([])
      }
    } catch (err) {
      setUploadError(
        err instanceof ApiClientError ? err.message : 'Upload failed. Please try again.',
      )
    } finally {
      setUploading(false)
    }
  }

  const handleRetrain = async () => {
    setRetraining(true)
    setRetrainError(null)
    setRetrainResult(null)
    try {
      const result = await triggerRetraining({
        mode: 'sync',
        epochs,
        dry_run: dryRun,
        bump: 'minor',
      })
      setRetrainResult(result)
      await refreshVersion()
    } catch (err) {
      setRetrainError(
        err instanceof ApiClientError
          ? err.message
          : 'Retraining failed. Check the API logs and try again.',
      )
    } finally {
      setRetraining(false)
    }
  }

  return (
    <Layout onRefresh={() => void refreshVersion()} refreshing={retraining}>
      <div className="mx-auto grid max-w-6xl grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          <DatasetUploader
            className={className}
            onClassNameChange={setClassName}
            files={files}
            onFilesChange={setFiles}
            uploading={uploading}
            progress={uploadProgress}
            disabled={retraining}
          />

          <button
            type="button"
            onClick={() => void handleUpload()}
            disabled={uploading || retraining || files.length === 0}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-brand bg-white px-4 py-3 text-sm font-semibold text-brand transition hover:bg-brand-soft disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Upload className="h-4 w-4" aria-hidden />
            {uploading ? 'Uploading…' : 'Upload training data'}
          </button>

          {uploadError ? (
            <div
              className="flex items-start gap-2 rounded-lg border border-danger/30 bg-danger/5 px-3 py-2 text-sm text-danger"
              role="alert"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
              <span>{uploadError}</span>
            </div>
          ) : null}

          {uploadSummary ? (
            <div className="flex items-start gap-2 rounded-lg border border-ok/30 bg-ok/5 px-3 py-2 text-sm text-ok">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
              <div>
                <p className="font-semibold">Upload complete</p>
                <p className="mt-0.5 text-ok/90">
                  Accepted {uploadSummary.accepted} · Rejected {uploadSummary.rejected} · Duplicates{' '}
                  {uploadSummary.duplicates}
                  {uploadSummary.class_name ? ` · Class: ${uploadSummary.class_name}` : ''}
                </p>
              </div>
            </div>
          ) : null}
        </div>

        <div className="space-y-6">
          <RetrainButton
            onClick={() => void handleRetrain()}
            loading={retraining}
            disabled={uploading}
            epochs={epochs}
            onEpochsChange={setEpochs}
            dryRun={dryRun}
            onDryRunChange={setDryRun}
          />
          <TrainingStatus
            currentVersion={currentVersion}
            result={retrainResult}
            error={retrainError}
            loading={retraining}
          />
        </div>
      </div>
    </Layout>
  )
}
