import { useCallback, useEffect, useState } from 'react'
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
import { titleCase } from '../utils/format'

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
      <div className="grid grid-cols-1 items-start gap-12 lg:grid-cols-2">
        <div>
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
            className="btn-secondary mt-6 w-full py-3"
          >
            {uploading
              ? 'Uploading…'
              : files.length
                ? `Upload ${files.length} ${files.length === 1 ? 'Image' : 'Images'}`
                : 'Upload Images'}
          </button>
          <p className="footnote mt-3 text-center">Uploading doesn’t start retraining.</p>

          {uploadError ? (
            <p className="mt-4 px-1 text-[13px] text-red" role="alert">
              {uploadError}
            </p>
          ) : null}

          {uploadSummary ? (
            <div className="mt-6" role="status">
              <h3 className="section-label">Last upload</h3>
              <dl className="group-list">
                <div className="group-row">
                  <dt>Accepted</dt>
                  <dd>{uploadSummary.accepted}</dd>
                </div>
                <div className="group-row">
                  <dt>Rejected</dt>
                  <dd>{uploadSummary.rejected}</dd>
                </div>
                <div className="group-row">
                  <dt>Duplicates</dt>
                  <dd>{uploadSummary.duplicates}</dd>
                </div>
                {uploadSummary.class_name ? (
                  <div className="group-row">
                    <dt>Material</dt>
                    <dd>{titleCase(uploadSummary.class_name)}</dd>
                  </div>
                ) : null}
              </dl>
            </div>
          ) : null}
        </div>

        <div className="space-y-10">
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
