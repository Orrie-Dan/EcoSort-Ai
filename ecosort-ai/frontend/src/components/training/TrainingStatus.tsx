import { CheckCircle2, CircleDashed, XCircle } from 'lucide-react'
import type { RetrainResponse } from '../../types/model'
import { formatDate } from '../../utils/format'

interface TrainingStatusProps {
  currentVersion: string | null
  result: RetrainResponse | null
  error: string | null
  loading: boolean
}

export function TrainingStatus({
  currentVersion,
  result,
  error,
  loading,
}: TrainingStatusProps) {
  const status = loading ? 'running' : error ? 'failed' : result?.status ?? 'idle'

  const StatusIcon =
    status === 'running'
      ? CircleDashed
      : error || result?.status === 'failed'
        ? XCircle
        : result
          ? CheckCircle2
          : CircleDashed

  const statusColor =
    status === 'running'
      ? 'text-warn'
      : error || result?.status === 'failed'
        ? 'text-danger'
        : result
          ? 'text-ok'
          : 'text-ink-muted'

  return (
    <section className="panel p-5" aria-labelledby="training-status-heading" aria-live="polite">
      <h2 id="training-status-heading" className="font-display text-lg font-semibold text-ink">
        Training status
      </h2>

      <dl className="mt-4 space-y-3 text-sm">
        <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
          <dt className="text-ink-muted">Current model version</dt>
          <dd className="font-semibold text-ink">{currentVersion ?? '—'}</dd>
        </div>

        <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
          <dt className="text-ink-muted">Job status</dt>
          <dd className={`inline-flex items-center gap-1.5 font-semibold capitalize ${statusColor}`}>
            <StatusIcon className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} aria-hidden />
            {status}
          </dd>
        </div>

        {result ? (
          <>
            <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
              <dt className="text-ink-muted">Job ID</dt>
              <dd className="font-mono text-xs text-ink">{result.job_id}</dd>
            </div>
            <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
              <dt className="text-ink-muted">New / candidate version</dt>
              <dd className="font-semibold text-ink">{result.model_version ?? '—'}</dd>
            </div>
            <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
              <dt className="text-ink-muted">Promoted</dt>
              <dd className="font-semibold text-ink">{result.promoted ? 'Yes' : 'No'}</dd>
            </div>
            <div className="flex items-center justify-between gap-3 border-b border-border pb-3">
              <dt className="text-ink-muted">Images merged</dt>
              <dd className="font-semibold text-ink">
                {result.uploaded_images_merged ?? '—'}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="text-ink-muted">Finished</dt>
              <dd className="text-ink">{formatDate(result.finished_at_utc)}</dd>
            </div>
            {result.acceptance_reasons?.length ? (
              <div className="rounded-lg bg-surface px-3 py-2 text-ink-muted">
                <p className="mb-1 text-xs font-medium uppercase tracking-wide">Notes</p>
                <ul className="list-inside list-disc space-y-0.5">
                  {result.acceptance_reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </>
        ) : null}

        {error ? (
          <p className="rounded-lg border border-danger/30 bg-danger/5 px-3 py-2 text-danger" role="alert">
            {error}
          </p>
        ) : null}

        {!result && !error && !loading ? (
          <p className="text-ink-muted">No retraining job has been started in this session yet.</p>
        ) : null}
      </dl>
    </section>
  )
}
