import type { RetrainResponse } from '../../types/model'
import { formatDate } from '../../utils/format'

interface TrainingStatusProps {
  currentVersion: string | null
  result: RetrainResponse | null
  error: string | null
  loading: boolean
}

export function TrainingStatus({ currentVersion, result, error, loading }: TrainingStatusProps) {
  const failed = Boolean(error) || result?.status === 'failed'
  const status = loading ? 'Running' : failed ? 'Failed' : result ? 'Finished' : 'Idle'
  const dot = loading ? 'bg-yellow' : failed ? 'bg-red' : result ? 'bg-accent' : 'bg-label-3'

  const rows: Array<[string, string]> = result
    ? [
        ['New version', result.model_version ?? '—'],
        ['Promoted', result.promoted ? 'Yes' : 'No'],
        ['Images merged', String(result.uploaded_images_merged ?? '—')],
        ['Finished', formatDate(result.finished_at_utc)],
        ['Job', result.job_id],
      ]
    : []

  return (
    <section aria-labelledby="training-status-heading" aria-live="polite">
      <h2 id="training-status-heading" className="section-label">
        Status
      </h2>
      <dl className="group-list">
        <div className="group-row">
          <dt>Production version</dt>
          <dd>{currentVersion ?? '—'}</dd>
        </div>
        <div className="group-row">
          <dt>Last job</dt>
          <dd className="flex items-center gap-2">
            <span className={`dot ${dot}`} aria-hidden />
            {status}
          </dd>
        </div>
        {rows.map(([label, value]) => (
          <div key={label} className="group-row">
            <dt>{label}</dt>
            <dd className={`truncate ${label === 'Job' ? 'font-mono text-[12px]' : ''}`}>{value}</dd>
          </div>
        ))}
      </dl>

      {result?.acceptance_reasons?.length ? (
        <div className="mt-6">
          <h3 className="section-label">Evaluation notes</h3>
          <ul className="group-list">
            {result.acceptance_reasons.map((reason) => (
              <li key={reason} className="group-row text-[14px]">
                {reason}
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {error ? (
        <p className="mt-3 px-4 text-[13px] text-red" role="alert">
          {error}
        </p>
      ) : null}

      {!result && !error && !loading ? (
        <p className="footnote mt-2 px-4">No retraining has run in this session.</p>
      ) : null}
    </section>
  )
}
