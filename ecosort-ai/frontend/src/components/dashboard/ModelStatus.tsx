import { CheckCircle2, AlertTriangle, XCircle, HelpCircle } from 'lucide-react'
import type { HealthResponse, ModelMetricsResponse } from '../../types/model'
import { formatPercent, healthTone, relativeDayLabel } from '../../utils/format'

interface ModelStatusProps {
  health: HealthResponse | null
  metrics: ModelMetricsResponse | null
  loading?: boolean
}

export function ModelStatus({ health, metrics, loading }: ModelStatusProps) {
  const tone = healthTone(health?.status)
  const StatusIcon =
    tone === 'ok' ? CheckCircle2 : tone === 'warn' ? AlertTriangle : tone === 'danger' ? XCircle : HelpCircle

  const statusLabel =
    tone === 'ok' ? 'Healthy' : tone === 'warn' ? 'Degraded' : tone === 'danger' ? 'Error' : 'Unknown'

  const statusColor =
    tone === 'ok'
      ? 'text-ok'
      : tone === 'warn'
        ? 'text-warn'
        : tone === 'danger'
          ? 'text-danger'
          : 'text-ink-muted'

  return (
    <section className="panel overflow-hidden" aria-labelledby="model-health-heading">
      <div className="border-b border-border bg-gradient-to-r from-brand-soft/80 to-transparent px-5 py-4">
        <p className="text-xs font-semibold uppercase tracking-wider text-brand">Production model</p>
        <h2 id="model-health-heading" className="mt-1 font-display text-xl font-semibold text-ink">
          EcoSort AI Model
        </h2>
      </div>

      {loading && !health && !metrics ? (
        <div className="space-y-3 p-5" aria-busy="true">
          <div className="h-4 w-1/3 animate-pulse rounded bg-border" />
          <div className="h-4 w-1/2 animate-pulse rounded bg-border" />
          <div className="h-4 w-2/5 animate-pulse rounded bg-border" />
        </div>
      ) : (
        <dl className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-2">
          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-ink-muted">Status</dt>
            <dd className={`mt-1 flex items-center gap-2 text-base font-semibold ${statusColor}`}>
              <StatusIcon className="h-5 w-5" aria-hidden />
              {statusLabel}
              {health?.model_loaded === false ? (
                <span className="text-sm font-normal text-ink-muted">(model not loaded)</span>
              ) : null}
            </dd>
          </div>

          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-ink-muted">Version</dt>
            <dd className="mt-1 font-display text-base font-semibold text-ink">
              {metrics?.model_version || health?.model_version || '—'}
            </dd>
          </div>

          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-ink-muted">Accuracy</dt>
            <dd className="mt-1 font-display text-base font-semibold text-ink">
              {formatPercent(metrics?.accuracy)}
            </dd>
          </div>

          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-ink-muted">F1 score</dt>
            <dd className="mt-1 font-display text-base font-semibold text-ink">
              {formatPercent(metrics?.f1_score)}
            </dd>
          </div>

          <div className="sm:col-span-2">
            <dt className="text-xs font-medium uppercase tracking-wide text-ink-muted">
              Last retrained
            </dt>
            <dd className="mt-1 text-base font-medium text-ink">
              {relativeDayLabel(metrics?.training_date)}
            </dd>
          </div>
        </dl>
      )}
    </section>
  )
}
