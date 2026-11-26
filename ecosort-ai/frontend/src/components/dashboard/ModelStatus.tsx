import type { HealthResponse, ModelMetricsResponse } from '../../types/model'
import { healthTone, relativeDayLabel } from '../../utils/format'

interface ModelStatusProps {
  health: HealthResponse | null
  metrics: ModelMetricsResponse | null
  loading?: boolean
}

const STATUS = {
  ok: { label: 'Healthy', dot: 'bg-accent' },
  warn: { label: 'Degraded', dot: 'bg-yellow' },
  danger: { label: 'Error', dot: 'bg-red' },
  neutral: { label: 'Unknown', dot: 'bg-label-3' },
}

export function ModelStatus({ health, metrics, loading }: ModelStatusProps) {
  const status = STATUS[healthTone(health?.status)]
  const pending = Boolean(loading && !health && !metrics)

  const rows: Array<[string, string]> = [
    ['Version', metrics?.model_version || health?.model_version || '—'],
    ['Last retrained', relativeDayLabel(metrics?.training_date)],
    ['Weights', health?.model_loaded === false ? 'Not loaded' : health ? 'Loaded' : '—'],
  ]

  return (
    <section aria-labelledby="model-status-heading">
      <h2 id="model-status-heading" className="section-label">
        Production model
      </h2>
      <dl className="group-list">
        <div className="group-row">
          <dt>Status</dt>
          <dd className="flex items-center gap-2">
            {pending ? (
              <span className="skeleton block h-4 w-16" />
            ) : (
              <>
                <span className={`dot ${status.dot}`} aria-hidden />
                {status.label}
              </>
            )}
          </dd>
        </div>
        {rows.map(([label, value]) => (
          <div key={label} className="group-row">
            <dt>{label}</dt>
            <dd>{pending ? <span className="skeleton block h-4 w-14" /> : value}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}
