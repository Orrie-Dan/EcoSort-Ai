import type { RuntimeMetrics } from '../../types/model'
import { formatUptime } from '../../utils/format'

interface PredictionStatsProps {
  runtime: RuntimeMetrics | null
  loading?: boolean
}

function formatLatency(ms: number | null | undefined): string {
  if (ms == null || Number.isNaN(ms)) return '—'
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`
}

/** Summary row of runtime numbers. */
export function PredictionStats({ runtime, loading }: PredictionStatsProps) {
  const pending = Boolean(loading && !runtime)
  const stats = [
    {
      label: 'Predictions',
      value: String(runtime?.total_predictions ?? 0),
      note: runtime?.failed_predictions ? `${runtime.failed_predictions} failed` : null,
    },
    { label: 'Avg. latency', value: formatLatency(runtime?.average_prediction_time_ms), note: null },
    { label: 'Uptime', value: formatUptime(runtime?.uptime_seconds), note: null },
    { label: 'Training images', value: String(runtime?.total_uploaded_files ?? 0), note: null },
  ]

  return (
    <dl className="card grid grid-cols-2 md:grid-cols-4">
      {stats.map((stat, i) => (
        <div
          key={stat.label}
          className={`px-5 py-4 ${i % 2 === 1 ? 'border-l border-separator' : ''} ${
            i >= 2 ? 'border-t border-separator md:border-t-0' : ''
          } ${i === 2 ? 'md:border-l' : ''}`}
        >
          <dt className="footnote">{stat.label}</dt>
          <dd className="mt-1">
            {pending ? (
              <span className="skeleton block h-7 w-16" aria-busy="true" />
            ) : (
              <span className="font-display text-[28px] leading-tight font-semibold tracking-[-0.02em] tabular-nums">
                {stat.value}
              </span>
            )}
            {stat.note ? <span className="footnote ml-2 text-red">{stat.note}</span> : null}
          </dd>
        </div>
      ))}
    </dl>
  )
}
