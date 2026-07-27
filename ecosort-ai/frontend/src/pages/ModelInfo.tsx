import { useCallback, useEffect, useState } from 'react'
import { AlertCircle, BrainCircuit, Calendar, Grid3x3, Ruler } from 'lucide-react'
import { MetricsChart } from '../components/charts/MetricsChart'
import { Layout } from '../components/layout/Layout'
import { ApiClientError, getMetrics, getModelInfo } from '../services/api'
import type { ModelInfoResponse, ModelMetricsResponse } from '../types/model'
import { formatDate, formatPercent, titleCase } from '../utils/format'

export function ModelInfo() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null)
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [modelRes, metricsRes] = await Promise.all([getModelInfo(), getMetrics()])
      setInfo(modelRes)
      setMetrics(metricsRes)
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? err.message
          : 'Failed to load model information.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const classes = info?.class_names ?? metrics?.class_names ?? []
  const dims = info?.input_dimensions ?? []
  const trainingMetrics = info?.training_metrics ?? {}

  return (
    <Layout onRefresh={() => void load()} refreshing={loading}>
      <div className="mx-auto max-w-6xl space-y-6">
        {error ? (
          <div
            className="flex items-start gap-3 rounded-xl border border-danger/30 bg-danger/5 px-4 py-3 text-sm text-danger"
            role="alert"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
            <div>
              <p className="font-semibold">Model information unavailable</p>
              <p className="mt-0.5 opacity-90">{error}</p>
            </div>
          </div>
        ) : null}

        <section className="panel overflow-hidden">
          <div className="border-b border-border bg-gradient-to-r from-brand-soft/80 to-transparent px-5 py-5">
            <p className="text-xs font-semibold uppercase tracking-wider text-brand">Model card</p>
            <h2 className="mt-1 font-display text-2xl font-semibold text-ink">
              {info?.active_model ?? (loading ? 'Loading…' : 'EcoSort Classifier')}
            </h2>
            <p className="mt-1 text-sm text-ink-muted">
              Version {info?.model_version ?? metrics?.model_version ?? '—'}
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-2 lg:grid-cols-4">
            <InfoTile
              icon={BrainCircuit}
              label="Architecture"
              value="CNN / transfer learning classifier"
            />
            <InfoTile
              icon={Calendar}
              label="Training date"
              value={formatDate(info?.creation_date ?? metrics?.training_date)}
            />
            <InfoTile
              icon={Grid3x3}
              label="Classes"
              value={String(
                info?.total_classes ??
                  metrics?.number_of_classes ??
                  (classes.length > 0 ? classes.length : '—'),
              )}
            />
            <InfoTile
              icon={Ruler}
              label="Input size"
              value={
                dims.length
                  ? dims.join(' × ')
                  : metrics?.input_image_size
                    ? `${metrics.input_image_size} × ${metrics.input_image_size} × 3`
                    : '—'
              }
            />
          </div>
        </section>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <section className="panel p-5">
            <h3 className="font-display text-base font-semibold text-ink">Waste classes</h3>
            <p className="mt-0.5 text-xs text-ink-muted">Labels the production model can predict</p>
            {loading && !classes.length ? (
              <div className="mt-4 space-y-2" aria-busy="true">
                <div className="h-8 animate-pulse rounded bg-border" />
                <div className="h-8 animate-pulse rounded bg-border" />
              </div>
            ) : (
              <ul className="mt-4 flex flex-wrap gap-2">
                {classes.map((name) => (
                  <li
                    key={name}
                    className="rounded-md border border-border bg-surface px-3 py-1.5 text-sm font-medium text-ink"
                  >
                    {titleCase(name)}
                  </li>
                ))}
                {!classes.length ? (
                  <li className="text-sm text-ink-muted">No class names reported by the API.</li>
                ) : null}
              </ul>
            )}
          </section>

          <section className="panel p-5">
            <h3 className="font-display text-base font-semibold text-ink">Evaluation metrics</h3>
            <p className="mt-0.5 text-xs text-ink-muted">From active model metadata</p>
            <dl className="mt-4 grid grid-cols-2 gap-3">
              {(
                [
                  ['Accuracy', metrics?.accuracy ?? trainingMetrics.accuracy],
                  ['Precision', metrics?.precision ?? trainingMetrics.precision_macro],
                  ['Recall', metrics?.recall ?? trainingMetrics.recall_macro],
                  ['F1 score', metrics?.f1_score ?? trainingMetrics.f1_macro],
                ] as const
              ).map(([label, value]) => (
                <div key={label} className="rounded-lg bg-surface px-3 py-3">
                  <dt className="text-xs uppercase tracking-wide text-ink-muted">{label}</dt>
                  <dd className="mt-1 font-display text-lg font-semibold text-ink">
                    {formatPercent(value)}
                  </dd>
                </div>
              ))}
            </dl>
          </section>
        </div>

        <MetricsChart metrics={metrics} />
      </div>
    </Layout>
  )
}

function InfoTile({
  icon: Icon,
  label,
  value,
}: {
  icon: typeof BrainCircuit
  label: string
  value: string
}) {
  return (
    <div className="rounded-lg border border-border bg-surface px-4 py-3">
      <div className="mb-2 flex items-center gap-2 text-brand">
        <Icon className="h-4 w-4" aria-hidden />
        <span className="text-xs font-medium uppercase tracking-wide text-ink-muted">{label}</span>
      </div>
      <p className="text-sm font-semibold text-ink">{value}</p>
    </div>
  )
}
