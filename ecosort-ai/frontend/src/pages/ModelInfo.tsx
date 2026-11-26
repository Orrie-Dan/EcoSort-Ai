import { useCallback, useEffect, useState } from 'react'
import { MetricsChart } from '../components/charts/MetricsChart'
import { ErrorNotice } from '../components/layout/ErrorNotice'
import { Layout } from '../components/layout/Layout'
import { ApiClientError, getMetrics, getModelInfo } from '../services/api'
import type { ModelInfoResponse, ModelMetricsResponse } from '../types/model'
import { binForMaterial } from '../theme'
import { formatDate, titleCase } from '../utils/format'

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
      setError(err instanceof ApiClientError ? err.message : 'Failed to load model information.')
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
  const pending = loading && !info && !metrics

  // Prefer /metrics; fall back to the training metrics in /model/info.
  const evaluation: ModelMetricsResponse | null = metrics ?? (info
    ? {
        model_version: info.model_version,
        training_date: info.creation_date,
        number_of_classes: info.total_classes,
        input_image_size: dims[0] ?? 0,
        accuracy: trainingMetrics.accuracy ?? null,
        precision: trainingMetrics.precision_macro ?? null,
        recall: trainingMetrics.recall_macro ?? null,
        f1_score: trainingMetrics.f1_macro ?? null,
        class_names: info.class_names,
      }
    : null)

  const details: Array<[string, string]> = [
    ['Version', info?.model_version ?? metrics?.model_version ?? '—'],
    ['Architecture', 'CNN, transfer learning'],
    ['Trained', formatDate(info?.creation_date ?? metrics?.training_date)],
    [
      'Input size',
      dims.length
        ? dims.join(' × ')
        : metrics?.input_image_size
          ? `${metrics.input_image_size} × ${metrics.input_image_size} × 3`
          : '—',
    ],
    ['Classes', String(info?.total_classes ?? metrics?.number_of_classes ?? (classes.length || '—'))],
  ]

  return (
    <Layout onRefresh={() => void load()} refreshing={loading}>
      <div className="space-y-10">
        {error ? <ErrorNotice title="Couldn’t load the model" message={error} /> : null}

        <div>
          {pending ? (
            <div className="skeleton h-8 w-72" aria-busy="true" />
          ) : (
            <p className="title">{info?.active_model ?? 'EcoSort classifier'}</p>
          )}
        </div>

        <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
          <section aria-labelledby="details-heading">
            <h2 id="details-heading" className="section-label">
              Details
            </h2>
            <dl className="group-list">
              {details.map(([label, value]) => (
                <div key={label} className="group-row">
                  <dt>{label}</dt>
                  <dd>{pending ? <span className="skeleton block h-4 w-20" /> : value}</dd>
                </div>
              ))}
            </dl>
          </section>

          <MetricsChart metrics={evaluation} />
        </div>

        <section aria-labelledby="classes-heading">
          <h2 id="classes-heading" className="section-label">
            Materials it recognises
          </h2>
          {pending ? (
            <div className="card space-y-3 p-4" aria-busy="true">
              <div className="skeleton h-4 w-1/2" />
              <div className="skeleton h-4 w-1/3" />
            </div>
          ) : classes.length ? (
            <ul className="group-list">
              {classes.map((name) => {
                const bin = binForMaterial(name)
                return (
                  <li key={name} className="group-row">
                    <span className="flex items-center gap-2.5">
                      <span className="dot" style={{ background: bin.color }} aria-hidden />
                      {titleCase(name)}
                    </span>
                    <span>{bin.name}</span>
                  </li>
                )
              })}
            </ul>
          ) : (
            <p className="footnote px-4">The API didn’t report any class names.</p>
          )}
        </section>
      </div>
    </Layout>
  )
}
