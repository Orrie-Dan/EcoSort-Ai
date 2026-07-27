import { useCallback, useEffect, useState } from 'react'
import { AlertCircle } from 'lucide-react'
import { DatasetChart } from '../components/charts/DatasetChart'
import { MetricsChart } from '../components/charts/MetricsChart'
import { PerformanceChart } from '../components/charts/PerformanceChart'
import { PredictionAnalytics } from '../components/charts/PredictionAnalytics'
import { ModelStatus } from '../components/dashboard/ModelStatus'
import { PredictionStats } from '../components/dashboard/PredictionStats'
import { Layout } from '../components/layout/Layout'
import { usePredictionHistory } from '../context/PredictionHistoryContext'
import { ApiClientError, getHealth, getMetrics, getRuntimeMetrics } from '../services/api'
import type { HealthResponse, ModelMetricsResponse, RuntimeMetrics } from '../types/model'

export function Dashboard() {
  const { entries } = usePredictionHistory()
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null)
  const [runtime, setRuntime] = useState<RuntimeMetrics | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [healthRes, metricsRes, runtimeRes] = await Promise.all([
        getHealth(),
        getMetrics(),
        getRuntimeMetrics(),
      ])
      setHealth(healthRes)
      setMetrics(metricsRes)
      setRuntime(runtimeRes)
    } catch (err) {
      const message =
        err instanceof ApiClientError
          ? err.message
          : 'Failed to load dashboard data.'
      setError(message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const classNames = metrics?.class_names ?? []

  return (
    <Layout onRefresh={() => void load()} refreshing={loading}>
      <div className="mx-auto max-w-7xl space-y-6">
        {error ? (
          <div
            className="flex items-start gap-3 rounded-xl border border-danger/30 bg-danger/5 px-4 py-3 text-sm text-danger"
            role="alert"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
            <div>
              <p className="font-semibold">Unable to load monitoring data</p>
              <p className="mt-0.5 opacity-90">{error}</p>
            </div>
          </div>
        ) : null}

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
          <div className="xl:col-span-1">
            <ModelStatus health={health} metrics={metrics} loading={loading} />
          </div>
          <div className="xl:col-span-2">
            <PredictionStats runtime={runtime} loading={loading} />
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <DatasetChart classNames={classNames} />
          <PerformanceChart metrics={metrics} />
        </div>

        <MetricsChart metrics={metrics} />
        <PredictionAnalytics entries={entries} classNames={classNames} />
      </div>
    </Layout>
  )
}
