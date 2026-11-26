import { useCallback, useEffect, useState } from 'react'
import { MetricsChart } from '../components/charts/MetricsChart'
import { PredictionAnalytics } from '../components/charts/PredictionAnalytics'
import { ModelStatus } from '../components/dashboard/ModelStatus'
import { PredictionStats } from '../components/dashboard/PredictionStats'
import { ErrorNotice } from '../components/layout/ErrorNotice'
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
      setError(err instanceof ApiClientError ? err.message : 'Failed to load dashboard data.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  return (
    <Layout onRefresh={() => void load()} refreshing={loading}>
      <div className="space-y-10">
        {error ? <ErrorNotice title="Couldn’t load the dashboard" message={error} /> : null}

        <PredictionStats runtime={runtime} loading={loading} />

        <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
          <ModelStatus health={health} metrics={metrics} loading={loading} />
          <MetricsChart metrics={metrics} />
        </div>

        <PredictionAnalytics entries={entries} classNames={metrics?.class_names ?? []} />
      </div>
    </Layout>
  )
}
