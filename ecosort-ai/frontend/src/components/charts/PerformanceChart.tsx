import {
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from 'recharts'
import type { ModelMetricsResponse } from '../../types/model'

interface PerformanceChartProps {
  metrics: ModelMetricsResponse | null
}

function toPct(value: number | null | undefined): number {
  if (value == null || Number.isNaN(value)) return 0
  return value <= 1 ? value * 100 : value
}

export function PerformanceChart({ metrics }: PerformanceChartProps) {
  const data = [
    { metric: 'Accuracy', value: toPct(metrics?.accuracy) },
    { metric: 'Precision', value: toPct(metrics?.precision) },
    { metric: 'Recall', value: toPct(metrics?.recall) },
    { metric: 'F1', value: toPct(metrics?.f1_score) },
  ]

  const hasData = data.some((d) => d.value > 0)

  return (
    <section className="panel p-5" aria-labelledby="performance-chart-heading">
      <div className="mb-4">
        <h3 id="performance-chart-heading" className="font-display text-base font-semibold text-ink">
          Model performance
        </h3>
        <p className="mt-0.5 text-xs text-ink-muted">
          Evaluation metrics from the active production model card
        </p>
      </div>

      {!hasData ? (
        <p className="flex h-64 items-center justify-center text-sm text-ink-muted">
          Metrics unavailable — ensure the API and model metadata are loaded.
        </p>
      ) : (
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <RadarChart data={data} cx="50%" cy="50%" outerRadius="70%">
              <PolarGrid stroke="#d5e0da" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: '#3d5248', fontSize: 12 }} />
              <Tooltip
                formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Score']}
                contentStyle={{
                  borderRadius: 10,
                  border: '1px solid #d5e0da',
                }}
              />
              <Radar
                name="Score"
                dataKey="value"
                stroke="#0d7a57"
                fill="#0d7a57"
                fillOpacity={0.28}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  )
}
