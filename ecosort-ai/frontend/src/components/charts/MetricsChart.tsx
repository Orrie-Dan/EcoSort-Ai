import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ModelMetricsResponse } from '../../types/model'
import { formatPercent } from '../../utils/format'

interface MetricsChartProps {
  metrics: ModelMetricsResponse | null
}

function toPct(value: number | null | undefined): number {
  if (value == null || Number.isNaN(value)) return 0
  return value <= 1 ? value * 100 : value
}

const COLORS = ['#0d7a57', '#1f6f8b', '#c45c26', '#047857']

export function MetricsChart({ metrics }: MetricsChartProps) {
  const data = [
    { name: 'Accuracy', value: toPct(metrics?.accuracy) },
    { name: 'Precision', value: toPct(metrics?.precision) },
    { name: 'Recall', value: toPct(metrics?.recall) },
    { name: 'F1 score', value: toPct(metrics?.f1_score) },
  ]

  return (
    <section className="panel p-5" aria-labelledby="metrics-chart-heading">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h3 id="metrics-chart-heading" className="font-display text-base font-semibold text-ink">
            Evaluation metrics
          </h3>
          <p className="mt-0.5 text-xs text-ink-muted">
            Version {metrics?.model_version ?? '—'}
          </p>
        </div>
        <p className="text-xs text-ink-muted">
          Macro averages · {formatPercent(metrics?.f1_score)} F1
        </p>
      </div>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#d5e0da" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 100]}
              tick={{ fill: '#3d5248', fontSize: 11 }}
              axisLine={{ stroke: '#b4c7bc' }}
              tickLine={false}
              unit="%"
            />
            <YAxis
              type="category"
              dataKey="name"
              width={80}
              tick={{ fill: '#3d5248', fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Score']}
              contentStyle={{
                borderRadius: 10,
                border: '1px solid #d5e0da',
              }}
            />
            <Bar dataKey="value" radius={[0, 6, 6, 0]} barSize={18}>
              {data.map((entry, index) => (
                <Cell key={entry.name} fill={COLORS[index % COLORS.length]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
