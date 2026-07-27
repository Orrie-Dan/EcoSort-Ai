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
import { titleCase } from '../../utils/format'

interface DatasetChartProps {
  classNames: string[]
  /** Optional known counts per class; falls back to equal taxonomy weights. */
  counts?: Record<string, number>
}

const COLORS = ['#0d7a57', '#1a9b6e', '#2f6f5e', '#4a8f78', '#6aa891', '#8fc0ab']

export function DatasetChart({ classNames, counts }: DatasetChartProps) {
  const names = classNames.length
    ? classNames
    : ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
  const hasCounts = Boolean(counts && Object.keys(counts).length > 0)

  const data = names.map((name, index) => ({
    name: titleCase(name),
    count: hasCounts ? (counts?.[name] ?? counts?.[name.toLowerCase()] ?? 0) : 1,
    fill: COLORS[index % COLORS.length],
  }))

  return (
    <section className="panel p-5" aria-labelledby="dataset-chart-heading">
      <div className="mb-4">
        <h3 id="dataset-chart-heading" className="font-display text-base font-semibold text-ink">
          Dataset distribution
        </h3>
        <p className="mt-0.5 text-xs text-ink-muted">
          {hasCounts
            ? 'Class counts from recent uploads / session activity'
            : 'Supported waste taxonomy (equal weight until upload stats are available)'}
        </p>
      </div>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#d5e0da" vertical={false} />
            <XAxis
              dataKey="name"
              tick={{ fill: '#3d5248', fontSize: 11 }}
              axisLine={{ stroke: '#b4c7bc' }}
              tickLine={false}
            />
            <YAxis
              allowDecimals={false}
              tick={{ fill: '#3d5248', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ fill: 'rgba(13, 122, 87, 0.06)' }}
              contentStyle={{
                borderRadius: 10,
                border: '1px solid #d5e0da',
                boxShadow: '0 8px 24px rgba(15,28,23,0.08)',
              }}
            />
            <Bar dataKey="count" radius={[6, 6, 0, 0]} name="Samples">
              {data.map((entry) => (
                <Cell key={entry.name} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
