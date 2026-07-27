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

interface ConfidenceChartProps {
  probabilities: Record<string, number> | null | undefined
  predictedClass?: string
}

const COLORS = ['#0d7a57', '#1a9b6e', '#2f6f5e', '#4a8f78', '#6aa891', '#8fc0ab']

export function ConfidenceChart({ probabilities, predictedClass }: ConfidenceChartProps) {
  if (!probabilities || Object.keys(probabilities).length === 0) {
    return null
  }

  const data = Object.entries(probabilities)
    .map(([name, value]) => {
      const pct = value <= 1 ? value * 100 : value
      return { name: titleCase(name), value: pct, raw: name }
    })
    .sort((a, b) => b.value - a.value)

  return (
    <section className="panel p-5" aria-labelledby="confidence-chart-heading">
      <h3 id="confidence-chart-heading" className="font-display text-base font-semibold text-ink">
        Class probabilities
      </h3>
      <p className="mt-0.5 text-xs text-ink-muted">Softmax confidence across waste classes</p>

      <div className="mt-4 h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#d5e0da" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 100]}
              tick={{ fill: '#3d5248', fontSize: 11 }}
              unit="%"
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="name"
              width={88}
              tick={{ fill: '#3d5248', fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Confidence']}
              contentStyle={{ borderRadius: 10, border: '1px solid #d5e0da' }}
            />
            <Bar dataKey="value" radius={[0, 6, 6, 0]} barSize={16}>
              {data.map((entry, index) => {
                const isPredicted =
                  predictedClass &&
                  entry.raw.toLowerCase() === predictedClass.toLowerCase()
                return (
                  <Cell
                    key={entry.name}
                    fill={isPredicted ? '#0d7a57' : COLORS[index % COLORS.length]}
                    opacity={isPredicted ? 1 : 0.75}
                  />
                )
              })}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
