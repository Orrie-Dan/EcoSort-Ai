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
import type { PredictionLogEntry } from '../../types/model'
import { titleCase } from '../../utils/format'

interface PredictionAnalyticsProps {
  entries: PredictionLogEntry[]
  classNames: string[]
}

const BAR_COLORS = ['#0d7a57', '#1a9b6e', '#2f6f5e', '#4a8f78', '#6aa891', '#8fc0ab']

function ConfidenceBins({ entries }: { entries: PredictionLogEntry[] }) {
  const bins = [
    { label: '0–50%', min: 0, max: 50 },
    { label: '50–70%', min: 50, max: 70 },
    { label: '70–85%', min: 70, max: 85 },
    { label: '85–95%', min: 85, max: 95 },
    { label: '95–100%', min: 95, max: 101 },
  ]

  const data = bins.map((bin) => ({
    label: bin.label,
    count: entries.filter((e) => {
      const c = e.confidence <= 1 ? e.confidence * 100 : e.confidence
      return c >= bin.min && c < bin.max
    }).length,
  }))

  return (
    <div className="h-56 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#d5e0da" vertical={false} />
          <XAxis dataKey="label" tick={{ fill: '#3d5248', fontSize: 11 }} tickLine={false} />
          <YAxis allowDecimals={false} tick={{ fill: '#3d5248', fontSize: 11 }} axisLine={false} tickLine={false} />
          <Tooltip contentStyle={{ borderRadius: 10, border: '1px solid #d5e0da' }} />
          <Bar dataKey="count" fill="#1f6f8b" radius={[6, 6, 0, 0]} name="Predictions" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export function PredictionAnalytics({ entries, classNames }: PredictionAnalyticsProps) {
  const names = classNames.length
    ? classNames
    : ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

  const byCategory = names.map((name, index) => {
    const key = name.toLowerCase()
    const count = entries.filter(
      (e) => e.prediction.toLowerCase() === key || e.prediction.toLowerCase() === name.toLowerCase(),
    ).length
    return {
      name: titleCase(name),
      count,
      fill: BAR_COLORS[index % BAR_COLORS.length],
    }
  })

  return (
    <section className="panel p-5" aria-labelledby="prediction-analytics-heading">
      <div className="mb-4">
        <h3
          id="prediction-analytics-heading"
          className="font-display text-base font-semibold text-ink"
        >
          Prediction analytics
        </h3>
        <p className="mt-0.5 text-xs text-ink-muted">
          Session predictions ({entries.length} recorded in this browser session)
        </p>
      </div>

      {entries.length === 0 ? (
        <p className="rounded-lg border border-dashed border-border bg-surface px-4 py-10 text-center text-sm text-ink-muted">
          Run predictions on the Prediction page to populate category and confidence charts.
        </p>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <p className="mb-2 text-xs font-medium uppercase tracking-wide text-ink-muted">
              Predictions by category
            </p>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={byCategory} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#d5e0da" vertical={false} />
                  <XAxis dataKey="name" tick={{ fill: '#3d5248', fontSize: 11 }} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fill: '#3d5248', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ borderRadius: 10, border: '1px solid #d5e0da' }} />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]} name="Count">
                    {byCategory.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div>
            <p className="mb-2 text-xs font-medium uppercase tracking-wide text-ink-muted">
              Confidence distribution
            </p>
            <ConfidenceBins entries={entries} />
          </div>
        </div>
      )}
    </section>
  )
}
