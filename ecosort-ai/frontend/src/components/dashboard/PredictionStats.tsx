import { Clock3, Images, Radar, Timer } from 'lucide-react'
import type { RuntimeMetrics } from '../../types/model'
import { formatMs, formatUptime } from '../../utils/format'
import { MetricCard } from './MetricCard'

interface PredictionStatsProps {
  runtime: RuntimeMetrics | null
  loading?: boolean
}

export function PredictionStats({ runtime, loading }: PredictionStatsProps) {
  const cards = [
    {
      label: 'Total predictions',
      value: loading && !runtime ? '…' : String(runtime?.total_predictions ?? 0),
      hint: runtime?.failed_predictions
        ? `${runtime.failed_predictions} failed`
        : 'Successful inferences',
      icon: Radar,
      tone: 'brand' as const,
    },
    {
      label: 'Average latency',
      value: loading && !runtime ? '…' : formatMs(runtime?.average_prediction_time_ms),
      hint: 'Mean prediction time',
      icon: Timer,
      tone: 'default' as const,
    },
    {
      label: 'Model uptime',
      value: loading && !runtime ? '…' : formatUptime(runtime?.uptime_seconds),
      hint: 'API process uptime',
      icon: Clock3,
      tone: 'ok' as const,
    },
    {
      label: 'Images processed',
      value:
        loading && !runtime
          ? '…'
          : String(
              (runtime?.total_predictions ?? 0) + (runtime?.total_uploaded_files ?? 0),
            ),
      hint: `${runtime?.total_uploaded_files ?? 0} training uploads`,
      icon: Images,
      tone: 'default' as const,
    },
  ]

  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {cards.map((card) => (
        <MetricCard key={card.label} {...card} />
      ))}
    </div>
  )
}
