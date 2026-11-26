import type { ModelMetricsResponse } from '../../types/model'
import { toPct } from '../../theme'
import { formatPercent } from '../../utils/format'

interface MetricsChartProps {
  metrics: ModelMetricsResponse | null
  /** Section heading shown above the list. */
  title?: string
}

const METRICS = [
  { key: 'accuracy', name: 'Accuracy' },
  { key: 'precision', name: 'Precision' },
  { key: 'recall', name: 'Recall' },
  { key: 'f1_score', name: 'F1 score' },
] as const

/** Evaluation metrics as a list with thin meters (macro averages). */
export function MetricsChart({ metrics, title = 'Evaluation' }: MetricsChartProps) {
  return (
    <section aria-labelledby="metrics-heading">
      <h2 id="metrics-heading" className="section-label">
        {title}
      </h2>
      <ul className="group-list">
        {METRICS.map(({ key, name }) => {
          const raw = metrics?.[key]
          const pct = toPct(raw)
          return (
            <li key={key} className="group-row">
              <span className="w-24 shrink-0">{name}</span>
              <span className="flex flex-1 items-center gap-3">
                <span
                  className="h-1 flex-1 overflow-hidden rounded-full bg-raised"
                  role="meter"
                  aria-label={name}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(pct)}
                >
                  <span
                    className="block h-full rounded-full bg-accent transition-[width] duration-500 ease-[var(--ease-out)]"
                    style={{ width: `${pct}%` }}
                  />
                </span>
                <span className="w-14 text-right">{formatPercent(raw)}</span>
              </span>
            </li>
          )
        })}
      </ul>
      <p className="footnote mt-2 px-4">Macro averages across all classes, from the model’s evaluation run.</p>
    </section>
  )
}
