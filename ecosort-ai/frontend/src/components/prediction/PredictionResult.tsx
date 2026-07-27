import { Clock, Layers, Package, Recycle } from 'lucide-react'
import type { PredictionResponse } from '../../types/model'
import { formatMs, formatPercent, titleCase } from '../../utils/format'

interface PredictionResultProps {
  result: PredictionResponse
}

export function PredictionResult({ result }: PredictionResultProps) {
  const displayClass = result.category
    ? titleCase(result.category)
    : titleCase(result.prediction)

  return (
    <section
      className="panel overflow-hidden"
      aria-live="polite"
      aria-labelledby="prediction-result-heading"
    >
      <div className="border-b border-border bg-gradient-to-r from-brand-soft to-transparent px-5 py-4">
        <p className="text-xs font-semibold uppercase tracking-wider text-brand">Prediction</p>
        <h2
          id="prediction-result-heading"
          className="mt-1 font-display text-2xl font-semibold tracking-tight text-ink"
        >
          {displayClass}
        </h2>
        {result.category ? (
          <p className="mt-1 text-sm text-ink-muted">
            Material class: <span className="font-medium text-ink">{titleCase(result.prediction)}</span>
          </p>
        ) : null}
      </div>

      <dl className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-2">
        <div className="rounded-lg bg-surface px-4 py-3">
          <dt className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-ink-muted">
            <Recycle className="h-3.5 w-3.5" aria-hidden />
            Confidence
          </dt>
          <dd className="mt-1 font-display text-xl font-semibold text-brand">
            {formatPercent(result.confidence)}
          </dd>
        </div>

        <div className="rounded-lg bg-surface px-4 py-3">
          <dt className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-ink-muted">
            <Package className="h-3.5 w-3.5" aria-hidden />
            Recommended
          </dt>
          <dd className="mt-1 text-base font-semibold text-ink">{result.recommended_bin}</dd>
        </div>

        <div className="rounded-lg bg-surface px-4 py-3">
          <dt className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-ink-muted">
            <Layers className="h-3.5 w-3.5" aria-hidden />
            Model version
          </dt>
          <dd className="mt-1 font-medium text-ink">{result.model_version}</dd>
        </div>

        <div className="rounded-lg bg-surface px-4 py-3">
          <dt className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-ink-muted">
            <Clock className="h-3.5 w-3.5" aria-hidden />
            Processing time
          </dt>
          <dd className="mt-1 font-medium text-ink">{formatMs(result.processing_time_ms)}</dd>
        </div>
      </dl>
    </section>
  )
}
