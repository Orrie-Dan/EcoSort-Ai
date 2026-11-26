import { AlertTriangle } from 'lucide-react'
import type { PredictionResponse } from '../../types/model'
import { LOW_CONFIDENCE_PCT, binFromLabel, toPct } from '../../theme'
import { formatMs, titleCase } from '../../utils/format'

interface PredictionResultProps {
  result: PredictionResponse
}

function formatDuration(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : formatMs(ms, 0)
}

export function PredictionResult({ result }: PredictionResultProps) {
  const bin = binFromLabel(result.recommended_bin)
  const confidence = toPct(result.confidence)
  const lowConfidence = confidence < LOW_CONFIDENCE_PCT

  return (
    <section aria-live="polite" aria-labelledby="prediction-result-heading" className="space-y-4">
      <div className="card overflow-hidden" title={result.recommended_bin}>
        <div className="h-1.5" style={{ background: bin.color }} aria-hidden />
        <div className="px-5 pt-5 pb-6">
          <p className="footnote">Put it in the</p>
          <h2
            id="prediction-result-heading"
            className="mt-0.5 font-display text-[44px] leading-none font-bold tracking-[-0.03em]"
            style={{ color: bin.kind === 'black' ? undefined : bin.color }}
          >
            {bin.name}
          </h2>
          <p className="mt-2 text-[17px] text-label-2">{bin.stream}</p>
        </div>
      </div>

      {lowConfidence ? (
        <div className="alert" role="note">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-yellow" strokeWidth={1.75} aria-hidden />
          <p>
            <span className="font-semibold">Not sure about this one.</span>{' '}
            <span className="text-label-2">
              The model is only {confidence.toFixed(0)}% confident. Check the item before sorting
              it. It may be dirty or made of mixed materials.
            </span>
          </p>
        </div>
      ) : null}

      <dl className="group-list">
        <div className="group-row">
          <dt>Material</dt>
          <dd>
            {titleCase(result.prediction)}
            {result.category ? ` · ${titleCase(result.category)}` : ''}
          </dd>
        </div>
        <div className="group-row">
          <dt>Confidence</dt>
          <dd>{confidence.toFixed(1)}%</dd>
        </div>
        <div className="group-row">
          <dt>Model</dt>
          <dd>{result.model_version}</dd>
        </div>
        <div className="group-row">
          <dt>Time</dt>
          <dd>{formatDuration(result.processing_time_ms)}</dd>
        </div>
      </dl>
    </section>
  )
}
