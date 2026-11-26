import { Minus, Plus } from 'lucide-react'

interface RetrainButtonProps {
  onClick: () => void
  loading: boolean
  disabled?: boolean
  epochs: number
  onEpochsChange: (epochs: number) => void
  dryRun: boolean
  onDryRunChange: (value: boolean) => void
}

const MIN_EPOCHS = 1
const MAX_EPOCHS = 50

export function RetrainButton({
  onClick,
  loading,
  disabled = false,
  epochs,
  onEpochsChange,
  dryRun,
  onDryRunChange,
}: RetrainButtonProps) {
  const locked = loading || disabled
  const clamp = (n: number) => Math.min(MAX_EPOCHS, Math.max(MIN_EPOCHS, n))

  return (
    <section aria-labelledby="retrain-heading">
      <h2 id="retrain-heading" className="section-label">
        Retrain
      </h2>
      <div className="group-list">
        <div className="group-row">
          <label htmlFor="epochs">Epochs</label>
          <div className="flex items-center gap-1 rounded-[var(--radius-control)] bg-raised p-0.5">
            <button
              type="button"
              className="flex h-7 w-8 items-center justify-center rounded-[8px] text-label hover:bg-pressed disabled:opacity-30"
              onClick={() => onEpochsChange(clamp(epochs - 1))}
              disabled={locked || epochs <= MIN_EPOCHS}
              aria-label="Fewer epochs"
            >
              <Minus className="h-4 w-4" strokeWidth={2} />
            </button>
            <input
              id="epochs"
              type="number"
              min={MIN_EPOCHS}
              max={MAX_EPOCHS}
              value={epochs}
              onChange={(e) => onEpochsChange(clamp(Number(e.target.value) || 1))}
              disabled={locked}
              className="w-9 [appearance:textfield] bg-transparent text-center text-label tabular-nums outline-none disabled:opacity-40 [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
            />
            <button
              type="button"
              className="flex h-7 w-8 items-center justify-center rounded-[8px] text-label hover:bg-pressed disabled:opacity-30"
              onClick={() => onEpochsChange(clamp(epochs + 1))}
              disabled={locked || epochs >= MAX_EPOCHS}
              aria-label="More epochs"
            >
              <Plus className="h-4 w-4" strokeWidth={2} />
            </button>
          </div>
        </div>
        <div className="group-row">
          <span id="dry-run-label">Dry run</span>
          <button
            type="button"
            role="switch"
            aria-checked={dryRun}
            aria-labelledby="dry-run-label"
            onClick={() => onDryRunChange(!dryRun)}
            disabled={locked}
            className={`relative h-[31px] w-[51px] shrink-0 rounded-full transition-colors duration-200 disabled:opacity-40 ${
              dryRun ? 'bg-accent' : 'bg-pressed'
            }`}
          >
            <span
              className={`absolute top-[2px] left-[2px] h-[27px] w-[27px] rounded-full bg-white shadow-[0_3px_8px_rgb(0_0_0/0.25)] transition-transform duration-200 ease-[var(--ease-out)] ${
                dryRun ? 'translate-x-5' : ''
              }`}
            />
          </button>
        </div>
      </div>
      <p className="footnote mt-2 px-4">
        {dryRun
          ? 'The new model is trained and evaluated, but production is not changed.'
          : 'If the new model passes evaluation, it replaces the production model.'}
      </p>

      <button
        type="button"
        onClick={onClick}
        disabled={locked}
        className="btn-primary mt-5 w-full py-3 text-[17px]"
      >
        {loading ? 'Retraining…' : 'Start Retraining'}
      </button>
      {loading ? (
        <p className="footnote mt-3 text-center" aria-live="polite">
          This can take several minutes, depending on the dataset and epochs.
        </p>
      ) : null}
    </section>
  )
}
