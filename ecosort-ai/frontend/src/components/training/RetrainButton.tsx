import { Loader2, RefreshCw } from 'lucide-react'

interface RetrainButtonProps {
  onClick: () => void
  loading: boolean
  disabled?: boolean
  epochs: number
  onEpochsChange: (epochs: number) => void
  dryRun: boolean
  onDryRunChange: (value: boolean) => void
}

export function RetrainButton({
  onClick,
  loading,
  disabled = false,
  epochs,
  onEpochsChange,
  dryRun,
  onDryRunChange,
}: RetrainButtonProps) {
  return (
    <section className="panel p-5" aria-labelledby="retrain-heading">
      <div className="mb-4">
        <h2 id="retrain-heading" className="font-display text-lg font-semibold text-ink">
          Retraining control
        </h2>
        <p className="mt-1 text-sm text-ink-muted">
          Merge uploaded samples and run the controlled retraining pipeline.
        </p>
      </div>

      <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        <label className="text-sm font-medium text-ink" htmlFor="epochs">
          Epochs
          <input
            id="epochs"
            type="number"
            min={1}
            max={50}
            value={epochs}
            onChange={(e) => onEpochsChange(Number(e.target.value) || 1)}
            disabled={loading || disabled}
            className="mt-1.5 w-full rounded-lg border border-border bg-white px-3 py-2.5 text-sm shadow-sm focus:border-brand"
          />
        </label>

        <label className="flex items-end gap-2 pb-2 text-sm text-ink">
          <input
            type="checkbox"
            checked={dryRun}
            onChange={(e) => onDryRunChange(e.target.checked)}
            disabled={loading || disabled}
            className="h-4 w-4 rounded border-border text-brand focus:ring-brand"
          />
          Dry run (validate without promoting)
        </label>
      </div>

      <button
        type="button"
        onClick={onClick}
        disabled={loading || disabled}
        className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-brand px-4 py-3 text-sm font-semibold text-white shadow-md shadow-brand/25 transition hover:bg-brand-dark disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
      >
        {loading ? (
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
        ) : (
          <RefreshCw className="h-4 w-4" aria-hidden />
        )}
        {loading ? 'Retraining in progress…' : 'Retrain Model'}
      </button>

      {loading ? (
        <p className="mt-3 text-sm text-ink-muted" aria-live="polite">
          This may take several minutes depending on dataset size and epoch count.
        </p>
      ) : null}
    </section>
  )
}
