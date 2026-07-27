import type { LucideIcon } from 'lucide-react'

interface MetricCardProps {
  label: string
  value: string
  hint?: string
  icon: LucideIcon
  tone?: 'default' | 'brand' | 'ok' | 'warn'
}

const toneStyles = {
  default: 'bg-brand-soft text-brand',
  brand: 'bg-brand-soft text-brand',
  ok: 'bg-ok/10 text-ok',
  warn: 'bg-warn/10 text-warn',
}

export function MetricCard({
  label,
  value,
  hint,
  icon: Icon,
  tone = 'default',
}: MetricCardProps) {
  return (
    <article className="panel p-4 md:p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-ink-muted">{label}</p>
          <p className="mt-2 font-display text-2xl font-semibold tracking-tight text-ink">
            {value}
          </p>
          {hint ? <p className="mt-1 text-xs text-ink-muted">{hint}</p> : null}
        </div>
        <div
          className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ${toneStyles[tone]}`}
        >
          <Icon className="h-5 w-5" aria-hidden />
        </div>
      </div>
    </article>
  )
}
