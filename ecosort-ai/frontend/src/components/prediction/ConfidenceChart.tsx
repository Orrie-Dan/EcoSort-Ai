import { binForMaterial, scoresToPct } from '../../theme'
import { titleCase } from '../../utils/format'

interface ConfidenceChartProps {
  probabilities: Record<string, number> | null | undefined
  predictedClass?: string
}

/** Every class the model scored, ranked (softmax, sums to 100%). */
export function ConfidenceChart({ probabilities, predictedClass }: ConfidenceChartProps) {
  if (!probabilities || Object.keys(probabilities).length === 0) {
    return null
  }

  const rows = Object.entries(scoresToPct(probabilities))
    .map(([name, pct]) => ({
      name,
      pct,
      bin: binForMaterial(name),
    }))
    .sort((a, b) => b.pct - a.pct)

  return (
    <section aria-labelledby="scores-heading">
      <h3 id="scores-heading" className="section-label">
        Scores by material
      </h3>
      <ul className="group-list">
        {rows.map((row) => {
          const top = row.name.toLowerCase() === predictedClass?.toLowerCase()
          return (
            <li key={row.name} className="group-row">
              <span className="flex w-28 shrink-0 items-center gap-2.5">
                <span className="dot" style={{ background: row.bin.color }} title={row.bin.name} aria-hidden />
                <span className={top ? 'font-medium' : 'text-label-2'}>{titleCase(row.name)}</span>
              </span>
              <span className="flex flex-1 items-center gap-3">
                <span className="h-1 flex-1 overflow-hidden rounded-full bg-raised" aria-hidden>
                  <span
                    className={`block h-full rounded-full ${top ? 'bg-label' : 'bg-label-3'}`}
                    style={{ width: `${row.pct}%` }}
                  />
                </span>
                <span className="w-12 text-right">{row.pct.toFixed(1)}%</span>
              </span>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
