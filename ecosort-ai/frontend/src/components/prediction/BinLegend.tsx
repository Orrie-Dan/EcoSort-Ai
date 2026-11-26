import { BINS } from '../../theme'
import { titleCase } from '../../utils/format'

/** Shown before the first result: what each bin takes. */
export function BinLegend() {
  return (
    <section aria-labelledby="bin-legend-heading">
      <h2 id="bin-legend-heading" className="section-label">
        Where things go
      </h2>
      <ul className="group-list">
        {Object.values(BINS).map((bin) => (
          <li key={bin.kind} className="group-row py-3">
            <span className="flex items-center gap-3">
              <span className="h-8 w-1.5 rounded-full" style={{ background: bin.color }} aria-hidden />
              <span>
                <span className="block font-medium">{bin.name}</span>
                <span className="footnote block">{bin.stream}</span>
              </span>
            </span>
            <span className="text-[13px]">{bin.materials.map(titleCase).join(', ')}</span>
          </li>
        ))}
      </ul>
      <p className="footnote mt-3 px-4">The right bin for your item will appear here.</p>
    </section>
  )
}
