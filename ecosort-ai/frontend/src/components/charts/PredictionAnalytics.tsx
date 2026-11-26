import { Link } from 'react-router-dom'
import type { PredictionLogEntry } from '../../types/model'
import { binForMaterial, toPct } from '../../theme'
import { titleCase } from '../../utils/format'

interface PredictionAnalyticsProps {
  entries: PredictionLogEntry[]
  classNames: string[]
}

const DEFAULT_CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

const timeFormat = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' })

/** What was classified in this browser session: breakdown and recent items. */
export function PredictionAnalytics({ entries, classNames }: PredictionAnalyticsProps) {
  const names = classNames.length ? classNames : DEFAULT_CLASSES

  if (entries.length === 0) {
    return (
      <section aria-labelledby="session-heading">
        <h2 id="session-heading" className="section-label">
          This session
        </h2>
        <div className="card flex flex-col items-center px-6 py-10 text-center">
          <p className="headline">No predictions yet</p>
          <p className="footnote mt-1">Items you classify will be summarised here.</p>
          <Link to="/predict" className="btn-secondary mt-5">
            Classify an Item
          </Link>
        </div>
      </section>
    )
  }

  const counts = names
    .map((name) => ({
      name,
      count: entries.filter((e) => e.prediction.toLowerCase() === name.toLowerCase()).length,
      color: binForMaterial(name).color,
    }))
    .sort((a, b) => b.count - a.count)
  const max = Math.max(...counts.map((c) => c.count), 1)

  return (
    <section aria-labelledby="session-heading" className="grid grid-cols-1 gap-8 lg:grid-cols-2">
      <div>
        <h2 id="session-heading" className="section-label">
          This session · {entries.length} {entries.length === 1 ? 'item' : 'items'}
        </h2>
        <ul className="group-list">
          {counts.map((row) => (
            <li key={row.name} className="group-row">
              <span className="flex w-28 shrink-0 items-center gap-2.5">
                <span className="dot" style={{ background: row.color }} aria-hidden />
                {titleCase(row.name)}
              </span>
              <span className="flex flex-1 items-center gap-3">
                <span className="h-1 flex-1 overflow-hidden rounded-full bg-raised" aria-hidden>
                  <span
                    className="block h-full rounded-full bg-label-2"
                    style={{ width: `${(row.count / max) * 100}%` }}
                  />
                </span>
                <span className="w-6 text-right">{row.count}</span>
              </span>
            </li>
          ))}
        </ul>
      </div>

      <div>
        <h2 className="section-label">Recent</h2>
        <ul className="group-list">
          {entries.slice(0, 6).map((entry) => {
            const bin = binForMaterial(entry.prediction)
            return (
              <li key={entry.id} className="group-row">
                <span className="flex items-center gap-2.5">
                  <span className="dot" style={{ background: bin.color }} aria-hidden />
                  <span>
                    {titleCase(entry.prediction)}
                    <span className="footnote ml-2">{bin.name}</span>
                  </span>
                </span>
                <span>
                  {toPct(entry.confidence).toFixed(0)}%
                  <span className="ml-3 text-label-3">
                    {timeFormat.format(new Date(entry.timestamp))}
                  </span>
                </span>
              </li>
            )
          })}
        </ul>
      </div>
    </section>
  )
}
