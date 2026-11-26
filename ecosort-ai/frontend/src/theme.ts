/** Shared visual tokens. Bins are the only colour coding in the UI. */

export type BinKind = 'blue' | 'green' | 'black'

export interface BinInfo {
  kind: BinKind
  /** Short name, e.g. "Blue bin". */
  name: string
  /** What the bin is for, e.g. "Recycling". */
  stream: string
  /** Swatch / card colour, tuned for a dark background. */
  color: string
  /** Materials the backend routes here (mirrors BIN_RECOMMENDATIONS in src/prediction/postprocess.py). */
  materials: string[]
}

export const BINS: Record<BinKind, BinInfo> = {
  blue: {
    kind: 'blue',
    name: 'Blue bin',
    stream: 'Recycling',
    color: '#0a84ff',
    materials: ['cardboard', 'paper', 'plastic', 'metal'],
  },
  green: {
    kind: 'green',
    name: 'Green bin',
    stream: 'Glass',
    color: '#30d158',
    materials: ['glass'],
  },
  black: {
    kind: 'black',
    name: 'Black bin',
    stream: 'General waste',
    // A literal black bin would vanish on a black page; use system grey.
    color: '#636366',
    materials: ['trash'],
  },
}

/** Resolve the API's free-text `recommended_bin` (e.g. "Green Glass Bin") to a bin. */
export function binFromLabel(label: string | null | undefined): BinInfo {
  const text = (label ?? '').toLowerCase()
  if (text.includes('green')) return BINS.green
  if (text.includes('blue')) return BINS.blue
  return BINS.black
}

export function binForMaterial(material: string): BinInfo {
  const key = material.toLowerCase()
  return Object.values(BINS).find((b) => b.materials.includes(key)) ?? BINS.black
}

/** Normalise a 0–1 or 0–100 score to a percentage. */
export function toPct(value: number | null | undefined): number {
  if (value == null || Number.isNaN(value)) return 0
  return value <= 1 ? value * 100 : value
}

/**
 * Convert a class→score map to percentages. The scale is decided for the whole
 * map (scores sum to ~1 or ~100), never per value: the API sends percentages,
 * so a small score like 0.98 means 0.98%, not 98%.
 */
export function scoresToPct(scores: Record<string, number>): Record<string, number> {
  const values = Object.values(scores)
  const total = values.reduce((sum, v) => sum + v, 0)
  const isFraction = total <= 1.5 && values.every((v) => v <= 1)
  return Object.fromEntries(
    Object.entries(scores).map(([k, v]) => [k, isFraction ? v * 100 : v]),
  )
}

/**
 * Below this confidence the UI asks the user to double-check before sorting.
 * A UX heuristic, not a calibrated model threshold.
 */
export const LOW_CONFIDENCE_PCT = 60
