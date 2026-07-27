import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import type { PredictionLogEntry, PredictionResponse } from '../types/model'

interface PredictionHistoryContextValue {
  entries: PredictionLogEntry[]
  addPrediction: (result: PredictionResponse) => void
  clear: () => void
}

const PredictionHistoryContext = createContext<PredictionHistoryContextValue | null>(null)

const MAX_ENTRIES = 100

export function PredictionHistoryProvider({ children }: { children: ReactNode }) {
  const [entries, setEntries] = useState<PredictionLogEntry[]>([])

  const addPrediction = useCallback((result: PredictionResponse) => {
    const entry: PredictionLogEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      prediction: result.prediction,
      confidence: result.confidence,
      category: result.category,
      timestamp: new Date().toISOString(),
    }
    setEntries((prev) => [entry, ...prev].slice(0, MAX_ENTRIES))
  }, [])

  const clear = useCallback(() => setEntries([]), [])

  const value = useMemo(
    () => ({ entries, addPrediction, clear }),
    [entries, addPrediction, clear],
  )

  return (
    <PredictionHistoryContext.Provider value={value}>
      {children}
    </PredictionHistoryContext.Provider>
  )
}

export function usePredictionHistory(): PredictionHistoryContextValue {
  const ctx = useContext(PredictionHistoryContext)
  if (!ctx) {
    throw new Error('usePredictionHistory must be used within PredictionHistoryProvider')
  }
  return ctx
}
