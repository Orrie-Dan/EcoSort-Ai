import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { PredictionHistoryProvider } from './context/PredictionHistoryContext'
import { Dashboard } from './pages/Dashboard'
import { ModelInfo } from './pages/ModelInfo'
import { Prediction } from './pages/Prediction'
import { Training } from './pages/Training'

export default function App() {
  return (
    <BrowserRouter>
      <PredictionHistoryProvider>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/predict" element={<Prediction />} />
          <Route path="/training" element={<Training />} />
          <Route path="/model" element={<ModelInfo />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </PredictionHistoryProvider>
    </BrowserRouter>
  )
}
