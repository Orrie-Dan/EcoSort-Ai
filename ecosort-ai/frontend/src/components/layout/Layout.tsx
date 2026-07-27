import { useEffect, useState, type ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import { getHealth } from '../../services/api'
import { Navbar } from './Navbar'
import { Sidebar } from './Sidebar'

const PAGE_META: Record<string, { title: string; subtitle: string }> = {
  '/': {
    title: 'Operations Dashboard',
    subtitle: 'Model health, runtime metrics, and prediction analytics',
  },
  '/predict': {
    title: 'Image Prediction',
    subtitle: 'Classify waste images with the production model',
  },
  '/training': {
    title: 'Training & Retraining',
    subtitle: 'Upload labeled data and trigger controlled retraining',
  },
  '/model': {
    title: 'Model Information',
    subtitle: 'Architecture, classes, and evaluation metrics',
  },
}

interface LayoutProps {
  children: ReactNode
  onRefresh?: () => void
  refreshing?: boolean
}

export function Layout({ children, onRefresh, refreshing }: LayoutProps) {
  const location = useLocation()
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)

  const meta = PAGE_META[location.pathname] ?? {
    title: 'EcoSort AI',
    subtitle: 'ML platform',
  }

  useEffect(() => {
    let cancelled = false

    async function check() {
      try {
        await getHealth()
        if (!cancelled) setApiOnline(true)
      } catch {
        if (!cancelled) setApiOnline(false)
      }
    }

    void check()
    const id = window.setInterval(check, 30_000)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [location.pathname])

  return (
    <div className="flex min-h-screen">
      <Sidebar open={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <Navbar
          title={meta.title}
          subtitle={meta.subtitle}
          apiOnline={apiOnline}
          onMenuClick={() => setSidebarOpen(true)}
          onRefresh={onRefresh}
          refreshing={refreshing}
        />
        <main className="flex-1 px-4 py-5 md:px-6 md:py-6">{children}</main>
      </div>
    </div>
  )
}
