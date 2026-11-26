import { useEffect, useState, type ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import { getHealth } from '../../services/api'
import { ApiStatusDot, Sidebar, TabBar } from './Sidebar'

const PAGE_TITLES: Record<string, string> = {
  '/': 'Dashboard',
  '/predict': 'Classify',
  '/training': 'Training',
  '/model': 'Model',
}

interface LayoutProps {
  children: ReactNode
  onRefresh?: () => void
  refreshing?: boolean
}

export function Layout({ children, onRefresh, refreshing }: LayoutProps) {
  const location = useLocation()
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const title = PAGE_TITLES[location.pathname] ?? 'EcoSort'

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
      <Sidebar apiOnline={apiOnline} />
      <main className="min-w-0 flex-1 px-5 pt-8 pb-28 md:px-10 lg:pt-12 lg:pb-16">
        <div className="mx-auto max-w-5xl">
          <header className="mb-8 flex items-end justify-between gap-4">
            <h1 className="large-title">{title}</h1>
            <div className="flex items-center gap-4 pb-1.5">
              <ApiStatusDot apiOnline={apiOnline} />
              {onRefresh ? (
                <button
                  type="button"
                  onClick={onRefresh}
                  disabled={refreshing}
                  className="btn-plain"
                >
                  {refreshing ? 'Refreshing…' : 'Refresh'}
                </button>
              ) : null}
            </div>
          </header>
          {children}
        </div>
      </main>
      <TabBar />
    </div>
  )
}
