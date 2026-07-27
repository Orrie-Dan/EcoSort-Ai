import { Menu, RefreshCw, Wifi, WifiOff } from 'lucide-react'
import { getApiBaseUrl } from '../../services/api'

interface NavbarProps {
  title: string
  subtitle?: string
  apiOnline: boolean | null
  onMenuClick: () => void
  onRefresh?: () => void
  refreshing?: boolean
}

export function Navbar({
  title,
  subtitle,
  apiOnline,
  onMenuClick,
  onRefresh,
  refreshing = false,
}: NavbarProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-border/80 bg-surface-elevated/80 backdrop-blur-md">
      <div className="flex items-center justify-between gap-4 px-4 py-3 md:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            className="rounded-lg border border-border bg-white p-2 text-ink lg:hidden"
            onClick={onMenuClick}
            aria-label="Open navigation"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0">
            <h1 className="truncate font-display text-lg font-semibold tracking-tight text-ink md:text-xl">
              {title}
            </h1>
            {subtitle ? (
              <p className="truncate text-xs text-ink-muted md:text-sm">{subtitle}</p>
            ) : null}
          </div>
        </div>

        <div className="flex items-center gap-2 sm:gap-3">
          <div
            className={`hidden items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium sm:flex ${
              apiOnline === null
                ? 'border-border bg-white text-ink-muted'
                : apiOnline
                  ? 'border-ok/30 bg-ok/10 text-ok'
                  : 'border-danger/30 bg-danger/10 text-danger'
            }`}
            title={getApiBaseUrl()}
          >
            {apiOnline ? (
              <Wifi className="h-3.5 w-3.5" aria-hidden />
            ) : (
              <WifiOff className="h-3.5 w-3.5" aria-hidden />
            )}
            <span>
              {apiOnline === null ? 'Checking API…' : apiOnline ? 'API Online' : 'API Offline'}
            </span>
          </div>

          {onRefresh ? (
            <button
              type="button"
              onClick={onRefresh}
              disabled={refreshing}
              className="inline-flex items-center gap-2 rounded-lg border border-border bg-white px-3 py-2 text-sm font-medium text-ink transition hover:border-brand/40 hover:text-brand disabled:opacity-60"
              aria-label="Refresh data"
            >
              <RefreshCw className={`h-4 w-4 ${refreshing ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Refresh</span>
            </button>
          ) : null}
        </div>
      </div>
    </header>
  )
}
