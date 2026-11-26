import { NavLink } from 'react-router-dom'
import { BrainCircuit, LayoutGrid, ScanLine, SlidersHorizontal, type LucideIcon } from 'lucide-react'
import { getApiBaseUrl } from '../../services/api'

interface NavItem {
  to: string
  label: string
  icon: LucideIcon
  end?: boolean
}

const NAV_ITEMS: NavItem[] = [
  { to: '/predict', label: 'Classify', icon: ScanLine },
  { to: '/', label: 'Dashboard', icon: LayoutGrid, end: true },
  { to: '/training', label: 'Training', icon: SlidersHorizontal },
  { to: '/model', label: 'Model', icon: BrainCircuit },
]

function statusLabel(apiOnline: boolean | null) {
  if (apiOnline === null) return 'Connecting…'
  return apiOnline ? 'Connected' : 'Offline'
}

function statusColor(apiOnline: boolean | null) {
  if (apiOnline === null) return 'bg-label-3'
  return apiOnline ? 'bg-accent' : 'bg-red'
}

/** Desktop sidebar, styled after macOS source lists. */
export function Sidebar({ apiOnline }: { apiOnline: boolean | null }) {
  return (
    <aside
      className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-separator px-3 pt-6 pb-4 lg:flex"
      aria-label="Main navigation"
    >
      <div className="mb-6 px-3">
        <p className="headline">EcoSort</p>
        <p className="footnote">Waste classification</p>
      </div>

      <nav className="flex-1 space-y-0.5">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-lg px-3 py-1.5 text-[15px] transition-colors duration-150 ${
                isActive ? 'bg-raised text-label' : 'text-label-2 hover:text-label'
              }`
            }
          >
            {({ isActive }) => (
              <>
                <Icon
                  className={`h-[18px] w-[18px] ${isActive ? 'text-accent' : ''}`}
                  strokeWidth={1.75}
                  aria-hidden
                />
                {label}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      <div className="px-3" title={getApiBaseUrl()}>
        <p className="flex items-center gap-2 text-[13px] text-label-2" role="status">
          <span className={`dot ${statusColor(apiOnline)}`} aria-hidden />
          {statusLabel(apiOnline)}
        </p>
      </div>
    </aside>
  )
}

/** Mobile tab bar, styled after iOS. */
export function TabBar() {
  return (
    <nav
      className="fixed inset-x-0 bottom-0 z-30 border-t border-separator bg-card/95 pb-[env(safe-area-inset-bottom)] backdrop-blur-xl lg:hidden"
      aria-label="Main navigation"
    >
      <ul className="mx-auto flex max-w-md">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <li key={to} className="flex-1">
            <NavLink
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex flex-col items-center gap-0.5 pt-2 pb-1.5 text-[10px] font-medium ${
                  isActive ? 'text-accent' : 'text-label-3'
                }`
              }
            >
              <Icon className="h-6 w-6" strokeWidth={1.75} aria-hidden />
              {label}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  )
}

export function ApiStatusDot({ apiOnline }: { apiOnline: boolean | null }) {
  return (
    <span className="flex items-center gap-1.5 text-[13px] text-label-2 lg:hidden" role="status">
      <span className={`dot ${statusColor(apiOnline)}`} aria-hidden />
      {statusLabel(apiOnline)}
    </span>
  )
}
