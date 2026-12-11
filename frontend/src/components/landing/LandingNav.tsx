import { Link } from 'react-router-dom'

import { useAuth } from '../../auth/context'
import { SECTION_LINKS } from './content'
import { Brand } from './SectionHeading'

export function LandingNav() {
  const { user } = useAuth()
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/70 bg-white/85 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-6 px-4 sm:px-8">
        <a href="#top" aria-label="Demand Engine, back to top">
          <Brand />
        </a>
        <nav aria-label="Sections" className="hidden items-center gap-7 lg:flex">
          {SECTION_LINKS.map((link) => (
            <a key={link.href} href={link.href} className="text-sm font-medium text-slate-600 transition hover:text-indigo-600">
              {link.label}
            </a>
          ))}
        </nav>
        {user ? (
          <Link
            to="/"
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500"
          >
            Open dashboard
          </Link>
        ) : (
          <a
            href="#sign-in"
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500"
          >
            Sign in
          </a>
        )}
      </div>
    </header>
  )
}
