// FAQ, the closing call to action and the footer.
import { Link } from 'react-router-dom'

import { useAuth } from '../../auth/context'
import { DASHBOARD_LINKS, FAQ, REPO_URL, SECTION_LINKS } from './content'
import { Icon, type IconName } from './Icon'
import { Brand, SectionHeading } from './SectionHeading'

export function Faq() {
  return (
    <section id="faq" className="scroll-mt-16 bg-white py-24">
      <div className="mx-auto max-w-3xl px-4 sm:px-8">
        <SectionHeading eyebrow="FAQ" title="Questions, answered" lead="What people ask most when they first see the project." />
        <div className="mt-12 divide-y divide-slate-200 rounded-2xl border border-slate-200">
          {FAQ.map((item) => (
            <details key={item.q} className="group px-6 py-5">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-4 font-semibold text-slate-900 [&::-webkit-details-marker]:hidden">
                {item.q}
                <Icon name="chevron" className="h-5 w-5 shrink-0 text-indigo-500 transition group-open:rotate-180" />
              </summary>
              <p className="mt-3 leading-relaxed text-slate-600">{item.a}</p>
            </details>
          ))}
        </div>
      </div>
    </section>
  )
}

const PROMISES: [IconName, string][] = [
  ['trend', 'A forecast with its range for every SKU-store'],
  ['boxes', 'A stock decision you can explain line by line'],
  ['scale', 'A saving measured, not assumed'],
]

export function CallToAction() {
  const { user } = useAuth()
  return (
    <section className="bg-gradient-to-br from-indigo-600 via-indigo-700 to-indigo-950 py-20 text-white">
      <div className="mx-auto grid max-w-7xl items-center gap-12 px-4 sm:px-8 lg:grid-cols-[1.4fr_1fr]">
        <div>
          <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">Stock what will sell, not what sold.</h2>
          <ul className="mt-8 space-y-4">
            {PROMISES.map(([icon, text]) => (
              <li key={text} className="flex items-center gap-4 text-lg text-indigo-50">
                <span className="flex h-10 w-10 items-center justify-center rounded-lg bg-white/10 ring-1 ring-white/20">
                  <Icon name={icon} className="h-5 w-5" />
                </span>
                {text}
              </li>
            ))}
          </ul>
        </div>
        <div className="rounded-xl bg-white p-6 text-slate-900 shadow-2xl shadow-indigo-950/40">
          <p className="text-xl font-semibold">Ready to explore?</p>
          <p className="mt-1 text-sm text-slate-500">Forecasts, stock decisions, simulations and what-ifs, live.</p>
          {user ? (
            <Link
              to="/"
              className="mt-6 flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500"
            >
              Open the dashboard <Icon name="arrow" className="h-4 w-4" />
            </Link>
          ) : (
            <a
              href="#sign-in"
              className="mt-6 flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500"
            >
              Sign in to the dashboard <Icon name="arrow" className="h-4 w-4" />
            </a>
          )}
          <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            className="mt-3 flex items-center justify-center gap-2 rounded-lg border border-slate-200 px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            <Icon name="code" className="h-4 w-4" /> Read the source code
          </a>
        </div>
      </div>
    </section>
  )
}

export function Footer() {
  const column = 'text-sm text-indigo-200 transition hover:text-white'
  return (
    <footer className="bg-indigo-950 text-white">
      <div className="mx-auto grid max-w-7xl gap-10 px-4 py-14 sm:px-8 md:grid-cols-4">
        <div>
          <Brand dark />
          <p className="mt-4 max-w-xs text-sm leading-relaxed text-indigo-200">
            End-to-end demand forecasting and inventory optimisation on Walmart M5 data.
          </p>
        </div>
        <nav aria-label="Project">
          <p className="text-sm font-semibold tracking-wide uppercase">Project</p>
          <ul className="mt-4 space-y-2.5">
            {SECTION_LINKS.map((link) => (
              <li key={link.href}>
                <a href={link.href} className={column}>
                  {link.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
        <nav aria-label="Dashboard">
          <p className="text-sm font-semibold tracking-wide uppercase">Dashboard</p>
          <ul className="mt-4 space-y-2.5">
            {DASHBOARD_LINKS.map((link) => (
              <li key={link.href}>
                <Link to={link.href} className={column}>
                  {link.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
        <nav aria-label="Resources">
          <p className="text-sm font-semibold tracking-wide uppercase">Resources</p>
          <ul className="mt-4 space-y-2.5">
            <li>
              <a href={REPO_URL} target="_blank" rel="noreferrer" className={column}>
                Source code on GitHub
              </a>
            </li>
            <li>
              <a href={`${REPO_URL}/blob/main/docs/methodology.md`} target="_blank" rel="noreferrer" className={column}>
                Methodology
              </a>
            </li>
            <li>
              <a href={`${REPO_URL}/blob/main/docs/architecture.md`} target="_blank" rel="noreferrer" className={column}>
                Architecture
              </a>
            </li>
          </ul>
        </nav>
      </div>
      <div className="border-t border-white/10">
        <div className="mx-auto flex max-w-7xl flex-wrap justify-between gap-2 px-4 py-5 text-xs text-indigo-300 sm:px-8">
          <p>© 2026 Demand Engine · University final-year project</p>
          <p>Results are simulated on historical M5 data.</p>
        </div>
      </div>
    </footer>
  )
}
