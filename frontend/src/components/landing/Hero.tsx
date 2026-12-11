import { Link } from 'react-router-dom'

import { useAuth, type AuthUser } from '../../auth/context'
import { LoginForm } from '../LoginForm'
import { DASHBOARD_LINKS, HERO_STATS } from './content'
import { Icon } from './Icon'
import { HeroBackdrop } from './Illustrations'

function SignInCard() {
  return (
    <LoginForm
      className="border-0 shadow-2xl shadow-indigo-950/40"
      heading={
        <>
          <p className="text-xl font-semibold text-slate-900">Sign in to the dashboard</p>
          <p className="mt-1 text-sm text-slate-500">Use the analyst or admin account you were given.</p>
        </>
      }
      footer={
        <p className="mt-4 text-center text-xs text-slate-500">
          No account yet? An admin creates one with{' '}
          <code className="rounded bg-slate-100 px-1 py-0.5 text-slate-700">demand-engine create-user</code>
        </p>
      }
    />
  )
}

function WelcomeCard({ user }: { user: AuthUser }) {
  return (
    <div className="rounded-xl bg-white p-6 shadow-2xl shadow-indigo-950/40">
      <p className="text-xl font-semibold text-slate-900">Welcome back, {user.username}</p>
      <p className="mt-1 text-sm text-slate-500">
        Signed in as <span className="font-medium text-indigo-600">{user.role}</span>. Jump straight in:
      </p>
      <ul className="mt-5 grid grid-cols-2 gap-2">
        {DASHBOARD_LINKS.map((link) => (
          <li key={link.href}>
            <Link
              to={link.href}
              className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2.5 text-sm font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
            >
              {link.label}
              <Icon name="arrow" className="h-4 w-4" />
            </Link>
          </li>
        ))}
      </ul>
    </div>
  )
}

export function Hero() {
  const { user } = useAuth()
  const ctaPrimary = 'inline-flex items-center gap-2 rounded-lg bg-white px-5 py-3 text-sm font-semibold text-indigo-700 shadow-sm transition hover:bg-indigo-50'
  const ctaSecondary = 'inline-flex items-center gap-2 rounded-lg border border-white/40 px-5 py-3 text-sm font-semibold text-white transition hover:bg-white/10'
  return (
    <section id="top" className="relative overflow-hidden bg-gradient-to-br from-slate-950 via-indigo-950 to-indigo-800 text-white">
      <HeroBackdrop />
      <div className="relative mx-auto grid max-w-7xl items-center gap-12 px-4 py-20 sm:px-8 lg:grid-cols-[1.4fr_1fr] lg:py-28">
        <div className="motion-safe:animate-fade-up">
          <p className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/10 px-3 py-1 text-sm text-indigo-100">
            <Icon name="sparkle" className="h-4 w-4 text-indigo-300" />
            University final-year project · Walmart M5 sales data
          </p>
          <h1 className="mt-6 text-4xl leading-tight font-bold tracking-tight sm:text-5xl lg:text-6xl">
            Turn demand forecasts into{' '}
            <em className="font-serif font-medium text-indigo-300">smarter</em> stock decisions.
          </h1>
          <p className="mt-6 max-w-2xl text-lg leading-relaxed text-indigo-100/90">
            Demand Engine forecasts daily sales for every product in every store, sizes safety stock and orders from
            each forecast&rsquo;s own uncertainty, and proves the saving by replaying real demand day by day against a
            rule-of-thumb baseline.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            {user ? (
              <Link to="/" className={ctaPrimary}>
                Open the dashboard <Icon name="arrow" className="h-4 w-4" />
              </Link>
            ) : (
              <a href="#how-it-works" className={ctaPrimary}>
                See how it works <Icon name="arrow" className="h-4 w-4" />
              </a>
            )}
            <a href="#results" className={ctaSecondary}>
              View the results
            </a>
          </div>
          <dl className="mt-12 grid max-w-2xl grid-cols-1 gap-6 border-t border-white/15 pt-8 sm:grid-cols-3">
            {HERO_STATS.map((stat) => (
              <div key={stat.label}>
                <dt className="sr-only">{stat.label}</dt>
                <dd className="text-2xl font-bold tracking-tight sm:text-3xl">{stat.value}</dd>
                <dd className="mt-1 text-sm text-indigo-200">{stat.label}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div id="sign-in" className="scroll-mt-24 motion-safe:animate-fade-up motion-safe:[animation-delay:150ms]">
          {user ? <WelcomeCard user={user} /> : <SignInCard />}
        </div>
      </div>
    </section>
  )
}
