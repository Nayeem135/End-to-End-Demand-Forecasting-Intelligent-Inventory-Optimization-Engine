// Headline numbers of the latest run: live when signed in, locked teasers otherwise.
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'

import { api } from '../../api/client'
import type { RunSummary } from '../../api/types'
import { useAuth } from '../../auth/context'
import { useApi } from '../../hooks/useApi'
import { formatPct, formatPercent, modelLabel } from '../../lib/format'
import { Icon } from './Icon'
import { SectionHeading } from './SectionHeading'

interface Tile {
  label: string
  value: string
  hint: string
}

const LABELS = ['Inventory cost saving', 'Extra saving from ML', 'Fill rate', 'Forecast accuracy gain']

function tilesOf(run: RunSummary): Tile[] {
  const h = run.headline
  const accuracyGain = (1 - h.champion_test_wrmsse / h.baseline_test_wrmsse) * 100
  return [
    { label: LABELS[0]!, value: formatPct(h.savings_vs_rule_pct), hint: 'Forecast-driven policy vs rule of thumb' },
    { label: LABELS[1]!, value: formatPct(h.savings_vs_ma_pct), hint: `${modelLabel(run.champion)} vs moving-average forecast` },
    {
      label: LABELS[2]!,
      value: formatPercent(h.fill_rate_forecast_driven),
      hint: `was ${formatPercent(h.fill_rate_rule_of_thumb)} with rule of thumb`,
    },
    { label: LABELS[3]!, value: formatPct(accuracyGain), hint: `WRMSSE vs ${modelLabel(run.baseline_model)}` },
  ]
}

function TileGrid({ children }: { children: ReactNode }) {
  return <div className="mt-14 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">{children}</div>
}

function LiveResults() {
  const run = useApi(() => api.overview(), [])
  if (run.loading) return <p className="mt-14 text-center text-sm text-slate-500">Loading the latest run…</p>
  if (run.error || !run.data) {
    return <p className="mt-14 text-center text-sm text-rose-600">Could not load the latest run: {run.error ?? 'no data'}</p>
  }
  const data = run.data
  return (
    <>
      <TileGrid>
        {tilesOf(data).map((tile) => (
          <div key={tile.label} className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <p className="text-xs font-semibold tracking-wide text-slate-500 uppercase">{tile.label}</p>
            <p className="mt-3 text-4xl font-bold tracking-tight text-emerald-600 tabular-nums">{tile.value}</p>
            <p className="mt-2 text-sm text-slate-500">{tile.hint}</p>
          </div>
        ))}
      </TileGrid>
      <p className="mt-8 text-center text-sm text-slate-500">
        Run {data.run_id} · {data.n_series.toLocaleString()} SKU-store series · simulated from {data.test_start} on demand
        no model saw.{' '}
        <Link to="/" className="font-semibold text-indigo-600 hover:text-indigo-500">
          See the full overview →
        </Link>
      </p>
    </>
  )
}

function LockedResults() {
  return (
    <>
      <TileGrid>
        {LABELS.map((label) => (
          <div key={label} className="relative overflow-hidden rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <p className="text-xs font-semibold tracking-wide text-slate-500 uppercase">{label}</p>
            <p aria-hidden className="mt-3 text-4xl font-bold text-slate-200 blur-[6px] select-none">
              00.0%
            </p>
            <p className="mt-2 flex items-center gap-1.5 text-sm text-slate-500">
              <Icon name="lock" className="h-4 w-4 text-indigo-500" /> Sign in to see it
            </p>
          </div>
        ))}
      </TileGrid>
      <p className="mt-8 text-center text-sm text-slate-500">
        The numbers come straight from the latest pipeline run, so they are shown only to signed-in users.{' '}
        <a href="#sign-in" className="font-semibold text-indigo-600 hover:text-indigo-500">
          Sign in →
        </a>
      </p>
    </>
  )
}

export function ResultsPreview() {
  const { user } = useAuth()
  return (
    <section id="results" className="scroll-mt-16 bg-white py-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-8">
        <SectionHeading
          eyebrow="Results"
          title="Measured on demand no model ever saw"
          lead="The headline numbers of the latest run, reproduced from raw data by one command."
        />
        {user ? <LiveResults /> : <LockedResults />}
      </div>
    </section>
  )
}
