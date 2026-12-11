// Replenishment rules compared: the test period replayed under (s, Q), (s, S), (R, S) and newsvendor.
import { Fragment } from 'react'

import { api } from '../api/client'
import type { PolicyName, RuleVariant } from '../api/types'
import { useApi } from '../hooks/useApi'
import { formatCurrency, formatNumber, formatPct, formatPercent, POLICY_COLORS, POLICY_LABELS } from '../lib/format'
import { RuleCostChart } from './charts'
import { Card, ErrorState, Loading } from './ui'

/** Both use the same rule, lot sizes and costs; only the forecast differs. */
const OPTIMISED: PolicyName[] = ['ma_safety_stock', 'forecast_driven']

const RULES: [string, string][] = [
  ['(s, Q)', 'when the stock position falls to the reorder point s, order the EOQ lot Q (the headline policy).'],
  ['(s, S)', 'when it falls to s, order up to S = s + Q.'],
  ['(R, S)', 'every R days, order up to S, which covers demand over lead time + review period.'],
  ['Newsvendor', "each series' service level = stock-out cost / (stock-out cost + holding cost of one order cycle)."],
]

function savingClass(saving: number): string {
  return saving > 0 ? 'text-emerald-600' : saving < 0 ? 'text-rose-600' : 'text-slate-900'
}

function RuleTable({ variants }: { variants: RuleVariant[] }) {
  return (
    <table className="w-full min-w-[820px] text-sm">
      <thead className="text-left text-xs uppercase text-slate-500">
        <tr>
          <th className="pb-2">Rule</th>
          <th className="pb-2">Policy</th>
          <th className="pb-2 text-right">Total cost</th>
          <th className="pb-2 text-right">Fill rate</th>
          <th className="pb-2 text-right" title="Days with lost sales per series">Stock-out days</th>
          <th className="pb-2 text-right">Avg inventory</th>
          <th className="pb-2 text-right">Orders</th>
          <th className="pb-2 text-right" title="Forecast-driven saving vs moving average">ML saving</th>
        </tr>
      </thead>
      <tbody>
        {variants.map((v) => {
          const rows = OPTIMISED.flatMap((name) => v.policies.filter((p) => p.policy === name))
          const saving = v.ml_saving_vs_ma_pct
          return (
            <Fragment key={v.variant}>
              {rows.map((p, i) => (
                <tr key={p.policy} className={i === 0 ? 'border-t border-slate-100' : ''}>
                  {i === 0 && (
                    <td rowSpan={rows.length} className="py-2 pr-4 align-middle font-medium text-slate-900">
                      {v.variant}
                    </td>
                  )}
                  <td className="py-1.5">
                    <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: POLICY_COLORS[p.policy] }} />
                    {POLICY_LABELS[p.policy]}
                  </td>
                  <td className="py-1.5 text-right tabular-nums">{formatCurrency(p.total_cost)}</td>
                  <td className="py-1.5 text-right tabular-nums">{formatPercent(p.fill_rate)}</td>
                  <td className="py-1.5 text-right tabular-nums">{p.avg_stockout_days.toFixed(2)}</td>
                  <td className="py-1.5 text-right tabular-nums">{formatCurrency(p.avg_inventory_value)}</td>
                  <td className="py-1.5 text-right tabular-nums">{formatNumber(p.n_orders, 0)}</td>
                  {i === 0 && (
                    <td
                      rowSpan={rows.length}
                      className={`py-2 text-right align-middle font-semibold tabular-nums ${saving === null ? 'text-slate-400' : savingClass(saving)}`}
                    >
                      {saving === null ? '–' : formatPct(saving, 2)}
                    </td>
                  )}
                </tr>
              ))}
            </Fragment>
          )
        })}
      </tbody>
    </table>
  )
}

export function RuleComparisonPanel() {
  const rules = useApi(() => api.policyComparison(), [])
  return (
    <Card
      title="Replenishment rules"
      subtitle="The test period replayed under each ordering rule, at the run's lead time and costs. Within a rule both policies are identical except for the forecast."
    >
      {rules.loading && <Loading />}
      {rules.error && <ErrorState message={rules.error} />}
      {rules.data && (
        <>
          <RuleCostChart variants={rules.data} policies={OPTIMISED} />
          <div className="mt-4 overflow-x-auto">
            <RuleTable variants={rules.data} />
          </div>
          <dl className="mt-4 grid gap-x-6 gap-y-1 text-xs text-slate-500 md:grid-cols-2">
            {RULES.map(([name, text]) => (
              <div key={name}>
                <dt className="inline font-medium text-slate-700">{name}</dt> <dd className="inline">{text}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
    </Card>
  )
}
