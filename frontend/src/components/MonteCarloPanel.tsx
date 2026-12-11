// Monte Carlo robustness check: the test period replayed with random supplier lead times.
import { api } from '../api/client'
import type { Interval, MonteCarlo } from '../api/types'
import { formatCurrency, formatNumber, formatPct, formatPercent, POLICY_COLORS, POLICY_LABELS } from '../lib/format'
import { SavingHistogram } from './charts'
import { Card, ErrorState, Loading } from './ui'
import { useApi } from '../hooks/useApi'

function Range({ value, format }: { value: Interval; format: (v: number) => string }) {
  return (
    <>
      <span className="font-medium text-slate-900">{format(value.mean)}</span>
      <span className="block text-xs text-slate-500">
        {format(value.lo)} – {format(value.hi)}
      </span>
    </>
  )
}

function MonteCarloContent({ mc }: { mc: MonteCarlo }) {
  const s = mc.saving_vs_ma
  const share = formatPercent(mc.interval, 0)
  return (
    <div className="grid gap-6 lg:grid-cols-5">
      <div className="overflow-x-auto lg:col-span-3">
        <table className="w-full min-w-[520px] text-sm">
          <thead className="text-left text-xs uppercase text-slate-500">
            <tr>
              <th className="pb-2">Policy</th>
              <th className="pb-2 text-right">Total cost</th>
              <th className="pb-2 text-right">Fill rate</th>
              <th className="pb-2 text-right" title="Days with lost sales per series">Stock-out days</th>
              <th className="pb-2 text-right">Avg inventory</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {mc.policies.map((p) => (
              <tr key={p.policy}>
                <td className="py-2">
                  <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: POLICY_COLORS[p.policy] }} />
                  {POLICY_LABELS[p.policy]}
                </td>
                <td className="py-2 text-right tabular-nums"><Range value={p.total_cost} format={formatCurrency} /></td>
                <td className="py-2 text-right tabular-nums"><Range value={p.fill_rate} format={(v) => formatPercent(v)} /></td>
                <td className="py-2 text-right tabular-nums"><Range value={p.avg_stockout_days} format={(v) => v.toFixed(2)} /></td>
                <td className="py-2 text-right tabular-nums"><Range value={p.avg_inventory_value} format={formatCurrency} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs text-slate-500">
          Large figure: mean across replays. Small print: the range covering the central {share} of replays.
        </p>
      </div>
      <div className="lg:col-span-2">
        <p className="text-sm font-medium text-slate-900">Forecast-driven saving vs moving average, per replay</p>
        <SavingHistogram savings={mc.savings_pct} />
        <p className="text-sm text-slate-600">
          Cheaper in <span className="font-semibold text-emerald-600">{formatPercent(s.share_cheaper)}</span> of
          replays; mean saving <span className="font-semibold">{formatPct(s.mean, 2)}</span> ({share} of replays
          between {formatPct(s.lo, 2)} and {formatPct(s.hi, 2)}).
        </p>
      </div>
    </div>
  )
}

export function MonteCarloPanel() {
  const mc = useApi(() => api.monteCarlo(), [])
  return (
    <Card
      title="Robustness: random supplier lead times"
      subtitle={
        mc.data
          ? `${mc.data.replications} replays of the test period's actual demand with lead times ~ N(${mc.data.lead_time_days}, ${formatNumber(mc.data.lead_time_std_days, 1)}) days. In each replay every policy faces the same lead times.`
          : 'Replays of the test period with random supplier lead times'
      }
    >
      {mc.loading && <Loading />}
      {mc.error && <ErrorState message={mc.error} />}
      {mc.data && <MonteCarloContent mc={mc.data} />}
    </Card>
  )
}
