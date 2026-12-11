import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { AppRoutes } from '../App'
import { MONTE_CARLO, mockFetch, POLICY_COMPARISON, PORTFOLIO, RUN, SENSITIVITY } from '../test/fixtures'

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AppRoutes />
    </MemoryRouter>,
  )
}

describe('Overview page', () => {
  it('shows headline KPIs from the API', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(
      mockFetch({
        '/api/overview': RUN,
        '/api/simulation/portfolio': PORTFOLIO,
        '/api/simulation/sensitivity': SENSITIVITY,
      }),
    )
    renderAt('/')
    expect(await screen.findByText('42.5%')).toBeInTheDocument()
    expect(screen.getByText('6.2%')).toBeInTheDocument()
    expect(screen.getByText('Policy scorecard')).toBeInTheDocument()
    expect(screen.getByText(/lead time 7 days/)).toBeInTheDocument()
  })

  it('renders an error state when the API fails', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch({}))
    renderAt('/')
    expect(await screen.findByRole('alert')).toHaveTextContent('Something went wrong')
  })
})

describe('What-if page', () => {
  it('re-simulates with the changed parameter when a slider moves', async () => {
    const fetchMock = vi.fn(
      mockFetch({
        '/api/overview': RUN,
        '/api/simulation/what-if': { params: RUN.inventory, portfolio: PORTFOLIO, elapsed_ms: 12 },
      }),
    )
    vi.spyOn(globalThis, 'fetch').mockImplementation(fetchMock)
    renderAt('/what-if')

    const slider = await screen.findByLabelText('Supplier lead time')
    await waitFor(() => expect(screen.getByText('40.0%')).toBeInTheDocument())
    fireEvent.change(slider, { target: { value: '9' } })

    await waitFor(() => {
      const bodies = fetchMock.mock.calls
        .filter(([url]) => String(url).includes('what-if'))
        .map(([, init]) => String(init?.body))
      expect(bodies.at(-1)).toContain('"lead_time_days":9')
    })
  })
})

describe('Inventory page', () => {
  const lists = {
    '/api/filters': { stores: [], categories: [], departments: [], demand_classes: [] },
    '/api/inventory/policies': { items: [], total: 0, page: 1, page_size: 10 },
  }
  const studies = {
    ...lists,
    '/api/simulation/policy-comparison': POLICY_COMPARISON,
    '/api/simulation/monte-carlo': MONTE_CARLO,
  }

  /** The dashboard card (section) whose heading is `title`. */
  async function card(title: string) {
    const heading = await screen.findByRole('heading', { name: title })
    const section = heading.closest('section')
    if (!section) throw new Error(`no card titled ${title}`)
    return within(section)
  }

  it('compares replenishment rules for the two optimised policies', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch(studies))
    renderAt('/inventory')
    const rules = await card('Replenishment rules')
    expect(await rules.findByText('(s, Q), daily review')).toBeInTheDocument()
    expect(rules.getByText('(R, S), weekly review')).toBeInTheDocument()
    expect(rules.getByText('$640')).toBeInTheDocument() // MA cost under (s, Q)
    expect(rules.getByText('$2,400')).toBeInTheDocument() // ML cost under weekly (R, S)
    expect(rules.getByText('6.25%')).toHaveClass('text-emerald-600')
    expect(rules.getByText('-1.50%')).toHaveClass('text-rose-600')
    expect(rules.queryByText('Rule of thumb')).not.toBeInTheDocument() // only the optimised policies
    expect(rules.queryByText('$4,000')).not.toBeInTheDocument() // rule-of-thumb cost under weekly (R, S)
    expect(rules.getAllByText('1,234')).toHaveLength(4) // orders: 2 rules x 2 policies
  })

  it('shows the Monte Carlo study with ranges and the paired saving', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch(studies))
    renderAt('/inventory')
    const mc = await card('Robustness: random supplier lead times')
    expect(await mc.findByText(/4 replays of the test period/)).toBeInTheDocument()
    expect(mc.getByText(/N\(7, 2\) days/)).toBeInTheDocument()
    expect(mc.getByText('$600')).toBeInTheDocument() // forecast-driven mean cost
    expect(mc.getByText('$588 – $612')).toBeInTheDocument() // its 90 % range
    expect(mc.getByText('75.0%')).toBeInTheDocument() // share of replays where ML is cheaper
    expect(mc.getByText('1.50%')).toBeInTheDocument()
  })

  it('reports a run without the rule comparison or Monte Carlo results', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch(lists))
    renderAt('/inventory')
    expect(await (await card('Replenishment rules')).findByRole('alert')).toHaveTextContent(
      'no mock for /api/simulation/policy-comparison',
    )
    expect(await (await card('Robustness: random supplier lead times')).findByRole('alert')).toHaveTextContent(
      'no mock for /api/simulation/monte-carlo',
    )
  })
})
