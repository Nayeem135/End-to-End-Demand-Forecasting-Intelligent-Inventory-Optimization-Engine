import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { AuthGate } from '../App'
import { AuthProvider } from '../auth/AuthProvider'
import { saveSession } from '../auth/session'
import { FAQ, FEATURES, STEPS } from '../components/landing/content'
import { mockFetch, PORTFOLIO, RUN, SENSITIVITY } from '../test/fixtures'

const DASHBOARD = {
  '/api/overview': RUN,
  '/api/simulation/portfolio': PORTFOLIO,
  '/api/simulation/sensitivity': SENSITIVITY,
}

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <AuthGate />
      </AuthProvider>
    </MemoryRouter>,
  )
}

function signIn() {
  fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'ana' } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret-pw' } })
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
}

const TOKEN = { access_token: 'tok', token_type: 'bearer', expires_in: 3600, username: 'ana', role: 'analyst' }

describe('landing page', () => {
  it('explains the whole project to a signed-out visitor without calling the API', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch')
    renderAt('/')
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Turn demand forecasts into smarter stock decisions.')
    for (const step of STEPS) expect(screen.getByRole('heading', { name: step.title })).toBeInTheDocument()
    for (const feature of FEATURES) expect(screen.getByRole('heading', { name: feature.title })).toBeInTheDocument()
    for (const item of FAQ) expect(screen.getByText(item.q)).toBeInTheDocument()
    expect(screen.getAllByText('Sign in to see it')).toHaveLength(4)
    expect(screen.getAllByRole('img').length).toBeGreaterThanOrEqual(FEATURES.length + 1)
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('signs in from the hero form and opens the dashboard', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch({ ...DASHBOARD, '/api/auth/token': TOKEN }))
    renderAt('/')
    signIn()
    expect(await screen.findByText('Results overview')).toBeInTheDocument()
  })

  it('shows the sign-in screen for a dashboard address, then that page', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch({ ...DASHBOARD, '/api/auth/token': TOKEN }))
    renderAt('/overview')
    expect(screen.getByRole('link', { name: '← What is this project?' })).toHaveAttribute('href', '/')
    signIn()
    expect(await screen.findByText('Results overview')).toBeInTheDocument()
  })

  it('shows live headline numbers to a signed-in user under /about', async () => {
    saveSession({ token: 'tok', username: 'ana', role: 'analyst', expiresAt: Date.now() + 60_000 })
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch(DASHBOARD))
    renderAt('/about')
    expect(screen.getByText('Welcome back, ana')).toBeInTheDocument()
    const results = screen.getByRole('heading', { name: 'Measured on demand no model ever saw' }).closest('section')!
    expect(await within(results).findByText('42.5%')).toBeInTheDocument()
    expect(within(results).getByText('98.5%')).toBeInTheDocument()
    expect(within(results).getByText('11.1%')).toBeInTheDocument()
    expect(screen.queryByText('Sign in to see it')).not.toBeInTheDocument()
  })

  it('links every dashboard page from the footer', () => {
    renderAt('/')
    const footer = screen.getByRole('navigation', { name: 'Dashboard' })
    expect(within(footer).getAllByRole('link').map((a) => a.getAttribute('href'))).toEqual([
      '/overview',
      '/forecasts',
      '/inventory',
      '/what-if',
      '/models',
    ])
  })
})
