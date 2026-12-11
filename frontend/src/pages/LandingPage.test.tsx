import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { AuthGate } from '../App'
import { AuthProvider } from '../auth/AuthProvider'
import { loadSession, saveSession } from '../auth/session'
import { FAQ, FEATURES, STEPS } from '../components/landing/content'
import { mockFetch, PORTFOLIO, RUN, SENSITIVITY } from '../test/fixtures'

const neon = vi.hoisted(() => ({
  neonSignUp: vi.fn(),
  neonSignIn: vi.fn(),
  neonSignOut: vi.fn(),
  neonToken: vi.fn(),
  expiryOf: vi.fn(),
}))
vi.mock('../auth/neon', () => neon)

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
  it('explains the whole project to a signed-out visitor, asking the API only for sign-in options', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch({ '/api/auth/config': { neon_auth_url: null } }))
    renderAt('/')
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Turn demand forecasts into smarter stock decisions.')
    for (const step of STEPS) expect(screen.getByRole('heading', { name: step.title })).toBeInTheDocument()
    for (const feature of FEATURES) expect(screen.getByRole('heading', { name: feature.title })).toBeInTheDocument()
    for (const item of FAQ) expect(screen.getByText(item.q)).toBeInTheDocument()
    expect(screen.getAllByText('Sign in to see it')).toHaveLength(4)
    expect(screen.getAllByRole('img').length).toBeGreaterThanOrEqual(FEATURES.length + 1)
    expect(fetchSpy.mock.calls.map(([url]) => String(url))).toEqual(['/api/auth/config'])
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

const AUTH_URL = 'https://auth.example.test/neondb/auth'
const FUTURE = Date.now() + 600_000
const NEON_ME = {
  username: 'new@example.com',
  role: 'analyst',
  is_active: true,
  created_at: '2026-12-11T00:00:00Z',
  provider: 'neon',
}

function fill(label: string, value: string) {
  fireEvent.change(screen.getByLabelText(label), { target: { value } })
}

describe('email sign-up with Neon Auth', () => {
  it('creates an account and signs the new analyst in', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementation(mockFetch({ ...DASHBOARD, '/api/auth/config': { neon_auth_url: AUTH_URL }, '/api/auth/me': NEON_ME }))
    neon.neonSignUp.mockResolvedValue({ token: 'neon-jwt', expiresAt: FUTURE })
    neon.neonToken.mockResolvedValue({ token: 'neon-jwt', expiresAt: FUTURE })
    renderAt('/')
    fireEvent.click(await screen.findByRole('tab', { name: 'Create account' }))
    expect(screen.getByText('Create your account')).toBeInTheDocument()
    fill('Name', 'New User')
    fill('Email', 'new@example.com')
    fill('Password', 'new-password-1')
    fireEvent.click(screen.getByRole('button', { name: 'Create account' }))
    expect(await screen.findByText('Results overview')).toBeInTheDocument()
    expect(neon.neonSignUp).toHaveBeenCalledWith(AUTH_URL, 'New User', 'new@example.com', 'new-password-1')
    const meCall = spy.mock.calls.find(([url]) => String(url) === '/api/auth/me')
    expect(meCall?.[1]?.headers).toMatchObject({ Authorization: 'Bearer neon-jwt' })
    expect(loadSession()).toMatchObject({ username: 'new@example.com', role: 'analyst', neonAuthUrl: AUTH_URL })
  })

  it('signs in with an email through Neon Auth', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(
      mockFetch({ ...DASHBOARD, '/api/auth/config': { neon_auth_url: AUTH_URL }, '/api/auth/me': NEON_ME }),
    )
    neon.neonSignIn.mockResolvedValue({ token: 'neon-jwt', expiresAt: FUTURE })
    neon.neonToken.mockResolvedValue({ token: 'neon-jwt', expiresAt: FUTURE })
    renderAt('/')
    fireEvent.change(await screen.findByLabelText('Username or email'), { target: { value: 'new@example.com' } })
    fill('Password', 'new-password-1')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByText('Results overview')).toBeInTheDocument()
    expect(neon.neonSignIn).toHaveBeenCalledWith(AUTH_URL, 'new@example.com', 'new-password-1')
  })

  it("shows the API's answer and ends the Neon session when the account cannot be linked", async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = String(input)
      if (url === '/api/auth/config') return Promise.resolve(new Response(JSON.stringify({ neon_auth_url: AUTH_URL })))
      const detail = "'new@example.com' already belongs to another account; ask an admin"
      return Promise.resolve(new Response(JSON.stringify({ detail }), { status: 409 }))
    })
    neon.neonSignIn.mockResolvedValue({ token: 'neon-jwt', expiresAt: FUTURE })
    renderAt('/')
    fireEvent.change(await screen.findByLabelText('Username or email'), { target: { value: 'new@example.com' } })
    fill('Password', 'new-password-1')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('already belongs to another account')
    expect(neon.neonSignOut).toHaveBeenCalledWith(AUTH_URL)
    expect(loadSession()).toBeNull()
  })

  it('offers no sign-up and explains email sign-in when Neon is off', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch({ '/api/auth/config': { neon_auth_url: null } }))
    renderAt('/')
    fill('Username', 'someone@example.com')
    fill('Password', 'whatever-1')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('email sign-in is not enabled here')
    expect(screen.queryByRole('tab', { name: 'Create account' })).not.toBeInTheDocument()
    expect(neon.neonSignIn).not.toHaveBeenCalled()
  })

  it('logs out of Neon too', async () => {
    saveSession({ token: 'neon-jwt', username: 'new@example.com', role: 'analyst', expiresAt: FUTURE, neonAuthUrl: AUTH_URL })
    neon.neonToken.mockResolvedValue({ token: 'neon-jwt', expiresAt: FUTURE })
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch(DASHBOARD))
    renderAt('/')
    expect(await screen.findByText('Results overview')).toBeInTheDocument()
    fireEvent.click(screen.getAllByRole('button', { name: 'Log out' })[0]!)
    expect(neon.neonSignOut).toHaveBeenCalledWith(AUTH_URL)
    expect(loadSession()).toBeNull()
  })
})
