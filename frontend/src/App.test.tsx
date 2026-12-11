import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { AuthGate } from './App'
import { AuthProvider } from './auth/AuthProvider'
import { loadSession, saveSession } from './auth/session'
import { mockFetch, PORTFOLIO, RUN, SENSITIVITY } from './test/fixtures'

const DASHBOARD = {
  '/api/overview': RUN,
  '/api/simulation/portfolio': PORTFOLIO,
  '/api/simulation/sensitivity': SENSITIVITY,
}

function renderApp() {
  return render(
    <MemoryRouter>
      <AuthProvider>
        <AuthGate />
      </AuthProvider>
    </MemoryRouter>,
  )
}

function signIn(username: string, password: string) {
  fireEvent.change(screen.getByLabelText('Username'), { target: { value: username } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: password } })
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
}

describe('login', () => {
  it('shows the login screen until the user signs in, then the dashboard', async () => {
    const token = { access_token: 'tok', token_type: 'bearer', expires_in: 3600, username: 'ana', role: 'analyst' }
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch({ ...DASHBOARD, '/api/auth/token': token }))
    renderApp()
    expect(screen.queryByText('42.5%')).not.toBeInTheDocument()
    signIn('ana', 'secret-pw')
    expect(await screen.findByText('42.5%')).toBeInTheDocument()
    expect(screen.getAllByText('ana')[0]).toBeInTheDocument()
    expect(loadSession()?.token).toBe('tok')
  })

  it('shows the API message when the credentials are wrong', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() =>
      Promise.resolve(new Response(JSON.stringify({ detail: 'incorrect username or password' }), { status: 401 })),
    )
    renderApp()
    signIn('ana', 'wrong')
    expect(await screen.findByRole('alert')).toHaveTextContent('incorrect username or password')
    expect(loadSession()).toBeNull()
  })

  it('keeps a stored session and logs out on request', async () => {
    saveSession({ token: 'tok', username: 'adm', role: 'admin', expiresAt: Date.now() + 60_000 })
    vi.spyOn(globalThis, 'fetch').mockImplementation(mockFetch(DASHBOARD))
    renderApp()
    expect(await screen.findByText('42.5%')).toBeInTheDocument()
    expect(screen.getAllByText(/admin/)[0]).toBeInTheDocument()
    fireEvent.click(screen.getAllByRole('button', { name: 'Log out' })[0]!)
    expect(await screen.findByRole('button', { name: 'Sign in' })).toBeInTheDocument()
    expect(loadSession()).toBeNull()
  })

  it('returns to the login screen when the token is rejected', async () => {
    saveSession({ token: 'expired', username: 'ana', role: 'analyst', expiresAt: Date.now() + 60_000 })
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ detail: 'invalid or expired token; log in again' }), { status: 401 }),
    )
    renderApp()
    expect(await screen.findByRole('button', { name: 'Sign in' })).toBeInTheDocument()
  })
})
