import { afterEach, describe, expect, it, vi } from 'vitest'

import { clearSession, loadSession, onSessionChange, saveSession, SESSION_KEY, type Session } from './session'

const SESSION: Session = { token: 'abc', username: 'ana', role: 'analyst', expiresAt: 2_000 }

describe('session store', () => {
  let unsubscribe: (() => void) | undefined
  afterEach(() => unsubscribe?.())

  it('round-trips a valid session until it expires', () => {
    saveSession(SESSION)
    expect(loadSession(1_999)).toEqual(SESSION)
    expect(loadSession(2_000)).toBeNull()
    expect(localStorage.getItem(SESSION_KEY)).toBeNull() // expired entries are removed
  })

  it('keeps a Neon session after its short token expires (it is renewed on use)', () => {
    const neon: Session = { ...SESSION, neonAuthUrl: 'https://auth.example.test/neondb/auth' }
    saveSession(neon)
    expect(loadSession(5_000)).toEqual(neon)
    localStorage.setItem(SESSION_KEY, JSON.stringify({ ...SESSION, neonAuthUrl: 42 }))
    expect(loadSession(0)).toBeNull()
  })

  it('treats corrupt or foreign entries as logged out', () => {
    localStorage.setItem(SESSION_KEY, '{not json')
    expect(loadSession(0)).toBeNull()
    localStorage.setItem(SESSION_KEY, JSON.stringify({ ...SESSION, role: 'root' }))
    expect(loadSession(0)).toBeNull()
  })

  it('notifies listeners on login and logout', () => {
    const listener = vi.fn()
    unsubscribe = onSessionChange(listener)
    saveSession(SESSION)
    clearSession()
    expect(listener.mock.calls).toEqual([[SESSION], [null]])
    unsubscribe()
    saveSession(SESSION)
    expect(listener).toHaveBeenCalledTimes(2)
  })
})
