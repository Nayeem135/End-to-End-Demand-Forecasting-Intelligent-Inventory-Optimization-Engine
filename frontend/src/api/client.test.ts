import { describe, expect, it, vi } from 'vitest'

import { loadSession, saveSession } from '../auth/session'
import { api, ApiError, buildQuery } from './client'

const neon = vi.hoisted(() => ({ neonToken: vi.fn() }))
vi.mock('../auth/neon', () => neon)

const FUTURE = Date.now() + 3_600_000
const AUTH_URL = 'https://auth.example.test/neondb/auth'

function bearerOf(call: unknown[] | undefined): string | undefined {
  const init = call?.[1] as RequestInit | undefined
  return (init?.headers as Record<string, string> | undefined)?.Authorization
}

describe('buildQuery', () => {
  it('skips empty values and encodes the rest', () => {
    expect(buildQuery({ a: 1, b: '', c: undefined, d: null, e: 'x y', f: false })).toBe('?a=1&e=x+y&f=false')
    expect(buildQuery({})).toBe('')
  })
})

describe('api client', () => {
  it('raises ApiError with the server detail message', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ detail: 'run not found' }), { status: 404 }),
    )
    await expect(api.overview()).rejects.toEqual(new ApiError(404, 'run not found'))
  })

  it('posts what-if parameters as JSON', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(new Response(JSON.stringify({ params: {}, portfolio: [], elapsed_ms: 1 }), { status: 200 }))
    await api.whatIf({ service_level: 0.9 })
    const [url, init] = spy.mock.calls[0] ?? []
    expect(url).toBe('/api/simulation/what-if')
    expect(init?.method).toBe('POST')
    expect(init?.body).toBe(JSON.stringify({ service_level: 0.9 }))
  })

  it('encodes series ids in paths', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('[]', { status: 200 }))
    await api.explanation('A B')
    expect(spy.mock.calls[0]?.[0]).toBe('/api/series/A%20B/explanation')
  })
})

describe('authentication', () => {
  it('sends the session token as a bearer header', async () => {
    saveSession({ token: 'tok-1', username: 'ana', role: 'analyst', expiresAt: FUTURE })
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { status: 200 }))
    await api.overview()
    const headers = spy.mock.calls[0]?.[1]?.headers as Record<string, string>
    expect(headers.Authorization).toBe('Bearer tok-1')
  })

  it('sends no Authorization header without a session', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { status: 200 }))
    await api.overview()
    const headers = spy.mock.calls[0]?.[1]?.headers as Record<string, string>
    expect(headers.Authorization).toBeUndefined()
  })

  it('ends the session when the API answers 401', async () => {
    saveSession({ token: 'old', username: 'ana', role: 'analyst', expiresAt: FUTURE })
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ detail: 'invalid or expired token; log in again' }), { status: 401 }),
    )
    await expect(api.overview()).rejects.toEqual(new ApiError(401, 'invalid or expired token; log in again'))
    expect(loadSession()).toBeNull()
  })

  it('logs in with an OAuth2 password form', async () => {
    const token = { access_token: 't', token_type: 'bearer', expires_in: 3600, username: 'ana', role: 'analyst' }
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify(token), { status: 200 }))
    await expect(api.login('ana', 'p@ss word')).resolves.toEqual(token)
    const [url, init] = spy.mock.calls[0] ?? []
    expect(url).toBe('/api/auth/token')
    expect(init?.method).toBe('POST')
    expect(String(init?.body)).toBe('username=ana&password=p%40ss+word')
  })
})

describe('Neon Auth sessions', () => {
  const neonSession = { token: 'old', username: 'a@example.com', role: 'analyst' as const, expiresAt: 0, neonAuthUrl: AUTH_URL }

  it('sends a renewed Neon token and keeps it', async () => {
    saveSession(neonSession)
    neon.neonToken.mockResolvedValue({ token: 'fresh', expiresAt: FUTURE })
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', { status: 200 }))
    await api.overview()
    expect(neon.neonToken).toHaveBeenCalledWith(AUTH_URL)
    expect(bearerOf(spy.mock.calls[0])).toBe('Bearer fresh')
    expect(loadSession()).toMatchObject({ token: 'fresh', expiresAt: FUTURE, neonAuthUrl: AUTH_URL })
  })

  it('renews once and retries when a Neon token expires in flight', async () => {
    saveSession(neonSession)
    neon.neonToken
      .mockResolvedValueOnce({ token: 'about-to-expire', expiresAt: FUTURE })
      .mockResolvedValueOnce({ token: 'renewed', expiresAt: FUTURE })
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: 'invalid or expired token' }), { status: 401 }))
      .mockResolvedValueOnce(new Response('{"ok":true}', { status: 200 }))
    await expect(api.overview()).resolves.toEqual({ ok: true })
    expect(spy.mock.calls.map(bearerOf)).toEqual(['Bearer about-to-expire', 'Bearer renewed'])
  })

  it('ends the session when Neon no longer knows the user', async () => {
    saveSession(neonSession)
    neon.neonToken.mockResolvedValue(null)
    const spy = vi.spyOn(globalThis, 'fetch')
    await expect(api.overview()).rejects.toEqual(new ApiError(401, 'your sign-in has ended; please sign in again'))
    expect(spy).not.toHaveBeenCalled()
    expect(loadSession()).toBeNull()
  })
})

describe('public auth calls', () => {
  it('reads the sign-in options and asks who a token belongs to', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify({ neon_auth_url: AUTH_URL }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ username: 'a@example.com', role: 'analyst' }), { status: 200 }))
    expect(await api.authConfig()).toEqual({ neon_auth_url: AUTH_URL })
    expect((await api.me('neon-jwt')).username).toBe('a@example.com')
    expect(spy.mock.calls[0]?.[0]).toBe('/api/auth/config')
    expect(spy.mock.calls[1]?.[0]).toBe('/api/auth/me')
    expect(bearerOf(spy.mock.calls[1])).toBe('Bearer neon-jwt')
  })
})
