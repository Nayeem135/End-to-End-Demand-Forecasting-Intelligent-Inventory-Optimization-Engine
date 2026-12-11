import { beforeEach, describe, expect, it, vi } from 'vitest'

import { expiryOf, neonSignIn, neonSignOut, neonSignUp, neonToken } from './neon'

const sdk = vi.hoisted(() => ({
  getSession: vi.fn(),
  signUpEmail: vi.fn(),
  signInEmail: vi.fn(),
  signOut: vi.fn(),
}))

vi.mock('@neon/auth', () => ({
  createAuthClient: () => ({
    getSession: sdk.getSession,
    signUp: { email: sdk.signUpEmail },
    signIn: { email: sdk.signInEmail },
    signOut: sdk.signOut,
  }),
}))
vi.mock('@neon/auth/vanilla/adapters', () => ({ BetterAuthVanillaAdapter: () => ({}) }))

const URL = 'https://auth.example.test/neondb/auth'

function jwtExpiring(epochSeconds: number): string {
  const payload = btoa(JSON.stringify({ sub: 'u1', exp: epochSeconds })).replace(/=+$/, '')
  return `header.${payload.replace(/\+/g, '-').replace(/\//g, '_')}.signature`
}

describe('Neon Auth helpers', () => {
  beforeEach(() => {
    sdk.getSession.mockResolvedValue({ data: { session: { token: jwtExpiring(2_000) } }, error: null })
  })

  it('reads the expiry of a JWT', () => {
    expect(expiryOf(jwtExpiring(1_700_000_000))).toBe(1_700_000_000_000)
    expect(expiryOf('not-a-jwt')).toBe(0)
    expect(expiryOf('a.!!!.c')).toBe(0)
  })

  it('signs up and returns the session token for the API', async () => {
    sdk.signUpEmail.mockResolvedValue({ data: { user: { id: 'u1' } }, error: null })
    await expect(neonSignUp(URL, 'Ana', 'ana@example.com', 'long-password')).resolves.toEqual({
      token: jwtExpiring(2_000),
      expiresAt: 2_000_000,
    })
    expect(sdk.signUpEmail).toHaveBeenCalledWith({ name: 'Ana', email: 'ana@example.com', password: 'long-password' })
  })

  it("reports Neon's message whether it answers with an error or throws", async () => {
    sdk.signUpEmail.mockResolvedValue({ data: null, error: { message: 'User already exists' } })
    await expect(neonSignUp(URL, 'Ana', 'ana@example.com', 'long-password')).rejects.toThrow('User already exists')
    sdk.signInEmail.mockRejectedValue(Object.assign(new Error('Invalid email or password'), { status: 401 }))
    await expect(neonSignIn(URL, 'ana@example.com', 'wrong')).rejects.toThrow('Invalid email or password')
  })

  it('has no token without a Neon session', async () => {
    sdk.getSession.mockResolvedValue({ data: null, error: null })
    await expect(neonToken(URL)).resolves.toBeNull()
    sdk.signInEmail.mockResolvedValue({ data: {}, error: null })
    await expect(neonSignIn(URL, 'ana@example.com', 'pw-long-enough')).rejects.toThrow('did not start a session')
  })

  it('signs out without failing when Neon is unreachable', async () => {
    sdk.signOut.mockRejectedValue(new Error('offline'))
    await expect(neonSignOut(URL)).resolves.toBeUndefined()
  })
})
