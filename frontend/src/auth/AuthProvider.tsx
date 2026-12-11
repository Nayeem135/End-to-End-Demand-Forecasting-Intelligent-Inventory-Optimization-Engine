import { useEffect, useMemo, useState, type ReactNode } from 'react'

import { api } from '../api/client'
import { AuthContext, type AuthValue } from './context'
import { neonSignIn, neonSignOut, neonSignUp, type NeonToken } from './neon'
import { clearSession, loadSession, onSessionChange, saveSession, type Session } from './session'

/** Ask the API who a fresh Neon token belongs to (it links the account) and keep the session. */
async function startNeonSession(authUrl: string, token: NeonToken): Promise<void> {
  try {
    const account = await api.me(token.token)
    saveSession({
      token: token.token,
      username: account.username,
      role: account.role,
      expiresAt: token.expiresAt,
      neonAuthUrl: authUrl,
    })
  } catch (err: unknown) {
    await neonSignOut(authUrl) // do not leave a Neon session the dashboard cannot use
    throw err
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(() => loadSession())

  useEffect(() => onSessionChange(setSession), [])

  const value = useMemo<AuthValue>(
    () => ({
      user: session ? { username: session.username, role: session.role } : null,
      login: async (username, password) => {
        const token = await api.login(username, password)
        saveSession({
          token: token.access_token,
          username: token.username,
          role: token.role,
          expiresAt: Date.now() + token.expires_in * 1000,
        })
      },
      loginWithEmail: async (authUrl, email, password) => {
        await startNeonSession(authUrl, await neonSignIn(authUrl, email, password))
      },
      signUp: async (authUrl, name, email, password) => {
        await startNeonSession(authUrl, await neonSignUp(authUrl, name, email, password))
      },
      logout: () => {
        const neonAuthUrl = session?.neonAuthUrl
        clearSession()
        if (neonAuthUrl !== undefined) void neonSignOut(neonAuthUrl)
      },
    }),
    [session],
  )
  return <AuthContext value={value}>{children}</AuthContext>
}
