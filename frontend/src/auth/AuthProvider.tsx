import { useEffect, useMemo, useState, type ReactNode } from 'react'

import { api } from '../api/client'
import { AuthContext, type AuthValue } from './context'
import { clearSession, loadSession, onSessionChange, saveSession, type Session } from './session'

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
      logout: clearSession,
    }),
    [session],
  )
  return <AuthContext value={value}>{children}</AuthContext>
}
