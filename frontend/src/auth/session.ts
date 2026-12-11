// The logged-in session (JWT + who it belongs to), kept in localStorage so a page
// refresh stays logged in until the token expires. Listeners hear every change,
// including the automatic logout when the API answers 401. A Neon Auth session outlives
// its 15-minute JWT: the API client renews the token from Neon before using it.
import type { Role } from '../api/types'

export interface Session {
  token: string
  username: string
  role: Role
  /** Expiry of `token` as epoch milliseconds. */
  expiresAt: number
  /** Set when the user signed in with Neon Auth: where to renew the token. */
  neonAuthUrl?: string
}

export const SESSION_KEY = 'demand-engine.session'

type Listener = (session: Session | null) => void
const listeners = new Set<Listener>()

function isSession(value: unknown): value is Session {
  if (!value || typeof value !== 'object') return false
  const v = value as Record<string, unknown>
  return (
    typeof v.token === 'string' &&
    typeof v.username === 'string' &&
    (v.role === 'admin' || v.role === 'analyst') &&
    typeof v.expiresAt === 'number' &&
    (v.neonAuthUrl === undefined || typeof v.neonAuthUrl === 'string')
  )
}

/**
 * The stored session if it is well-formed and usable; otherwise clears it.
 * A local session ends when its token expires; a Neon session stays until Neon says it
 * has ended (the token is renewed on the next API call).
 */
export function loadSession(now: number = Date.now()): Session | null {
  const raw = localStorage.getItem(SESSION_KEY)
  if (raw === null) return null
  let parsed: unknown = null
  try {
    parsed = JSON.parse(raw)
  } catch {
    // corrupt entry: treated as logged out below
  }
  if (isSession(parsed) && (parsed.expiresAt > now || parsed.neonAuthUrl !== undefined)) return parsed
  localStorage.removeItem(SESSION_KEY)
  return null
}

export function saveSession(session: Session): void {
  localStorage.setItem(SESSION_KEY, JSON.stringify(session))
  listeners.forEach((listener) => listener(session))
}

export function clearSession(): void {
  localStorage.removeItem(SESSION_KEY)
  listeners.forEach((listener) => listener(null))
}

/** Subscribe to session changes; returns the unsubscribe function. */
export function onSessionChange(listener: Listener): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}
