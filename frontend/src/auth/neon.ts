// Neon Auth (managed Better Auth) in the browser: email sign-up and sign-in, and the
// short-lived JWT (15 minutes) that the API accepts for these accounts. Neon keeps the
// real session in its own cookie, so a fresh JWT can be fetched whenever one expires.
// The SDK is loaded on first use only, so dashboards without Neon sign-up never fetch it.
import type { VanillaBetterAuthClient } from '@neon/auth'

export interface NeonToken {
  token: string
  /** Expiry of `token` as epoch milliseconds. */
  expiresAt: number
}

const clients = new Map<string, Promise<VanillaBetterAuthClient>>()

function client(authUrl: string): Promise<VanillaBetterAuthClient> {
  let pending = clients.get(authUrl)
  if (pending === undefined) {
    pending = Promise.all([import('@neon/auth'), import('@neon/auth/vanilla/adapters')]).then(
      ([{ createAuthClient }, { BetterAuthVanillaAdapter }]) =>
        createAuthClient(authUrl, { adapter: BetterAuthVanillaAdapter() }),
    )
    clients.set(authUrl, pending)
  }
  return pending
}

/** Expiry (epoch ms) from a JWT's `exp` claim; 0 when the token is not a readable JWT. */
export function expiryOf(jwt: string): number {
  const payload = jwt.split('.')[1]
  if (!payload) return 0
  try {
    const json: unknown = JSON.parse(atob(payload.replace(/-/g, '+').replace(/_/g, '/')))
    const exp = json && typeof json === 'object' ? (json as { exp?: unknown }).exp : undefined
    return typeof exp === 'number' ? exp * 1000 : 0
  } catch {
    return 0
  }
}

function messageOf(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message) return err.message
  if (err && typeof err === 'object' && 'message' in err && typeof err.message === 'string') {
    return err.message
  }
  return fallback
}

/** Run an SDK call that answers `{ error }` or throws; either way fail with Neon's message. */
async function run(call: () => Promise<{ error: unknown }>, fallback: string): Promise<void> {
  let result: { error: unknown }
  try {
    result = await call()
  } catch (err: unknown) {
    throw new Error(messageOf(err, fallback))
  }
  if (result.error) throw new Error(messageOf(result.error, fallback))
}

/** The JWT of the current Neon session, or `null` when nobody is signed in to Neon. */
export async function neonToken(authUrl: string): Promise<NeonToken | null> {
  const auth = await client(authUrl)
  const { data } = await auth.getSession()
  const jwt = data?.session.token
  return jwt ? { token: jwt, expiresAt: expiryOf(jwt) } : null
}

async function tokenAfterSignIn(authUrl: string): Promise<NeonToken> {
  const token = await neonToken(authUrl)
  if (token === null) throw new Error('Neon Auth did not start a session; please try again')
  return token
}

/** Create a Neon Auth account (Neon signs the new user in straight away). */
export async function neonSignUp(
  authUrl: string,
  name: string,
  email: string,
  password: string,
): Promise<NeonToken> {
  const auth = await client(authUrl)
  await run(() => auth.signUp.email({ name, email, password }), 'sign-up failed')
  return tokenAfterSignIn(authUrl)
}

/** Sign in to an existing Neon Auth account. */
export async function neonSignIn(authUrl: string, email: string, password: string): Promise<NeonToken> {
  const auth = await client(authUrl)
  await run(() => auth.signIn.email({ email, password }), 'sign-in failed')
  return tokenAfterSignIn(authUrl)
}

/** End the Neon session (best effort: the local session is cleared regardless). */
export async function neonSignOut(authUrl: string): Promise<void> {
  try {
    const auth = await client(authUrl)
    await auth.signOut()
  } catch {
    // already signed out or offline: nothing else to undo
  }
}
