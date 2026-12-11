import { useState, type FormEvent } from 'react'

import { useAuth } from '../auth/context'
import { ERROR_CLASS, INPUT_CLASS, LABEL_CLASS, SUBMIT_CLASS } from './formStyles'

/**
 * Sign-in form. A username goes to the API's own login; an email (when Neon sign-up is
 * on) to Neon Auth. On success the session changes and the app re-renders signed in.
 */
export function LoginForm({ neonAuthUrl }: { neonAuthUrl: string | null }) {
  const { login, loginWithEmail } = useAuth()
  const [identifier, setIdentifier] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    const name = identifier.trim()
    try {
      if (!name.includes('@')) await login(name, password)
      else if (neonAuthUrl === null) throw new Error('email sign-in is not enabled here; use your username')
      else await loginWithEmail(neonAuthUrl, name, password)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  return (
    <form onSubmit={(event) => void submit(event)}>
      <label className={LABEL_CLASS} htmlFor="username">
        {neonAuthUrl === null ? 'Username' : 'Username or email'}
      </label>
      <input
        id="username"
        autoComplete="username"
        required
        placeholder={neonAuthUrl === null ? 'e.g. analyst' : 'e.g. analyst or you@example.com'}
        value={identifier}
        onChange={(e) => setIdentifier(e.target.value)}
        className={INPUT_CLASS}
      />
      <label className={LABEL_CLASS} htmlFor="password">
        Password
      </label>
      <input
        id="password"
        type="password"
        autoComplete="current-password"
        required
        value={password}
        onChange={(e) => setPassword(e.target.value)}
        className={INPUT_CLASS}
      />
      {error && (
        <p role="alert" className={ERROR_CLASS}>
          {error}
        </p>
      )}
      <button type="submit" disabled={busy} className={SUBMIT_CLASS}>
        {busy ? 'Signing in…' : 'Sign in'}
      </button>
    </form>
  )
}
