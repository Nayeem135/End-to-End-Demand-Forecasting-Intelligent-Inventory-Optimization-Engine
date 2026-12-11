import { useState, type FormEvent } from 'react'

import { useAuth } from '../auth/context'
import { ERROR_CLASS, INPUT_CLASS, LABEL_CLASS, SUBMIT_CLASS } from './formStyles'

const MIN_PASSWORD = 8 // Neon Auth's minimum

/** Create a Neon Auth account (email + password); the new user is signed in as an analyst. */
export function SignUpForm({ authUrl }: { authUrl: string }) {
  const { signUp } = useAuth()
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await signUp(authUrl, name.trim(), email.trim(), password)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  return (
    <form onSubmit={(event) => void submit(event)}>
      <label className={LABEL_CLASS} htmlFor="signup-name">
        Name
      </label>
      <input
        id="signup-name"
        autoComplete="name"
        required
        value={name}
        onChange={(e) => setName(e.target.value)}
        className={INPUT_CLASS}
      />
      <label className={LABEL_CLASS} htmlFor="signup-email">
        Email
      </label>
      <input
        id="signup-email"
        type="email"
        autoComplete="email"
        required
        placeholder="you@example.com"
        value={email}
        onChange={(e) => setEmail(e.target.value)}
        className={INPUT_CLASS}
      />
      <label className={LABEL_CLASS} htmlFor="signup-password">
        Password
      </label>
      <input
        id="signup-password"
        type="password"
        autoComplete="new-password"
        required
        minLength={MIN_PASSWORD}
        placeholder={`at least ${MIN_PASSWORD} characters`}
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
        {busy ? 'Creating account…' : 'Create account'}
      </button>
    </form>
  )
}
