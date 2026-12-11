import { useState, type FormEvent, type ReactNode } from 'react'

import { useAuth } from '../auth/context'

/** Username/password form; on success the session changes and the app re-renders signed in. */
export function LoginForm({
  heading,
  footer,
  className = '',
}: {
  heading?: ReactNode
  footer?: ReactNode
  className?: string
}) {
  const { login } = useAuth()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await login(username.trim(), password)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  const input =
    'mt-1 w-full rounded-lg border border-slate-300 px-3 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none'
  return (
    <form
      onSubmit={(event) => void submit(event)}
      className={`rounded-xl border border-slate-200 bg-white p-6 shadow-sm ${className}`}
    >
      {heading}
      <label className="mt-5 block text-sm font-medium text-slate-700" htmlFor="username">
        Username
      </label>
      <input
        id="username"
        autoComplete="username"
        required
        placeholder="e.g. analyst"
        value={username}
        onChange={(e) => setUsername(e.target.value)}
        className={input}
      />
      <label className="mt-4 block text-sm font-medium text-slate-700" htmlFor="password">
        Password
      </label>
      <input
        id="password"
        type="password"
        autoComplete="current-password"
        required
        value={password}
        onChange={(e) => setPassword(e.target.value)}
        className={input}
      />
      {error && (
        <p role="alert" className="mt-4 rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">
          {error}
        </p>
      )}
      <button
        type="submit"
        disabled={busy}
        className="mt-6 w-full rounded-lg bg-indigo-600 px-3 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500 disabled:opacity-60"
      >
        {busy ? 'Signing in…' : 'Sign in'}
      </button>
      {footer}
    </form>
  )
}
