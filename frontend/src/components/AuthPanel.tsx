import { useState, type ReactNode } from 'react'

import { useNeonAuthUrl } from '../auth/useNeonAuthUrl'
import { LoginForm } from './LoginForm'
import { SignUpForm } from './SignUpForm'

type Mode = 'sign-in' | 'sign-up'

const MODES: { mode: Mode; label: string }[] = [
  { mode: 'sign-in', label: 'Sign in' },
  { mode: 'sign-up', label: 'Create account' },
]

/** Sign-in card; with Neon sign-up enabled it also offers "Create account". */
export function AuthPanel({
  title,
  subtitle,
  className = '',
}: {
  title: ReactNode
  subtitle: ReactNode
  className?: string
}) {
  const neonAuthUrl = useNeonAuthUrl()
  const [mode, setMode] = useState<Mode>('sign-in')
  const signingUp = neonAuthUrl !== null && mode === 'sign-up'
  return (
    <div className={`rounded-xl border border-slate-200 bg-white p-6 shadow-sm ${className}`}>
      <p className="text-xl font-semibold text-slate-900">{signingUp ? 'Create your account' : title}</p>
      <p className="mt-1 text-sm text-slate-500">
        {signingUp ? 'Sign up with your email to explore every result and what-if.' : subtitle}
      </p>
      {neonAuthUrl !== null && (
        <div role="tablist" aria-label="Account" className="mt-5 grid grid-cols-2 gap-1 rounded-lg bg-slate-100 p-1">
          {MODES.map((m) => (
            <button
              key={m.mode}
              type="button"
              role="tab"
              aria-selected={mode === m.mode}
              onClick={() => setMode(m.mode)}
              className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
                mode === m.mode ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      )}
      {neonAuthUrl !== null && mode === 'sign-up' ? (
        <SignUpForm authUrl={neonAuthUrl} />
      ) : (
        <LoginForm neonAuthUrl={neonAuthUrl} />
      )}
      <p className="mt-4 text-center text-xs text-slate-500">
        {neonAuthUrl !== null ? (
          'New accounts get analyst access. Accounts made by an admin sign in with their username.'
        ) : (
          <>
            No account yet? An admin creates one with{' '}
            <code className="rounded bg-slate-100 px-1 py-0.5 text-slate-700">demand-engine create-user</code>
          </>
        )}
      </p>
    </div>
  )
}
