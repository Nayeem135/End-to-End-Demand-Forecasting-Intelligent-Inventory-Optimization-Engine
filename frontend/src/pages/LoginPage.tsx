import { Link } from 'react-router-dom'

import { LoginForm } from '../components/LoginForm'

/** Full-screen sign-in, shown for any dashboard address opened without a session. */
export function LoginPage() {
  return (
    <div className="flex min-h-full flex-col items-center justify-center bg-slate-100 px-4">
      <LoginForm
        className="w-full max-w-sm"
        heading={
          <>
            <p className="text-lg font-semibold text-slate-900">Demand&nbsp;Engine</p>
            <p className="mt-1 text-sm text-slate-500">Sign in to see forecasts and inventory decisions.</p>
          </>
        }
      />
      <Link to="/" className="mt-4 text-sm text-indigo-600 hover:text-indigo-500">
        ← What is this project?
      </Link>
    </div>
  )
}
