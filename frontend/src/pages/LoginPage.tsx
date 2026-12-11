import { Link } from 'react-router-dom'

import { AuthPanel } from '../components/AuthPanel'

/** Full-screen sign-in, shown for any dashboard address opened without a session. */
export function LoginPage() {
  return (
    <div className="flex min-h-full flex-col items-center justify-center bg-slate-100 px-4">
      <AuthPanel
        className="w-full max-w-sm"
        title="Demand Engine"
        subtitle="Sign in to see forecasts and inventory decisions."
      />
      <Link to="/" className="mt-4 text-sm text-indigo-600 hover:text-indigo-500">
        ← What is this project?
      </Link>
    </div>
  )
}
