import { lazy } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'

import { AuthProvider } from './auth/AuthProvider'
import { useAuth } from './auth/context'
import { Layout } from './components/Layout'
import { LandingPage } from './pages/LandingPage'
import { LoginPage } from './pages/LoginPage'

// Pages are code-split so the first screen loads only what it needs.
const OverviewPage = lazy(() => import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })))
const ForecastsPage = lazy(() => import('./pages/ForecastsPage').then((m) => ({ default: m.ForecastsPage })))
const InventoryPage = lazy(() => import('./pages/InventoryPage').then((m) => ({ default: m.InventoryPage })))
const WhatIfPage = lazy(() => import('./pages/WhatIfPage').then((m) => ({ default: m.WhatIfPage })))
const ModelsPage = lazy(() => import('./pages/ModelsPage').then((m) => ({ default: m.ModelsPage })))

export function AppRoutes() {
  return (
    <Routes>
      <Route path="about" element={<LandingPage />} />
      <Route element={<Layout />}>
        <Route index element={<OverviewPage />} />
        <Route path="forecasts" element={<ForecastsPage />} />
        <Route path="inventory" element={<InventoryPage />} />
        <Route path="what-if" element={<WhatIfPage />} />
        <Route path="models" element={<ModelsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}

/** Without a session: the public front page, and a login screen for any dashboard address. */
export function PublicRoutes() {
  return (
    <Routes>
      <Route index element={<LandingPage />} />
      <Route path="about" element={<LandingPage />} />
      <Route path="*" element={<LoginPage />} />
    </Routes>
  )
}

/** Every dashboard page needs a login; after signing in, the address that was asked for is shown. */
export function AuthGate() {
  const { user } = useAuth()
  return user ? <AppRoutes /> : <PublicRoutes />
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AuthGate />
      </AuthProvider>
    </BrowserRouter>
  )
}
