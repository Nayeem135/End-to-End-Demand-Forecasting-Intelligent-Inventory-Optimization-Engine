import { createContext, useContext } from 'react'

import type { Role } from '../api/types'

export interface AuthUser {
  username: string
  role: Role
}

export interface AuthValue {
  user: AuthUser | null
  /** Sign in with an account made by an admin (username + password, checked by the API). */
  login: (username: string, password: string) => Promise<void>
  /** Sign in to an account created with Neon Auth (email + password, checked by Neon). */
  loginWithEmail: (authUrl: string, email: string, password: string) => Promise<void>
  /** Create a Neon Auth account; the new user is signed in as an analyst. */
  signUp: (authUrl: string, name: string, email: string, password: string) => Promise<void>
  logout: () => void
}

// Outside an AuthProvider (e.g. page tests) nobody is logged in and nothing happens.
export const AuthContext = createContext<AuthValue>({
  user: null,
  login: () => Promise.resolve(),
  loginWithEmail: () => Promise.resolve(),
  signUp: () => Promise.resolve(),
  logout: () => {},
})

export function useAuth(): AuthValue {
  return useContext(AuthContext)
}
