import { createContext, useContext } from 'react'

import type { Role } from '../api/types'

export interface AuthUser {
  username: string
  role: Role
}

export interface AuthValue {
  user: AuthUser | null
  login: (username: string, password: string) => Promise<void>
  logout: () => void
}

// Outside an AuthProvider (e.g. page tests) nobody is logged in and nothing happens.
export const AuthContext = createContext<AuthValue>({
  user: null,
  login: () => Promise.resolve(),
  logout: () => {},
})

export function useAuth(): AuthValue {
  return useContext(AuthContext)
}
