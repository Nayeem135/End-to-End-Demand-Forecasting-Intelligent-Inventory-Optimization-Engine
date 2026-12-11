import { api } from '../api/client'
import { useApi } from '../hooks/useApi'

/** The Neon Auth URL when the API has email sign-up enabled; `null` otherwise or while loading. */
export function useNeonAuthUrl(): string | null {
  const config = useApi(() => api.authConfig(), [])
  return config.data?.neon_auth_url ?? null
}
