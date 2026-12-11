import type {
  AuthResponse,
  CatalogMeta,
  CustomProbe,
  CustomProbePayload,
  ExtractionMode,
  IdentificationJob,
  OfflineIdentificationPayload,
  OnlineIdentificationPayload,
  User,
} from './types'

const TOKEN_STORAGE_KEY = 'vestigia_access_token'

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_STORAGE_KEY)
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token)
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
  }
}

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

function extractErrorMessage(body: unknown, fallback: string): string {
  if (!body || typeof body !== 'object') {
    return fallback
  }
  const detail = (body as { detail?: unknown }).detail
  if (typeof detail === 'string' && detail.trim()) {
    return detail
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0] as { msg?: string; loc?: unknown[] }
    if (first?.msg) {
      const loc = Array.isArray(first.loc) ? first.loc.slice(1).join('.') : ''
      return loc ? `${loc}: ${first.msg}` : first.msg
    }
  }
  return fallback
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  token?: string | null,
): Promise<T> {
  const headers = new Headers(options.headers || {})
  if (!headers.has('Content-Type') && options.body) {
    headers.set('Content-Type', 'application/json')
  }
  const authToken = token !== undefined ? token : getStoredToken()
  if (authToken) {
    headers.set('Authorization', `Bearer ${authToken}`)
  }

  const response = await fetch(path, {
    ...options,
    headers,
  })

  if (response.status === 204) {
    return undefined as T
  }

  let data: unknown = null
  try {
    data = await response.json()
  } catch {
    data = null
  }

  if (!response.ok) {
    const message = extractErrorMessage(data, `请求失败 (HTTP ${response.status})`)
    throw new ApiError(message, response.status)
  }

  return data as T
}

export const api = {
  getMeta: () => request<CatalogMeta>('/api/meta', {}, null),

  register: (payload: { username: string; email: string; password: string }) =>
    request<AuthResponse>(
      '/api/auth/register',
      { method: 'POST', body: JSON.stringify(payload) },
      null,
    ),

  login: (payload: { identifier: string; password: string }) =>
    request<AuthResponse>(
      '/api/auth/login',
      { method: 'POST', body: JSON.stringify(payload) },
      null,
    ),

  me: () => request<User>('/api/auth/me'),

  createOnlineIdentification: (payload: OnlineIdentificationPayload) =>
    request<IdentificationJob>('/api/identifications', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  createOfflineIdentification: (payload: OfflineIdentificationPayload) =>
    request<IdentificationJob>('/api/identifications/offline', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listIdentifications: (limit = 30) =>
    request<{ items: IdentificationJob[] }>(`/api/identifications?limit=${limit}`),

  getIdentification: (jobId: string) =>
    request<IdentificationJob>(`/api/identifications/${jobId}`),

  deleteIdentification: (jobId: string) =>
    request<void>(`/api/identifications/${jobId}`, { method: 'DELETE' }),

  getIdentificationHtmlReport: async (jobId: string): Promise<string> => {
    const headers = new Headers()
    const token = getStoredToken()
    if (token) {
      headers.set('Authorization', `Bearer ${token}`)
    }
    const response = await fetch(`/api/identifications/${jobId}/report.html`, {
      headers,
    })
    if (!response.ok) {
      let body: unknown = null
      try {
        body = await response.json()
      } catch {
        body = null
      }
      throw new ApiError(
        extractErrorMessage(body, `生成 HTML 报告失败 (HTTP ${response.status})`),
        response.status,
      )
    }
    return response.text()
  },

  listCustomProbes: () => request<{ items: CustomProbe[] }>('/api/custom-probes'),

  createCustomProbe: (payload: CustomProbePayload) =>
    request<CustomProbe>('/api/custom-probes', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  updateCustomProbe: (probeId: number, payload: CustomProbePayload) =>
    request<CustomProbe>(`/api/custom-probes/${probeId}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  deleteCustomProbe: (probeId: number) =>
    request<void>(`/api/custom-probes/${probeId}`, { method: 'DELETE' }),

  previewCustomProbeParse: (payload: {
    extraction_mode: ExtractionMode
    categories: string[]
    regex_pattern: string | null
    case_sensitive: boolean
    length_field: 'content' | 'reasoning_content'
    sample_response: string
  }) =>
    request<{ feature_kind: string; extracted_value: string }>(
      '/api/custom-probes/preview-parse',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),
}
