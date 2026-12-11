export type DistanceType = 'total_variation' | 'jensen_shannon'

export type ExtractionMode =
  | 'exact_categories'
  | 'first_number'
  | 'regex'
  | 'text_exact'
  | 'length_bucket'

export interface ExtractionModeMeta {
  id: ExtractionMode
  title: string
  description: string
}

export interface CustomProbe {
  id: number
  probe_key: string
  user_id: number
  title: string
  description: string
  prompt: string
  system_prompt: string | null
  extraction_mode: ExtractionMode
  categories: string[]
  regex_pattern: string | null
  case_sensitive: boolean
  length_field: 'content' | 'reasoning_content'
  created_at: string
  updated_at: string
}

export interface CustomProbePayload {
  title: string
  description: string
  prompt: string
  system_prompt: string | null
  extraction_mode: ExtractionMode
  categories: string[]
  regex_pattern: string | null
  case_sensitive: boolean
  length_field: 'content' | 'reasoning_content'
}

export interface CustomProbeSnapshot {
  id: number
  probe_key: string
  title: string
  extraction_mode: ExtractionMode
  prompt: string
}

export interface User {
  id: number
  username: string
  email: string
  created_at: string
}

export interface AuthResponse {
  access_token: string
  token_type: 'bearer'
  user: User
}

export interface ProbeMeta {
  id: string
  category: string
  title: string
  en_title: string
  description: string
  field: string
}

export interface PresetMeta {
  name: string
  title?: string
  description?: string
  params: Record<string, unknown>
}

export interface RelayPresetMeta {
  id: string
  name: string
  base_url: string
  provider: 'openai_compatible' | 'anthropic'
  recommended_preset: string
  note: string
}

export interface ReferenceModelInfo {
  model: string
  vendors: string[]
  prompt_ids: string[]
  file_count: number
}

export interface ReferenceLibrarySummary {
  directory: string
  available: boolean
  file_count: number
  model_count: number
  models: ReferenceModelInfo[]
  vendors: string[]
  prompt_ids: string[]
}

export interface CatalogMeta {
  probes: ProbeMeta[]
  extraction_modes?: ExtractionModeMeta[]
  presets: PresetMeta[]
  relay_presets?: RelayPresetMeta[]
  distance_types: {
    id: DistanceType
    title: string
    description: string
  }[]
  reference_library: ReferenceLibrarySummary
}

export interface FeatureMatch {
  prompt_id: string
  params_hash: string
  distance_type: DistanceType
  distance: number
  fingerprint_path: string
}

export interface ModelMatch {
  rank: number
  model: string
  distance_type: DistanceType
  distance: number
  probability: number
  feature_matches: FeatureMatch[]
}

export interface SingleMetricPrediction {
  distance_type: DistanceType
  softmax_temperature: number
  matches: ModelMatch[]
}

export interface IdentificationResult {
  primary_distance_type: DistanceType
  softmax_temperature: number
  top_match: ModelMatch | null
  predictions: Record<DistanceType, SingleMetricPrediction>
}

export interface ProbeDistributionRecord {
  is_custom?: boolean
  custom_probe_id?: number
  title?: string
  prompt?: string
  extraction_mode?: ExtractionMode
  sample_count: number
  distribution: Record<string, number>
  stability: {
    reliable: boolean
    tv_p95: number
  } | null
  values: string[]
}

export interface IdentificationJob {
  id: string
  user_id: number
  mode: 'online' | 'offline'
  status: 'queued' | 'running' | 'completed' | 'failed'
  progress_current: number
  progress_total: number
  current_stage: string
  base_url: string
  provider: string
  model_name: string
  request_param_preset: string
  request_params?: Record<string, unknown> | null
  sample_count: number
  distance_type: DistanceType
  softmax_temperature: number
  prompt_ids: string[]
  custom_probes?: CustomProbeSnapshot[]
  probe_distributions: Record<string, ProbeDistributionRecord>
  result: IdentificationResult | null
  error_message: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface OnlineIdentificationPayload {
  base_url: string
  api_key: string
  model: string
  provider: 'openai_compatible' | 'anthropic'
  endpoint?: string | null
  request_param_preset: string
  request_params?: Record<string, unknown> | null
  sample_count: number
  distance_type: DistanceType
  softmax_temperature: number
  prompt_ids: string[]
  custom_probe_ids?: number[]
}

export interface OfflineIdentificationPayload {
  label: string
  distance_type: DistanceType
  softmax_temperature: number
  observed_distributions: {
    prompt_id: string
    params_hash?: string
    values: string[]
  }[]
}
