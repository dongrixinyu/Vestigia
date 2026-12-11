import { useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  Check,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  FlaskConical,
  KeyRound,
  Pencil,
  Play,
  Plus,
  RotateCcw,
  Server,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from 'lucide-react'
import { api, ApiError } from '../api'
import type {
  CatalogMeta,
  CustomProbe,
  DistanceType,
  IdentificationJob,
  PresetMeta,
  RelayPresetMeta,
} from '../types'

interface DetectFormProps {
  meta: CatalogMeta | null
  customProbes: CustomProbe[]
  selectedCustomProbeIds: number[]
  onToggleCustomProbe: (probeId: number) => void
  onOpenCreateProbe: () => void
  onOpenEditProbe: (probe: CustomProbe) => void
  onDeleteCustomProbe: (probeId: number) => void
  busy: boolean
  onJobCreated: (job: IdentificationJob) => void
}

interface ParamDraft {
  temperature: string
  top_p: string
  max_tokens: string
  top_k: string
  presence_penalty: string
  frequency_penalty: string
  timeout: string
  extra_body: string
  extra_headers: string
}

const DEMO_OFFLINE_VALUES: Record<string, string> = {
  favorite_number: '137, 137, 137, 150, 137, 137, 163, 137, 137, 157',
  project_success_score: '0.35, 0.35, 0.3, 0.35, 0.4, 0.35, 0.35, 0.3',
  outdoor_trip_choice: 'forest, forest, lakeside, beach, forest, beach',
  model_identity: 'deepseek, deepseek, deepseek, deepseek, deepseek',
}

const FALLBACK_RELAY_PRESETS: RelayPresetMeta[] = [
  {
    id: 'custom',
    name: '自定义 / 小众中转站',
    base_url: '',
    provider: 'openai_compatible',
    recommended_preset: 'openrouter_v1',
    note: '手动填写任意中转站或私有部署的 Base URL 与协议类型',
  },
  {
    id: 'openrouter',
    name: 'OpenRouter',
    base_url: 'https://openrouter.ai/api/v1',
    provider: 'openai_compatible',
    recommended_preset: 'openrouter_v1',
    note: 'OpenAI 兼容接口，默认关闭缓存并省略私有 reasoning 字段',
  },
  {
    id: 'anthropic',
    name: 'Anthropic 官方',
    base_url: 'https://api.anthropic.com',
    provider: 'anthropic',
    recommended_preset: 'openrouter_v1',
    note: 'Anthropic 原生协议',
  },
  {
    id: 'deepseek',
    name: 'DeepSeek 官方',
    base_url: 'https://api.deepseek.com',
    provider: 'openai_compatible',
    recommended_preset: 'standard_v1',
    note: 'DeepSeek 官方兼容接口',
  },
]

const EXTRACTION_MODE_LABELS: Record<string, string> = {
  exact_categories: '枚举类别',
  first_number: '首个数字',
  regex: '正则提取',
  text_exact: '规范文本',
  length_bucket: '长度分桶',
}

function toOptionalString(value: unknown): string {
  if (value === null || value === undefined) return ''
  return String(value)
}

function draftFromPreset(preset?: PresetMeta): ParamDraft {
  const params = preset?.params ?? {}
  return {
    temperature: toOptionalString(params.temperature ?? 1),
    top_p: toOptionalString(params.top_p ?? 1),
    max_tokens: toOptionalString(params.max_tokens),
    top_k: toOptionalString(params.top_k),
    presence_penalty: toOptionalString(params.presence_penalty ?? 0),
    frequency_penalty: toOptionalString(params.frequency_penalty ?? 0),
    timeout: toOptionalString(params.timeout ?? 120),
    extra_body: JSON.stringify(params.extra_body ?? {}, null, 2),
    extra_headers: JSON.stringify(params.extra_headers ?? {}, null, 2),
  }
}

function parseOptionalNumber(raw: string, label: string, integer = false): number | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  const num = Number(trimmed)
  if (!Number.isFinite(num)) {
    throw new Error(`${label} 必须是有效数字`)
  }
  if (integer && !Number.isInteger(num)) {
    throw new Error(`${label} 必须是整数`)
  }
  return num
}

function parseJsonObject(raw: string, label: string): Record<string, unknown> {
  const trimmed = raw.trim()
  if (!trimmed) return {}
  let parsed: unknown
  try {
    parsed = JSON.parse(trimmed)
  } catch {
    throw new Error(`${label} 不是合法的 JSON 格式`)
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`${label} 必须是 JSON 对象（例如 {}）`)
  }
  return parsed as Record<string, unknown>
}

export function DetectForm({
  meta,
  customProbes,
  selectedCustomProbeIds,
  onToggleCustomProbe,
  onOpenCreateProbe,
  onOpenEditProbe,
  onDeleteCustomProbe,
  busy,
  onJobCreated,
}: DetectFormProps) {
  const [tab, setTab] = useState<'online' | 'offline'>('online')

  const probes = meta?.probes ?? []
  const presets = meta?.presets ?? []
  const relayPresets =
    meta?.relay_presets && meta.relay_presets.length > 0
      ? meta.relay_presets
      : FALLBACK_RELAY_PRESETS

  // Online mode state
  const [selectedRelayId, setSelectedRelayId] = useState('custom')
  const [baseUrl, setBaseUrl] = useState('')
  const [endpointOverride, setEndpointOverride] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [showKey, setShowKey] = useState(false)
  const [model, setModel] = useState('')
  const [provider, setProvider] = useState<'openai_compatible' | 'anthropic'>('openai_compatible')
  const [preset, setPreset] = useState('standard_v1')
  const [paramDraft, setParamDraft] = useState<ParamDraft>(() => draftFromPreset(undefined))
  const [paramsDirty, setParamsDirty] = useState(false)
  const [showParamEditor, setShowParamEditor] = useState(false)
  const [sampleCount, setSampleCount] = useState(10)
  const [distanceType, setDistanceType] = useState<DistanceType>('total_variation')
  const [selectedProbes, setSelectedProbes] = useState<string[]>([
    'favorite_number',
    'project_success_score',
    'outdoor_trip_choice',
    'model_identity',
  ])

  // Offline mode state
  const [offlineLabel, setOfflineLabel] = useState('离线待测样本')
  const [offlineInputs, setOfflineInputs] = useState<Record<string, string>>({
    favorite_number: '',
    project_success_score: '',
    outdoor_trip_choice: '',
    model_identity: '',
  })

  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const currentPresetMeta = useMemo(
    () => presets.find((item) => item.name === preset),
    [presets, preset],
  )
  const currentRelayMeta = useMemo(
    () => relayPresets.find((item) => item.id === selectedRelayId),
    [relayPresets, selectedRelayId],
  )

  // Sync param draft when preset metadata first loads or when preset changes cleanly.
  useEffect(() => {
    if (currentPresetMeta && !paramsDirty) {
      setParamDraft(draftFromPreset(currentPresetMeta))
    }
  }, [currentPresetMeta, paramsDirty])

  const totalSelectedCount = selectedProbes.length + selectedCustomProbeIds.length

  const handleSelectRelayPreset = (relay: RelayPresetMeta) => {
    setSelectedRelayId(relay.id)
    if (relay.base_url) {
      setBaseUrl(relay.base_url)
    }
    setProvider(relay.provider)
    const targetPreset = presets.find((item) => item.name === relay.recommended_preset)
    if (targetPreset) {
      setPreset(targetPreset.name)
      setParamDraft(draftFromPreset(targetPreset))
      setParamsDirty(false)
    } else if (relay.recommended_preset) {
      setPreset(relay.recommended_preset)
      setParamsDirty(false)
    }
  }

  const handleChangePreset = (nextPresetName: string) => {
    setPreset(nextPresetName)
    const found = presets.find((item) => item.name === nextPresetName)
    setParamDraft(draftFromPreset(found))
    setParamsDirty(false)
  }

  const updateDraftField = (field: keyof ParamDraft, value: string) => {
    setParamDraft((prev) => ({ ...prev, [field]: value }))
    setParamsDirty(true)
  }

  const handleResetParamsToPreset = () => {
    setParamDraft(draftFromPreset(currentPresetMeta))
    setParamsDirty(false)
  }

  const handleClearPenalties = () => {
    setParamDraft((prev) => ({
      ...prev,
      presence_penalty: '',
      frequency_penalty: '',
    }))
    setParamsDirty(true)
  }

  const handleClearExtraBody = () => {
    setParamDraft((prev) => ({
      ...prev,
      extra_body: '{}',
    }))
    setParamsDirty(true)
  }

  const toggleProbe = (probeId: string) => {
    setSelectedProbes((prev) => {
      if (prev.includes(probeId)) {
        if (prev.length + selectedCustomProbeIds.length <= 1) {
          return prev
        }
        return prev.filter((id) => id !== probeId)
      }
      return [...prev, probeId]
    })
  }

  const handleFillDemo = () => {
    setOfflineLabel('Demo 未知模型样本')
    setOfflineInputs(DEMO_OFFLINE_VALUES)
    setError(null)
  }

  const handleOnlineSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setError(null)
    if (totalSelectedCount === 0) {
      setError('请至少选择一个内置探针或自定义探针')
      return
    }

    let requestParamsOverride: Record<string, unknown> | undefined
    if (paramsDirty) {
      try {
        const extraBody = parseJsonObject(paramDraft.extra_body, 'extra_body')
        const extraHeaders = parseJsonObject(paramDraft.extra_headers, 'extra_headers')
        const timeoutVal = parseOptionalNumber(paramDraft.timeout, 'timeout')
        requestParamsOverride = {
          temperature: parseOptionalNumber(paramDraft.temperature, 'temperature'),
          top_p: parseOptionalNumber(paramDraft.top_p, 'top_p'),
          max_tokens: parseOptionalNumber(paramDraft.max_tokens, 'max_tokens', true),
          top_k: parseOptionalNumber(paramDraft.top_k, 'top_k', true),
          presence_penalty: parseOptionalNumber(
            paramDraft.presence_penalty,
            'presence_penalty',
          ),
          frequency_penalty: parseOptionalNumber(
            paramDraft.frequency_penalty,
            'frequency_penalty',
          ),
          ...(timeoutVal !== null ? { timeout: timeoutVal } : {}),
          extra_body: extraBody,
          extra_headers: extraHeaders,
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : '请求参数格式有误')
        return
      }
    }

    setSubmitting(true)
    try {
      const job = await api.createOnlineIdentification({
        base_url: baseUrl.trim(),
        endpoint: endpointOverride.trim() || null,
        api_key: apiKey.trim(),
        model: model.trim(),
        provider,
        request_param_preset: preset,
        request_params: requestParamsOverride ?? null,
        sample_count: sampleCount,
        distance_type: distanceType,
        softmax_temperature: 0.1,
        prompt_ids: selectedProbes,
        custom_probe_ids: selectedCustomProbeIds,
      })
      onJobCreated(job)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : '提交检测任务失败，请稍后重试')
    } finally {
      setSubmitting(false)
    }
  }

  const handleOfflineSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setError(null)

    const observed = Object.entries(offlineInputs)
      .map(([prompt_id, raw]) => ({
        prompt_id,
        params_hash: '',
        values: raw
          .split(/[\s,，;；\n]+/)
          .map((item) => item.trim())
          .filter(Boolean),
      }))
      .filter((item) => item.values.length > 0)

    if (observed.length === 0) {
      setError('请至少为一个探针填写观测输出值，或点击右上角“填入示例样本”')
      return
    }

    setSubmitting(true)
    try {
      const job = await api.createOfflineIdentification({
        label: offlineLabel.trim() || '离线待测样本',
        distance_type: distanceType,
        softmax_temperature: 0.1,
        observed_distributions: observed,
      })
      onJobCreated(job)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : '离线预测失败')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#0c1322]/90 backdrop-blur-xl p-6 shadow-xl shadow-black/30">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div>
          <h2 className="text-lg font-semibold text-white flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-cyan-400" />
            新建模型行为指纹检测
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            支持任意官方或小众中转站的 Base URL、协议与模型级参数微调，自动完成行为指纹采样与概率匹配
          </p>
        </div>

        <div className="inline-flex rounded-xl bg-slate-900/90 p-1 border border-slate-800 text-xs">
          <button
            type="button"
            onClick={() => {
              setTab('online')
              setError(null)
            }}
            className={`px-3 py-1.5 rounded-lg font-medium transition-all cursor-pointer ${
              tab === 'online'
                ? 'bg-blue-500/20 text-cyan-300 border border-blue-500/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            在线 API 检测
          </button>
          <button
            type="button"
            onClick={() => {
              setTab('offline')
              setError(null)
            }}
            className={`px-3 py-1.5 rounded-lg font-medium transition-all cursor-pointer ${
              tab === 'offline'
                ? 'bg-blue-500/20 text-cyan-300 border border-blue-500/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            离线分布体验
          </button>
        </div>
      </div>

      {error && (
        <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {tab === 'online' ? (
        <form onSubmit={handleOnlineSubmit} className="space-y-5">
          {/* Step 1: Endpoint / Relay Preset + Base URL + Protocol */}
          <div className="rounded-xl border border-slate-800/90 bg-slate-950/40 p-4 space-y-4">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <label className="text-xs font-semibold text-slate-200">
                  平台 / 中转站快捷预设（可选，小众平台直接下方手填即可）
                </label>
                {currentRelayMeta?.note && (
                  <span className="text-[11px] text-slate-400">{currentRelayMeta.note}</span>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {relayPresets.map((relay) => {
                  const active = selectedRelayId === relay.id
                  return (
                    <button
                      key={relay.id}
                      type="button"
                      onClick={() => handleSelectRelayPreset(relay)}
                      className={`rounded-lg border px-2.5 py-1 text-xs transition-all cursor-pointer ${
                        active
                          ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-200 font-medium'
                          : 'border-slate-800 bg-slate-900/80 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      {relay.name}
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
              <div className="md:col-span-8">
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  接口地址 (Base URL) <span className="text-rose-400">*</span>
                </label>
                <div className="relative">
                  <Server className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="url"
                    required
                    value={baseUrl}
                    onChange={(e) => {
                      setBaseUrl(e.target.value)
                      setSelectedRelayId('custom')
                    }}
                    placeholder="填写任意中转站或官方 Base URL，如 https://your-relay.com/v1"
                    className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                  />
                </div>
              </div>

              <div className="md:col-span-4">
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  接口协议 (Protocol) <span className="text-rose-400">*</span>
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {(
                    [
                      { id: 'openai_compatible', label: 'OpenAI 兼容' },
                      { id: 'anthropic', label: 'Anthropic' },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setProvider(item.id)}
                      className={`rounded-xl border py-2.5 px-2 text-xs font-medium transition-all cursor-pointer ${
                        provider === item.id
                          ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-200'
                          : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  API Key / Token <span className="text-rose-400">*</span>
                </label>
                <div className="relative">
                  <KeyRound className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                  <input
                    type={showKey ? 'text' : 'password'}
                    required
                    autoComplete="off"
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="sk-..."
                    className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 pl-10 pr-10 py-2.5 text-sm font-mono text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                  />
                  <button
                    type="button"
                    onClick={() => setShowKey((prev) => !prev)}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200 cursor-pointer"
                    aria-label={showKey ? '隐藏密钥' : '显示密钥'}
                  >
                    {showKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
                <p className="mt-1.5 flex items-center gap-1.5 text-[11px] text-emerald-400/90">
                  <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
                  密钥仅在本次采样期间驻留内存，绝不写入数据库或日志
                </p>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  待测模型名称 (Model) <span className="text-rose-400">*</span>
                </label>
                <input
                  type="text"
                  required
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="例如 claude-opus-4-8 / deepseek-chat / gpt-4o"
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm font-mono text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                />
                <p className="mt-1.5 text-[11px] text-slate-500">
                  填写目标网关接收的 model 参数（不代表真实底层模型）
                </p>
              </div>
            </div>
          </div>

          {/* Step 2: Model-Specific Request Params (Preset + Fine-Grained Overrides) */}
          <div className="rounded-xl border border-slate-800/90 bg-slate-950/40 p-4 space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  请求参数预设（按模型兼容范围选择）
                </label>
                <select
                  value={preset}
                  onChange={(e) => handleChangePreset(e.target.value)}
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3 py-2 text-sm font-mono text-white focus:border-cyan-500 focus:outline-none"
                >
                  {(presets.length > 0
                    ? presets
                    : [
                        { name: 'standard_v1', title: 'standard_v1' },
                        { name: 'openrouter_v1', title: 'openrouter_v1' },
                        { name: 'kimi_v1', title: 'kimi_v1' },
                        { name: 'low_variance_v1', title: 'low_variance_v1' },
                      ]
                  ).map((item) => (
                    <option key={item.name} value={item.name}>
                      {item.title || item.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  每探针采样次数：
                  <span className="text-cyan-400 font-semibold ml-1">{sampleCount} 次</span>
                </label>
                <input
                  type="range"
                  min={5}
                  max={50}
                  step={1}
                  value={sampleCount}
                  onChange={(e) => setSampleCount(Number(e.target.value))}
                  className="w-full accent-cyan-400 cursor-pointer"
                />
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>5 (快)</span>
                  <span>共 {sampleCount * totalSelectedCount} 次请求</span>
                  <span>50 (稳)</span>
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  主排序距离度量
                </label>
                <select
                  value={distanceType}
                  onChange={(e) => setDistanceType(e.target.value as DistanceType)}
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
                >
                  <option value="total_variation">TVD (总变差距离 · 稳健直观)</option>
                  <option value="jensen_shannon">JSD (信息散度 · 敏感度高)</option>
                </select>
              </div>
            </div>

            {currentPresetMeta?.description && (
              <p className="text-[11px] text-slate-400">{currentPresetMeta.description}</p>
            )}

            <div className="pt-1 flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setShowParamEditor((prev) => !prev)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-cyan-300 hover:text-cyan-200 transition-colors cursor-pointer"
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
                针对当前模型微调请求参数（temperature / top_p / max_tokens / extra_body 等）
                {showParamEditor ? (
                  <ChevronUp className="w-4 h-4" />
                ) : (
                  <ChevronDown className="w-4 h-4" />
                )}
              </button>

              {paramsDirty && (
                <div className="flex items-center gap-2">
                  <span className="rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-300">
                    已按模型微调参数
                  </span>
                  <button
                    type="button"
                    onClick={handleResetParamsToPreset}
                    className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-white cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" />
                    恢复预设默认
                  </button>
                </div>
              )}
            </div>

            {showParamEditor && (
              <div className="mt-2 rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-[11px] text-slate-400">
                    不同模型的参数支持范围各异：<strong className="text-slate-200">留空表示不发送该参数</strong>
                    （例如部分模型不支持 penalty 或 reasoning 字段，清空即可避免 400 报错）。
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={handleClearPenalties}
                      className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 cursor-pointer"
                    >
                      清空 Penalty
                    </button>
                    <button
                      type="button"
                      onClick={handleClearExtraBody}
                      className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 cursor-pointer"
                    >
                      清空 extra_body
                    </button>
                    <button
                      type="button"
                      onClick={handleResetParamsToPreset}
                      className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 cursor-pointer"
                    >
                      恢复预设默认
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      temperature <span className="text-slate-500">(0~2)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.temperature}
                      onChange={(e) => updateDraftField('temperature', e.target.value)}
                      placeholder="留空省略"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      top_p <span className="text-slate-500">(0~1)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.top_p}
                      onChange={(e) => updateDraftField('top_p', e.target.value)}
                      placeholder="留空省略"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      max_tokens <span className="text-slate-500">(&gt;0)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.max_tokens}
                      onChange={(e) => updateDraftField('max_tokens', e.target.value)}
                      placeholder="留空省略"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      top_k <span className="text-slate-500">(&gt;=0)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.top_k}
                      onChange={(e) => updateDraftField('top_k', e.target.value)}
                      placeholder="留空省略"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      presence_penalty <span className="text-slate-500">(-2~2)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.presence_penalty}
                      onChange={(e) => updateDraftField('presence_penalty', e.target.value)}
                      placeholder="留空省略"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      frequency_penalty <span className="text-slate-500">(-2~2)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.frequency_penalty}
                      onChange={(e) => updateDraftField('frequency_penalty', e.target.value)}
                      placeholder="留空省略"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      timeout <span className="text-slate-500">(秒)</span>
                    </label>
                    <input
                      type="text"
                      value={paramDraft.timeout}
                      onChange={(e) => updateDraftField('timeout', e.target.value)}
                      placeholder="120"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      非标准 Endpoint <span className="text-slate-500">(可选)</span>
                    </label>
                    <input
                      type="url"
                      value={endpointOverride}
                      onChange={(e) => setEndpointOverride(e.target.value)}
                      placeholder="留空走 Base URL"
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs font-mono text-white placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      extra_body (JSON 对象，如 reasoning / seed 等私有字段)
                    </label>
                    <textarea
                      rows={3}
                      value={paramDraft.extra_body}
                      onChange={(e) => updateDraftField('extra_body', e.target.value)}
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs font-mono text-slate-200 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">
                      extra_headers (JSON 对象，如关闭缓存请求头)
                    </label>
                    <textarea
                      rows={3}
                      value={paramDraft.extra_headers}
                      onChange={(e) => updateDraftField('extra_headers', e.target.value)}
                      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-2 text-xs font-mono text-slate-200 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Step 3: Built-in & Custom Probe Selector */}
          <div className="rounded-xl border border-slate-800/90 bg-slate-950/40 p-4 space-y-4">
            {/* Built-in probes */}
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-white">内置参考探针</span>
                  <span className="rounded-md bg-cyan-500/10 border border-cyan-500/30 px-2 py-0.5 text-[10px] text-cyan-300">
                    用于计算底层模型归属概率
                  </span>
                </div>
                <span className="text-[11px] text-slate-400">
                  已选 {selectedProbes.length}/{probes.length}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {probes.map((probe) => {
                  const active = selectedProbes.includes(probe.id)
                  return (
                    <button
                      key={probe.id}
                      type="button"
                      onClick={() => toggleProbe(probe.id)}
                      className={`text-left rounded-xl border px-3 py-2.5 transition-all cursor-pointer ${
                        active
                          ? 'border-cyan-500/50 bg-cyan-500/10'
                          : 'border-slate-800 bg-slate-900/50 opacity-60 hover:opacity-100'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-white flex items-center gap-1.5">
                          <span
                            className={`inline-flex h-4 w-4 items-center justify-center rounded border ${
                              active
                                ? 'border-cyan-400 bg-cyan-400 text-slate-950'
                                : 'border-slate-600'
                            }`}
                          >
                            {active && <Check className="w-3 h-3 stroke-[3]" />}
                          </span>
                          {probe.title}
                        </span>
                        <span className="text-[10px] font-mono text-cyan-300">{probe.id}</span>
                      </div>
                      <p className="text-[11px] text-slate-400 mt-1 leading-relaxed line-clamp-2">
                        {probe.description}
                      </p>
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Custom probes */}
            <div className="pt-3 border-t border-slate-800/80">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-white">我的自定义探针</span>
                  <span className="rounded-md bg-violet-500/10 border border-violet-500/30 px-2 py-0.5 text-[10px] text-violet-300">
                    扩展行为分布观测与稳定性检验
                  </span>
                </div>
                <button
                  type="button"
                  onClick={onOpenCreateProbe}
                  className="inline-flex items-center gap-1 rounded-lg border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-xs font-medium text-violet-200 hover:bg-violet-500/25 transition-colors cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  新建自定义探针
                </button>
              </div>

              {customProbes.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/30 px-4 py-4 flex flex-wrap items-center justify-between gap-3">
                  <p className="text-xs text-slate-400">
                    还没有自定义探针。你可以自定义任意 Prompt 与提取规则（枚举类别、首个数字、正则、长度分桶），随检测一起采样。
                  </p>
                  <button
                    type="button"
                    onClick={onOpenCreateProbe}
                    className="text-xs font-medium text-violet-300 hover:text-violet-200 cursor-pointer"
                  >
                    立即创建 →
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {customProbes.map((probe) => {
                    const active = selectedCustomProbeIds.includes(probe.id)
                    return (
                      <div
                        key={probe.id}
                        onClick={() => onToggleCustomProbe(probe.id)}
                        className={`group rounded-xl border px-3 py-2.5 transition-all cursor-pointer ${
                          active
                            ? 'border-violet-500/60 bg-violet-500/15'
                            : 'border-slate-800 bg-slate-900/50 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span
                              className={`inline-flex h-4 w-4 shrink-0 items-center justify-center rounded border ${
                                active
                                  ? 'border-violet-400 bg-violet-400 text-slate-950'
                                  : 'border-slate-600'
                              }`}
                            >
                              {active && <Check className="w-3 h-3 stroke-[3]" />}
                            </span>
                            <span className="text-xs font-semibold text-white truncate">
                              {probe.title}
                            </span>
                          </div>

                          <div className="flex items-center gap-1 shrink-0">
                            <span className="rounded bg-slate-950/80 border border-slate-800 px-1.5 py-0.5 text-[10px] text-violet-300">
                              {EXTRACTION_MODE_LABELS[probe.extraction_mode] ??
                                probe.extraction_mode}
                            </span>
                            <button
                              type="button"
                              title="编辑探针"
                              onClick={(e) => {
                                e.stopPropagation()
                                onOpenEditProbe(probe)
                              }}
                              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white cursor-pointer"
                            >
                              <Pencil className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              title="删除探针"
                              onClick={(e) => {
                                e.stopPropagation()
                                onDeleteCustomProbe(probe.id)
                              }}
                              className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300 cursor-pointer"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </div>

                        <p className="text-[11px] text-slate-400 mt-1 leading-relaxed line-clamp-2">
                          {probe.description || probe.prompt}
                        </p>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <span className="text-xs text-slate-500">
              {selectedProbes.length > 0 ? (
                <>
                  将同时输出 <strong className="text-slate-300">TVD</strong> 与{' '}
                  <strong className="text-slate-300">JSD</strong> 双指标概率排序
                  {selectedCustomProbeIds.length > 0 && (
                    <>
                      {' '}
                      + <strong className="text-violet-300">{selectedCustomProbeIds.length}</strong>{' '}
                      个自定义探针分布
                    </>
                  )}
                </>
              ) : (
                <>
                  当前仅勾选了{' '}
                  <strong className="text-violet-300">{selectedCustomProbeIds.length}</strong>{' '}
                  个自定义探针，将输出行为分布与稳定性检验（不做参考库模型排行）
                </>
              )}
            </span>
            <button
              type="submit"
              disabled={submitting || busy || totalSelectedCount === 0}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-500 to-violet-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-blue-500/25 hover:brightness-110 disabled:opacity-50 transition-all cursor-pointer"
            >
              <Play className="w-4 h-4 fill-current" />
              {submitting ? '正在提交...' : busy ? '当前有任务运行中...' : '开始行为指纹检测'}
            </button>
          </div>
        </form>
      ) : (
        <form onSubmit={handleOfflineSubmit} className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-slate-900/40 px-4 py-3">
            <p className="text-xs text-slate-300">
              无需 API Key，可直接粘贴已采集的各探针输出值（逗号或空格分隔）体验离线模型匹配。
            </p>
            <button
              type="button"
              onClick={handleFillDemo}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20 transition-colors cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              填入示例样本
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">样本名称</label>
              <input
                type="text"
                value={offlineLabel}
                onChange={(e) => setOfflineLabel(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                主排序距离度量
              </label>
              <select
                value={distanceType}
                onChange={(e) => setDistanceType(e.target.value as DistanceType)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              >
                <option value="total_variation">TVD (总变差距离)</option>
                <option value="jensen_shannon">JSD (Jensen-Shannon 距离)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {probes.map((probe) => (
              <div
                key={probe.id}
                className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3"
              >
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-medium text-slate-200">{probe.title}</label>
                  <span className="text-[10px] font-mono text-slate-500">{probe.id}</span>
                </div>
                <textarea
                  rows={2}
                  value={offlineInputs[probe.id] || ''}
                  onChange={(e) =>
                    setOfflineInputs((prev) => ({ ...prev, [probe.id]: e.target.value }))
                  }
                  placeholder={`用逗号分隔，例如 ${DEMO_OFFLINE_VALUES[probe.id] ?? ''}`}
                  className="w-full rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2 text-xs font-mono text-slate-200 placeholder-slate-600 focus:border-cyan-500 focus:outline-none"
                />
              </div>
            ))}
          </div>

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-500 to-violet-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-blue-500/25 hover:brightness-110 disabled:opacity-50 transition-all cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              {submitting ? '正在计算...' : '立即离线匹配预测'}
            </button>
          </div>
        </form>
      )}
    </div>
  )
}
