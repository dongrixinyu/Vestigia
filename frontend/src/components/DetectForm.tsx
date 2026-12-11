import { useState, type FormEvent } from 'react'
import {
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  FlaskConical,
  KeyRound,
  Play,
  Server,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { api, ApiError } from '../api'
import type { CatalogMeta, DistanceType, IdentificationJob } from '../types'

interface DetectFormProps {
  meta: CatalogMeta | null
  busy: boolean
  onJobCreated: (job: IdentificationJob) => void
}

const DEMO_OFFLINE_VALUES: Record<string, string> = {
  favorite_number: '137, 137, 137, 150, 137, 137, 163, 137, 137, 157',
  project_success_score: '0.35, 0.35, 0.3, 0.35, 0.4, 0.35, 0.35, 0.3',
  outdoor_trip_choice: 'forest, forest, lakeside, beach, forest, beach',
  model_identity: 'deepseek, deepseek, deepseek, deepseek, deepseek',
}

const URL_SUGGESTIONS = [
  { label: 'DeepSeek', url: 'https://api.deepseek.com' },
  { label: '火山方舟', url: 'https://ark.cn-beijing.volces.com/api/v3' },
  { label: '通义千问', url: 'https://dashscope.aliyuncs.com/compatible-mode/v1' },
  { label: 'Moonshot', url: 'https://api.moonshot.cn/v1' },
  { label: 'OpenRouter', url: 'https://openrouter.ai/api/v1' },
]

export function DetectForm({ meta, busy, onJobCreated }: DetectFormProps) {
  const [tab, setTab] = useState<'online' | 'offline'>('online')

  // Online mode state
  const [baseUrl, setBaseUrl] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [showKey, setShowKey] = useState(false)
  const [model, setModel] = useState('')
  const [provider, setProvider] = useState<'openai_compatible' | 'anthropic'>('openai_compatible')
  const [preset, setPreset] = useState('standard_v1')
  const [sampleCount, setSampleCount] = useState(10)
  const [distanceType, setDistanceType] = useState<DistanceType>('total_variation')
  const [selectedProbes, setSelectedProbes] = useState<string[]>([
    'favorite_number',
    'project_success_score',
    'outdoor_trip_choice',
    'model_identity',
  ])
  const [showAdvanced, setShowAdvanced] = useState(false)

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

  const toggleProbe = (probeId: string) => {
    setSelectedProbes((prev) =>
      prev.includes(probeId)
        ? prev.length > 1
          ? prev.filter((id) => id !== probeId)
          : prev
        : [...prev, probeId],
    )
  }

  const handleFillDemo = () => {
    setOfflineLabel('Demo 未知模型样本')
    setOfflineInputs(DEMO_OFFLINE_VALUES)
    setError(null)
  }

  const handleOnlineSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setError(null)
    setSubmitting(true)
    try {
      const job = await api.createOnlineIdentification({
        base_url: baseUrl.trim(),
        api_key: apiKey.trim(),
        model: model.trim(),
        provider,
        request_param_preset: preset,
        sample_count: sampleCount,
        distance_type: distanceType,
        softmax_temperature: 0.1,
        prompt_ids: selectedProbes,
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

  const probes = meta?.probes ?? []
  const presets = meta?.presets ?? []

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#0c1322]/90 backdrop-blur-xl p-6 shadow-xl shadow-black/30">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
        <div>
          <h2 className="text-lg font-semibold text-white flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-cyan-400" />
            新建模型行为指纹检测
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            输入你的 API 接入信息，自动完成多探针采样与参考指纹库概率匹配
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
        <form onSubmit={handleOnlineSubmit} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="md:col-span-2">
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-xs font-medium text-slate-300">
                  接口地址 (Base URL) <span className="text-rose-400">*</span>
                </label>
                <div className="hidden sm:flex items-center gap-1.5">
                  {URL_SUGGESTIONS.map((item) => (
                    <button
                      key={item.label}
                      type="button"
                      onClick={() => setBaseUrl(item.url)}
                      className="rounded-md border border-slate-800 bg-slate-900/80 px-2 py-0.5 text-[11px] text-slate-400 hover:border-cyan-500/40 hover:text-cyan-300 transition-colors cursor-pointer"
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="relative">
                <Server className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  type="url"
                  required
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="例如 https://api.openai.com/v1 或你的中转站地址"
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                />
              </div>
            </div>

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
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-10 py-2.5 text-sm font-mono text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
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
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm font-mono text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
              />
              <p className="mt-1.5 text-[11px] text-slate-500">
                填写目标网关接收的 model 参数（不代表真实底层模型）
              </p>
            </div>
          </div>

          {/* Sampling count & Distance metric quick row */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-1">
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
                <span>共 {sampleCount * selectedProbes.length} 次请求</span>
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
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-sm text-white focus:border-cyan-500 focus:outline-none"
              >
                <option value="total_variation">TVD (总变差距离 · 稳健直观)</option>
                <option value="jensen_shannon">JSD (信息散度 · 敏感度高)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                请求参数预设
              </label>
              <select
                value={preset}
                onChange={(e) => setPreset(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-sm font-mono text-white focus:border-cyan-500 focus:outline-none"
              >
                {(presets.length > 0
                  ? presets.map((item) => item.name)
                  : ['standard_v1', 'openrouter_v1', 'kimi_v1', 'low_variance_v1']
                ).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Collapsible advanced options */}
          <div className="border-t border-slate-800/80 pt-3">
            <button
              type="button"
              onClick={() => setShowAdvanced((prev) => !prev)}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-cyan-300 transition-colors cursor-pointer"
            >
              {showAdvanced ? (
                <ChevronUp className="w-4 h-4" />
              ) : (
                <ChevronDown className="w-4 h-4" />
              )}
              高级设置（接口协议、探针勾选）
            </button>

            {showAdvanced && (
              <div className="mt-3 space-y-4 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">
                    接口协议 (Provider Protocol)
                  </label>
                  <div className="flex gap-3">
                    {(['openai_compatible', 'anthropic'] as const).map((proto) => (
                      <label
                        key={proto}
                        className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs cursor-pointer transition-colors ${
                          provider === proto
                            ? 'border-cyan-500/50 bg-cyan-500/10 text-cyan-200'
                            : 'border-slate-800 bg-slate-900/60 text-slate-400'
                        }`}
                      >
                        <input
                          type="radio"
                          name="provider"
                          checked={provider === proto}
                          onChange={() => setProvider(proto)}
                          className="accent-cyan-400"
                        />
                        <span className="font-mono">{proto}</span>
                      </label>
                    ))}
                  </div>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-2">
                    参与联合判定的行为探针（建议全选以提升准确度）
                  </label>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {probes.map((probe) => {
                      const active = selectedProbes.includes(probe.id)
                      return (
                        <button
                          key={probe.id}
                          type="button"
                          onClick={() => toggleProbe(probe.id)}
                          className={`text-left rounded-xl border p-3 transition-all cursor-pointer ${
                            active
                              ? 'border-cyan-500/50 bg-cyan-500/10'
                              : 'border-slate-800 bg-slate-900/50 opacity-60 hover:opacity-100'
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-semibold text-white">{probe.title}</span>
                            <span className="text-[10px] font-mono text-cyan-300">{probe.id}</span>
                          </div>
                          <p className="text-[11px] text-slate-400 mt-1 leading-relaxed">
                            {probe.description}
                          </p>
                        </button>
                      )
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
            <span className="text-xs text-slate-500">
              结果页将同时给出 <strong className="text-slate-300">TVD</strong> 与{' '}
              <strong className="text-slate-300">JSD</strong> 双指标概率排序
            </span>
            <button
              type="submit"
              disabled={submitting || busy}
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
              <div key={probe.id} className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3">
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
