import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  Award,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Download,
  ExternalLink,
  FileCode2,
  Fingerprint,
  Info,
  Loader2,
} from 'lucide-react'
import { api, ApiError } from '../api'
import type { CatalogMeta, DistanceType, IdentificationJob } from '../types'

interface ResultPanelProps {
  job: IdentificationJob | null
  meta: CatalogMeta | null
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(2)}%`
}

export function ResultPanel({ job, meta }: ResultPanelProps) {
  const [activeMetric, setActiveMetric] = useState<DistanceType>('total_variation')
  const [expandedModel, setExpandedModel] = useState<string | null>(null)
  const [exporting, setExporting] = useState<'preview' | 'download' | null>(null)
  const [exportError, setExportError] = useState<string | null>(null)

  useEffect(() => {
    if (job?.result?.primary_distance_type) {
      setActiveMetric(job.result.primary_distance_type)
    } else if (job?.distance_type) {
      setActiveMetric(job.distance_type)
    }
    setExpandedModel(null)
    setExportError(null)
  }, [job?.id, job?.result?.primary_distance_type, job?.distance_type])

  const handleReportAction = async (mode: 'preview' | 'download') => {
    if (!job) return
    setExportError(null)
    setExporting(mode)
    try {
      const htmlContent = await api.getIdentificationHtmlReport(job.id)
      const blob = new Blob([htmlContent], { type: 'text/html;charset=utf-8' })
      const url = URL.createObjectURL(blob)
      if (mode === 'preview') {
        window.open(url, '_blank', 'noopener,noreferrer')
        window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
      } else {
        const safeModel =
          job.model_name.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._]+|[._]+$/g, '') ||
          'model'
        const link = document.createElement('a')
        link.href = url
        link.download = `vestigia-report-${safeModel}-${job.id.slice(0, 8)}.html`
        document.body.appendChild(link)
        link.click()
        link.remove()
        window.setTimeout(() => URL.revokeObjectURL(url), 5_000)
      }
    } catch (err) {
      setExportError(err instanceof ApiError ? err.message : '导出 HTML 报告失败')
    } finally {
      setExporting(null)
    }
  }

  const probeTitleMap = new Map(
    (meta?.probes ?? []).map((probe) => [probe.id, probe.title]),
  )

  if (!job) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-800 bg-[#0a0f1a]/60 p-10 text-center">
        <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/80 text-cyan-400">
          <Fingerprint className="w-7 h-7" />
        </div>
        <h3 className="text-base font-semibold text-white mb-1.5">等待启动行为指纹检测</h3>
        <p className="text-xs text-slate-400 max-w-md mx-auto leading-relaxed">
          在上方输入待测模型的 Base URL、API Key 与 Model 名称，或切换到“离线分布体验”一键试用，
          检测完成后将在此展示最可能归属的模型与各候选概率分布。
        </p>
      </div>
    )
  }

  // Running / Queued view
  if (job.status === 'queued' || job.status === 'running') {
    const progressPct =
      job.progress_total > 0
        ? Math.min(100, Math.round((job.progress_current / job.progress_total) * 100))
        : 10

    const runningSteps: { key: string; title: string; subtitle: string; isCustom: boolean }[] = [
      ...job.prompt_ids.map((promptId) => ({
        key: promptId,
        title: probeTitleMap.get(promptId) ?? promptId,
        subtitle: promptId,
        isCustom: false,
      })),
      ...(job.custom_probes ?? []).map((probe) => ({
        key: probe.probe_key,
        title: probe.title,
        subtitle: `自定义 · ${probe.extraction_mode}`,
        isCustom: true,
      })),
    ]

    return (
      <div className="rounded-2xl border border-cyan-500/30 bg-[#0c1322]/95 p-6 shadow-xl shadow-cyan-950/20">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/15 border border-cyan-500/30 text-cyan-300">
              <Loader2 className="w-5 h-5 animate-spin" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-white">
                正在检测 <span className="font-mono text-cyan-300">{job.model_name}</span>
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">{job.current_stage}</p>
            </div>
          </div>
          <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-mono text-cyan-300">
            {progressPct}%
          </span>
        </div>

        <div className="h-2.5 w-full rounded-full bg-slate-900 overflow-hidden mb-5 border border-slate-800">
          <div
            className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-blue-500 to-violet-500 transition-all duration-500"
            style={{ width: `${Math.max(progressPct, 6)}%` }}
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {runningSteps.map((step, index) => {
            const done = Boolean(job.probe_distributions[step.key])
            const running = !done && index === job.progress_current
            return (
              <div
                key={step.key}
                className={`rounded-xl border p-3.5 transition-all ${
                  done
                    ? 'border-emerald-500/40 bg-emerald-500/10'
                    : running
                      ? step.isCustom
                        ? 'border-violet-500/50 bg-violet-500/10'
                        : 'border-cyan-500/50 bg-cyan-500/10'
                      : 'border-slate-800 bg-slate-900/50 opacity-70'
                }`}
              >
                <div className="flex items-center justify-between mb-1 gap-1">
                  <span className="text-xs font-semibold text-white truncate">{step.title}</span>
                  {done ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  ) : running ? (
                    <Loader2 className="w-4 h-4 text-cyan-400 animate-spin shrink-0" />
                  ) : (
                    <Clock className="w-4 h-4 text-slate-500 shrink-0" />
                  )}
                </div>
                <div className="text-[11px] font-mono text-slate-400 truncate">{step.subtitle}</div>
                {done && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {Object.entries(job.probe_distributions[step.key].distribution)
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 3)
                      .map(([val, prob]) => (
                        <span
                          key={val}
                          className="rounded bg-slate-950/80 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300"
                        >
                          {val}: {Math.round(prob * 100)}%
                        </span>
                      ))}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </div>
    )
  }

  // Failed view
  if (job.status === 'failed') {
    return (
      <div className="rounded-2xl border border-rose-500/40 bg-rose-950/20 p-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-6 h-6 text-rose-400 shrink-0 mt-0.5" />
          <div>
            <h3 className="text-base font-semibold text-rose-200">
              检测任务失败（{job.model_name}）
            </h3>
            <p className="mt-1.5 text-xs font-mono text-rose-300/90 whitespace-pre-wrap break-all">
              {job.error_message || '未知错误'}
            </p>
            <p className="mt-3 text-xs text-slate-400">
              常见原因：API Key 无效、Base URL 或 Model 名称填写有误、请求参数预设不被该网关支持（如不支持{' '}
              <code className="text-slate-200">reasoning</code> 字段可尝试切换为{' '}
              <code className="text-cyan-300">openrouter_v1</code> 预设）。
            </p>
          </div>
        </div>
      </div>
    )
  }

  // Completed view
  const activePrediction = job.result?.predictions?.[activeMetric]
  const matches = activePrediction?.matches ?? []
  const topMatch = matches[0] ?? null
  const secondMatch = matches[1] ?? null

  return (
    <div className="space-y-6">
      {/* Report export action bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/90 bg-[#0c1322]/90 px-5 py-3.5">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <FileCode2 className="w-4 h-4 text-cyan-400" />
          <span>
            独立 HTML 报告（包含完整 TVD/JSD 排行、探针分布与实验参数，支持离线打开与打印 PDF）
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={exporting !== null}
            onClick={() => handleReportAction('preview')}
            className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-50 transition-colors cursor-pointer"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            {exporting === 'preview' ? '生成中...' : '预览 HTML 报告'}
          </button>
          <button
            type="button"
            disabled={exporting !== null}
            onClick={() => handleReportAction('download')}
            className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500/90 via-blue-500/90 to-violet-500/90 px-3.5 py-1.5 text-xs font-semibold text-white hover:brightness-110 disabled:opacity-50 transition-all cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            {exporting === 'download' ? '导出中...' : '下载 HTML 报告'}
          </button>
        </div>
      </div>

      {exportError && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          {exportError}
        </div>
      )}

      {/* Top-1 highlight banner */}
      {topMatch && (
        <div className="relative overflow-hidden rounded-2xl border border-cyan-500/40 bg-gradient-to-br from-[#0e192f] via-[#0c1426] to-[#171230] p-6 shadow-2xl shadow-blue-950/40">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/40 bg-cyan-400/10 px-3 py-1 text-xs font-medium text-cyan-300 mb-3">
                <Award className="w-3.5 h-3.5" />
                最可能归属的底层模型（Top-1）
              </div>
              <div className="text-2xl sm:text-3xl font-bold font-mono text-white tracking-tight">
                {topMatch.model}
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400">
                <span>
                  待测声明名：<strong className="font-mono text-slate-200">{job.model_name}</strong>
                </span>
                <span>
                  协议/预设：
                  <strong className="font-mono text-slate-200">
                    {job.provider} · {job.request_param_preset}
                  </strong>
                </span>
                <span>
                  平均距离：<strong className="font-mono text-cyan-300">{topMatch.distance.toFixed(4)}</strong>
                </span>
                {secondMatch && (
                  <span>
                    领先第 2 名（<span className="font-mono text-slate-300">{secondMatch.model}</span>）：
                    <strong className="text-emerald-300 ml-0.5">
                      +{formatPercent(Math.max(0, topMatch.probability - secondMatch.probability))}
                    </strong>
                  </span>
                )}
              </div>
            </div>

            <div className="text-left sm:text-right">
              <div className="text-xs text-slate-400 mb-0.5">相对匹配概率</div>
              <div className="text-4xl sm:text-5xl font-extrabold tracking-tight bg-gradient-to-r from-cyan-300 via-blue-400 to-violet-400 bg-clip-text text-transparent">
                {formatPercent(topMatch.probability)}
              </div>
              <div className="mt-3 inline-flex rounded-xl bg-slate-950/80 p-1 border border-slate-800 text-xs">
                <button
                  type="button"
                  onClick={() => setActiveMetric('total_variation')}
                  className={`px-3 py-1 rounded-lg font-medium transition-all cursor-pointer ${
                    activeMetric === 'total_variation'
                      ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  TVD 视角
                </button>
                <button
                  type="button"
                  onClick={() => setActiveMetric('jensen_shannon')}
                  className={`px-3 py-1 rounded-lg font-medium transition-all cursor-pointer ${
                    activeMetric === 'jensen_shannon'
                      ? 'bg-violet-500/20 text-violet-300 border border-violet-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  JSD 视角
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Custom-only completion notice when no built-in probes were selected */}
      {!topMatch && (
        <div className="rounded-2xl border border-violet-500/40 bg-violet-950/20 p-5 flex items-start gap-3">
          <CheckCircle2 className="w-5 h-5 text-violet-300 shrink-0 mt-0.5" />
          <div>
            <h3 className="text-sm font-semibold text-white">
              自定义探针采样完成（<span className="font-mono text-violet-300">{job.model_name}</span>）
            </h3>
            <p className="text-xs text-slate-300 mt-1 leading-relaxed">
              本次检测仅运行了自定义探针，因此未计算与参考指纹库的模型归属概率排行；下方已为你展示各自定义探针的实测分布与重采样稳定性指标。若需判断最可能归属的参考模型，可在上方同时勾选内置参考探针。
            </p>
          </div>
        </div>
      )}

      {/* Candidate model probability ranking */}
      {matches.length > 0 && (
      <div className="rounded-2xl border border-slate-800/90 bg-[#0c1322]/90 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h3 className="text-base font-semibold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-blue-400" />
            候选参考模型概率排行
          </h3>
          <span className="text-xs text-slate-400 font-mono">
            metric={activeMetric} · T={activePrediction?.softmax_temperature ?? job.softmax_temperature}
          </span>
        </div>

        <div className="space-y-2.5">
          {matches.map((match) => {
            const isTop = match.rank === 1
            const isExpanded = expandedModel === match.model
            const widthPct = Math.max(match.probability * 100, 1.5)

            return (
              <div
                key={match.model}
                className={`rounded-xl border transition-all ${
                  isTop
                    ? 'border-cyan-500/40 bg-cyan-950/20'
                    : 'border-slate-800/80 bg-slate-900/40 hover:border-slate-700'
                }`}
              >
                <button
                  type="button"
                  onClick={() => setExpandedModel(isExpanded ? null : match.model)}
                  className="w-full p-3.5 text-left cursor-pointer"
                >
                  <div className="flex items-center justify-between gap-3 mb-2">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg text-xs font-bold ${
                          isTop
                            ? 'bg-gradient-to-br from-cyan-400 to-violet-500 text-slate-950'
                            : 'bg-slate-800 text-slate-300'
                        }`}
                      >
                        {match.rank}
                      </span>
                      <span className="font-mono text-sm font-semibold text-white truncate">
                        {match.model}
                      </span>
                    </div>

                    <div className="flex items-center gap-4 shrink-0">
                      <span className="text-xs font-mono text-slate-400">
                        距离 {match.distance.toFixed(4)}
                      </span>
                      <span
                        className={`text-sm font-bold font-mono w-16 text-right ${
                          isTop ? 'text-cyan-300' : 'text-slate-200'
                        }`}
                      >
                        {formatPercent(match.probability)}
                      </span>
                      {isExpanded ? (
                        <ChevronUp className="w-4 h-4 text-slate-400" />
                      ) : (
                        <ChevronDown className="w-4 h-4 text-slate-400" />
                      )}
                    </div>
                  </div>

                  <div className="h-2 w-full rounded-full bg-slate-950/90 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isTop
                          ? 'bg-gradient-to-r from-cyan-400 via-blue-500 to-violet-500'
                          : 'bg-slate-600/80'
                      }`}
                      style={{ width: `${Math.min(widthPct, 100)}%` }}
                    />
                  </div>
                </button>

                {isExpanded && (
                  <div className="px-4 pb-4 pt-1 border-t border-slate-800/70">
                    <div className="text-[11px] text-slate-400 mb-2">各探针距离明细：</div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {match.feature_matches.map((feat) => (
                        <div
                          key={feat.prompt_id}
                          className="rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 flex items-center justify-between gap-2 text-xs"
                        >
                          <div>
                            <div className="font-medium text-slate-200">
                              {probeTitleMap.get(feat.prompt_id) ?? feat.prompt_id}
                            </div>
                            <div className="text-[10px] font-mono text-slate-500">
                              hash: {feat.params_hash}
                            </div>
                          </div>
                          <span className="font-mono font-semibold text-cyan-300">
                            {feat.distance.toFixed(4)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )
          })}
        </div>

        <div className="mt-4 flex items-start gap-2 rounded-xl border border-slate-800/80 bg-slate-950/50 p-3 text-[11px] text-slate-400 leading-relaxed">
          <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
          <span>
            说明：此处概率为基于多探针平均距离经 Softmax 归一化得到的<strong>相对相似度分数</strong>
            （越接近 100% 表示相对其他参考模型越匹配）；建议同时对比 TVD 与 JSD 视角，若两者均指向同一模型，判断结论最稳健。
          </span>
        </div>
      </div>
      )}

      {/* Observed empirical probe distributions */}
      {Object.keys(job.probe_distributions).length > 0 && (
        <div className="rounded-2xl border border-slate-800/90 bg-[#0c1322]/90 p-6">
          <h3 className="text-base font-semibold text-white mb-4">
            本次待测模型的实测行为分布
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {Object.entries(job.probe_distributions).map(([promptId, record]) => {
              const entries = Object.entries(record.distribution).sort((a, b) => b[1] - a[1])
              const isCustom = Boolean(record.is_custom)
              const displayTitle = record.title || probeTitleMap.get(promptId) || promptId
              return (
                <div
                  key={promptId}
                  className={`rounded-xl border p-4 ${
                    isCustom
                      ? 'border-violet-500/35 bg-violet-950/15'
                      : 'border-slate-800/80 bg-slate-950/60'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-3">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-white truncate">
                          {displayTitle}
                        </span>
                        {isCustom && (
                          <span className="rounded bg-violet-500/20 border border-violet-500/40 px-1.5 py-0.5 text-[10px] font-medium text-violet-200 shrink-0">
                            自定义
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500">
                        {isCustom && record.extraction_mode
                          ? `${record.extraction_mode} · n=${record.sample_count}`
                          : `${promptId} · n=${record.sample_count}`}
                      </div>
                    </div>
                    {record.stability && (
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium border shrink-0 ${
                          record.stability.reliable
                            ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                            : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                        }`}
                      >
                        TVD P95: {record.stability.tv_p95.toFixed(3)}
                      </span>
                    )}
                  </div>

                  {isCustom && record.prompt && (
                    <p className="mb-3 rounded-lg bg-slate-950/70 border border-slate-800/80 px-2.5 py-1.5 text-[11px] text-slate-400 line-clamp-2">
                      Prompt：{record.prompt}
                    </p>
                  )}

                  <div className="space-y-2">
                    {entries.slice(0, 6).map(([value, prob]) => (
                      <div key={value}>
                        <div className="flex items-center justify-between text-xs mb-0.5">
                          <span className="font-mono text-slate-200 truncate max-w-[70%]">
                            {value}
                          </span>
                          <span className="font-mono text-slate-400">
                            {(prob * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full bg-slate-900 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              isCustom
                                ? 'bg-gradient-to-r from-violet-500 to-fuchsia-500'
                                : 'bg-gradient-to-r from-cyan-500 to-blue-500'
                            }`}
                            style={{ width: `${Math.max(prob * 100, 2)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                    {entries.length > 6 && (
                      <div className="text-[11px] text-slate-500 pt-1">
                        其余 {entries.length - 6} 个低频输出值已折叠
                      </div>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
