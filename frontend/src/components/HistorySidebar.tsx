import { CheckCircle2, Clock, History, Loader2, Trash2, XCircle } from 'lucide-react'
import type { IdentificationJob } from '../types'

interface HistorySidebarProps {
  jobs: IdentificationJob[]
  activeJobId: string | null
  onSelect: (job: IdentificationJob) => void
  onDelete: (jobId: string) => void
}

function formatShortTime(iso: string): string {
  try {
    const date = new Date(iso)
    return date.toLocaleString('zh-CN', {
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

export function HistorySidebar({
  jobs,
  activeJobId,
  onSelect,
  onDelete,
}: HistorySidebarProps) {
  return (
    <aside className="rounded-2xl border border-slate-800/90 bg-[#0c1322]/90 backdrop-blur-xl p-5 shadow-xl shadow-black/30 h-fit lg:sticky lg:top-24">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-sm font-semibold text-white flex items-center gap-2">
          <History className="w-4 h-4 text-violet-400" />
          检测历史记录
        </h2>
        <span className="rounded-md bg-slate-900 px-2 py-0.5 text-[11px] font-mono text-slate-400 border border-slate-800">
          {jobs.length}
        </span>
      </div>

      {jobs.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 py-8 px-4 text-center text-xs text-slate-500">
          暂无历史检测记录
        </div>
      ) : (
        <div className="space-y-2 max-h-[68vh] overflow-y-auto pr-1">
          {jobs.map((job) => {
            const active = job.id === activeJobId
            const top = job.result?.top_match

            return (
              <div
                key={job.id}
                onClick={() => onSelect(job)}
                className={`group rounded-xl border p-3 transition-all cursor-pointer ${
                  active
                    ? 'border-cyan-500/50 bg-cyan-500/10'
                    : 'border-slate-800/80 bg-slate-950/50 hover:border-slate-700'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      {job.status === 'completed' ? (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                      ) : job.status === 'failed' ? (
                        <XCircle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                      ) : job.status === 'running' ? (
                        <Loader2 className="w-3.5 h-3.5 text-cyan-400 animate-spin shrink-0" />
                      ) : (
                        <Clock className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      )}
                      <span className="text-xs font-mono font-semibold text-white truncate">
                        {job.model_name}
                      </span>
                    </div>

                    {top ? (
                      <div className="mt-1.5 text-[11px] text-slate-300 flex items-center gap-1.5">
                        <span className="text-slate-500">Top-1:</span>
                        <span className="font-mono text-cyan-300 truncate">{top.model}</span>
                        <span className="font-mono text-emerald-300 shrink-0">
                          {(top.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                    ) : (
                      <div className="mt-1.5 text-[11px] text-slate-500 truncate">
                        {job.current_stage || job.status}
                      </div>
                    )}

                    <div className="mt-1.5 flex items-center gap-2 text-[10px] text-slate-500">
                      <span>{formatShortTime(job.created_at)}</span>
                      <span>·</span>
                      <span>{job.mode === 'offline' ? '离线' : `n=${job.sample_count}`}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      onDelete(job.id)
                    }}
                    title="删除记录"
                    className="opacity-0 group-hover:opacity-100 rounded-lg p-1.5 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300 transition-all cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </aside>
  )
}
