import { useCallback, useEffect, useState } from 'react'
import { Database, LogOut, ShieldCheck, User as UserIcon } from 'lucide-react'
import { api, ApiError, getStoredToken, setStoredToken } from './api'
import { AuthView } from './components/AuthView'
import { CustomProbeModal } from './components/CustomProbeModal'
import { DetectForm } from './components/DetectForm'
import { HistorySidebar } from './components/HistorySidebar'
import { ResultPanel } from './components/ResultPanel'
import type {
  AuthResponse,
  CatalogMeta,
  CustomProbe,
  IdentificationJob,
  User,
} from './types'

export default function App() {
  const [user, setUser] = useState<User | null>(null)
  const [bootstrapping, setBootstrapping] = useState(true)
  const [meta, setMeta] = useState<CatalogMeta | null>(null)
  const [jobs, setJobs] = useState<IdentificationJob[]>([])
  const [activeJob, setActiveJob] = useState<IdentificationJob | null>(null)

  // Custom probe state
  const [customProbes, setCustomProbes] = useState<CustomProbe[]>([])
  const [selectedCustomProbeIds, setSelectedCustomProbeIds] = useState<number[]>([])
  const [probeModalOpen, setProbeModalOpen] = useState(false)
  const [editingProbe, setEditingProbe] = useState<CustomProbe | null>(null)

  const refreshHistory = useCallback(async () => {
    try {
      const { items } = await api.listIdentifications(30)
      setJobs(items)
      setActiveJob((current) => {
        if (!current) {
          return items[0] ?? null
        }
        const matched = items.find((item) => item.id === current.id)
        return matched ?? current
      })
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setStoredToken(null)
        setUser(null)
      }
    }
  }, [])

  const refreshCustomProbes = useCallback(async () => {
    try {
      const { items } = await api.listCustomProbes()
      setCustomProbes(items)
      const validIds = new Set(items.map((item) => item.id))
      setSelectedCustomProbeIds((prev) => prev.filter((id) => validIds.has(id)))
    } catch {
      // Handled by auth state if 401.
    }
  }, [])

  // Bootstrap metadata and current session.
  useEffect(() => {
    let mounted = true
    const init = async () => {
      try {
        const metaData = await api.getMeta()
        if (mounted) {
          setMeta(metaData)
        }
      } catch {
        // Backend may still be booting.
      }

      const token = getStoredToken()
      if (token) {
        try {
          const me = await api.me()
          if (mounted) {
            setUser(me)
          }
        } catch {
          setStoredToken(null)
        }
      }
      if (mounted) {
        setBootstrapping(false)
      }
    }
    init()
    return () => {
      mounted = false
    }
  }, [])

  // Load history and custom probes once authenticated.
  useEffect(() => {
    if (user) {
      refreshHistory()
      refreshCustomProbes()
    } else {
      setJobs([])
      setActiveJob(null)
      setCustomProbes([])
      setSelectedCustomProbeIds([])
    }
  }, [user, refreshHistory, refreshCustomProbes])

  // Poll active running/queued job.
  useEffect(() => {
    if (!user || !activeJob) {
      return
    }
    if (activeJob.status !== 'queued' && activeJob.status !== 'running') {
      return
    }

    const timer = window.setInterval(async () => {
      try {
        const latest = await api.getIdentification(activeJob.id)
        setActiveJob(latest)
        setJobs((prev) => {
          const exists = prev.some((item) => item.id === latest.id)
          if (!exists) {
            return [latest, ...prev]
          }
          return prev.map((item) => (item.id === latest.id ? latest : item))
        })
      } catch {
        // Ignore transient poll hiccup.
      }
    }, 1500)

    return () => window.clearInterval(timer)
  }, [user, activeJob?.id, activeJob?.status])

  const handleAuthenticated = (auth: AuthResponse) => {
    setStoredToken(auth.access_token)
    setUser(auth.user)
  }

  const handleLogout = () => {
    setStoredToken(null)
    setUser(null)
  }

  const handleJobCreated = (job: IdentificationJob) => {
    setActiveJob(job)
    setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)])
  }

  const handleDeleteJob = async (jobId: string) => {
    try {
      await api.deleteIdentification(jobId)
      setJobs((prev) => {
        const next = prev.filter((item) => item.id !== jobId)
        setActiveJob((curr) => (curr?.id === jobId ? (next[0] ?? null) : curr))
        return next
      })
    } catch {
      // Ignore delete error.
    }
  }

  const handleToggleCustomProbe = (probeId: number) => {
    setSelectedCustomProbeIds((prev) =>
      prev.includes(probeId) ? prev.filter((id) => id !== probeId) : [...prev, probeId],
    )
  }

  const handleCustomProbeSaved = (saved: CustomProbe, isNew: boolean) => {
    setCustomProbes((prev) =>
      isNew
        ? [saved, ...prev]
        : prev.map((item) => (item.id === saved.id ? saved : item)),
    )
    if (isNew) {
      setSelectedCustomProbeIds((prev) =>
        prev.includes(saved.id) ? prev : [...prev, saved.id],
      )
    }
  }

  const handleDeleteCustomProbe = async (probeId: number) => {
    try {
      await api.deleteCustomProbe(probeId)
      setCustomProbes((prev) => prev.filter((item) => item.id !== probeId))
      setSelectedCustomProbeIds((prev) => prev.filter((id) => id !== probeId))
    } catch {
      // Ignore delete error.
    }
  }

  if (bootstrapping) {
    return (
      <div className="min-h-screen flex items-center justify-center text-slate-400 text-sm">
        正在加载 Vestigia 工作台...
      </div>
    )
  }

  if (!user) {
    return <AuthView meta={meta} onAuthenticated={handleAuthenticated} />
  }

  const isBusy = activeJob?.status === 'queued' || activeJob?.status === 'running'
  const refLib = meta?.reference_library

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070b14]/85 backdrop-blur-xl">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <img
              src="/vestigia_logo.svg"
              alt="Vestigia"
              className="h-9 w-auto rounded-lg border border-slate-800"
            />
            <div className="hidden sm:block">
              <div className="text-sm font-bold text-white leading-tight">Vestigia 鉴真工作台</div>
              <div className="text-[11px] text-slate-400">LLM Behavioral Fingerprint Detector</div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {refLib && (
              <div className="hidden md:inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1 text-xs text-slate-300">
                <Database className="w-3.5 h-3.5 text-cyan-400" />
                <span>
                  参考库 <strong className="text-white">{refLib.model_count}</strong> 模型
                </span>
              </div>
            )}

            <div className="hidden lg:inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-300">
              <ShieldCheck className="w-3.5 h-3.5" />
              API Key 不落盘
            </div>

            <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900/90 pl-3 pr-1.5 py-1">
              <UserIcon className="w-3.5 h-3.5 text-blue-400" />
              <span className="text-xs font-medium text-slate-200 max-w-28 truncate">
                {user.username}
              </span>
              <button
                type="button"
                onClick={handleLogout}
                title="退出登录"
                className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-rose-500/20 hover:text-rose-200 transition-colors cursor-pointer"
              >
                <LogOut className="w-3 h-3" />
                退出
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 sm:px-6 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-8 xl:col-span-9 space-y-6">
            <DetectForm
              meta={meta}
              customProbes={customProbes}
              selectedCustomProbeIds={selectedCustomProbeIds}
              onToggleCustomProbe={handleToggleCustomProbe}
              onOpenCreateProbe={() => {
                setEditingProbe(null)
                setProbeModalOpen(true)
              }}
              onOpenEditProbe={(probe) => {
                setEditingProbe(probe)
                setProbeModalOpen(true)
              }}
              onDeleteCustomProbe={handleDeleteCustomProbe}
              busy={Boolean(isBusy)}
              onJobCreated={handleJobCreated}
            />
            <ResultPanel job={activeJob} meta={meta} />
          </div>

          <div className="lg:col-span-4 xl:col-span-3">
            <HistorySidebar
              jobs={jobs}
              activeJobId={activeJob?.id ?? null}
              onSelect={setActiveJob}
              onDelete={handleDeleteJob}
            />
          </div>
        </div>
      </main>

      <CustomProbeModal
        open={probeModalOpen}
        editingProbe={editingProbe}
        onClose={() => setProbeModalOpen(false)}
        onSaved={handleCustomProbeSaved}
      />
    </div>
  )
}
