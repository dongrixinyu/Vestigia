import { useState, type FormEvent } from 'react'
import { ArrowRight, Database, Fingerprint, Lock, Mail, ShieldCheck, User as UserIcon } from 'lucide-react'
import { api, ApiError } from '../api'
import type { AuthResponse, CatalogMeta } from '../types'

interface AuthViewProps {
  meta: CatalogMeta | null
  onAuthenticated: (auth: AuthResponse) => void
}

export function AuthView({ meta, onAuthenticated }: AuthViewProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [identifier, setIdentifier] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setError(null)

    if (mode === 'register') {
      if (password !== confirmPassword) {
        setError('两次输入的密码不一致')
        return
      }
      if (password.length < 6) {
        setError('密码长度至少为 6 位')
        return
      }
    }

    setLoading(true)
    try {
      const response =
        mode === 'register'
          ? await api.register({ username, email, password })
          : await api.login({ identifier, password })
      onAuthenticated(response)
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message)
      } else {
        setError('网络请求失败，请检查后端服务是否已启动')
      }
    } finally {
      setLoading(false)
    }
  }

  const refLib = meta?.reference_library

  return (
    <div className="min-h-screen flex items-center justify-center px-4 py-10">
      <div className="w-full max-w-5xl grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        {/* Left brand & value panel */}
        <div className="lg:col-span-7 rounded-2xl border border-slate-800/80 bg-[#0a0f1a]/90 backdrop-blur-xl p-8 md:p-10 flex flex-col justify-between shadow-2xl shadow-blue-950/30">
          <div>
            <div className="mb-8">
              <img
                src="/vestigia_logo.svg"
                alt="Vestigia"
                className="h-24 w-auto rounded-xl border border-slate-800/70 shadow-lg shadow-blue-500/10"
              />
            </div>

            <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300 mb-4">
              <Fingerprint className="w-3.5 h-3.5" />
              大语言模型行为指纹溯源系统
            </div>

            <h1 className="text-3xl md:text-4xl font-bold tracking-tight text-white leading-tight mb-4">
              一键测出任意 API 背后
              <span className="block bg-gradient-to-r from-cyan-400 via-blue-400 to-violet-400 bg-clip-text text-transparent">
                最可能归属的真实模型
              </span>
            </h1>

            <p className="text-slate-400 text-sm md:text-base leading-relaxed mb-8">
              向目标模型端点重复发送固定行为探针，提取统计输出分布，并与参考指纹库进行 TVD / JSD
              多维联合距离比对，量化给出各候选底层模型的匹配概率排名。
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
              <div className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-4">
                <div className="flex items-center gap-2 text-cyan-400 text-xs font-medium mb-1.5">
                  <Database className="w-4 h-4" />
                  参考指纹库
                </div>
                <div className="text-2xl font-bold text-white">
                  {refLib ? refLib.model_count : '—'}
                  <span className="text-xs font-normal text-slate-400 ml-1">个参考模型</span>
                </div>
                <div className="text-xs text-slate-500 mt-1">
                  {refLib ? `共 ${refLib.file_count} 份指纹分布` : '加载中...'}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-4">
                <div className="flex items-center gap-2 text-blue-400 text-xs font-medium mb-1.5">
                  <Fingerprint className="w-4 h-4" />
                  多维探针
                </div>
                <div className="text-2xl font-bold text-white">
                  {meta ? meta.probes.length : 4}
                  <span className="text-xs font-normal text-slate-400 ml-1">大核心探针</span>
                </div>
                <div className="text-xs text-slate-500 mt-1">数字/评分/选择/身份联合</div>
              </div>

              <div className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-4">
                <div className="flex items-center gap-2 text-violet-400 text-xs font-medium mb-1.5">
                  <ShieldCheck className="w-4 h-4" />
                  密钥零落盘
                </div>
                <div className="text-2xl font-bold text-white">0</div>
                <div className="text-xs text-slate-500 mt-1">API Key 仅内存实时使用</div>
              </div>
            </div>
          </div>

          {refLib && refLib.models.length > 0 && (
            <div className="mt-8 pt-6 border-t border-slate-800/80">
              <div className="text-xs font-medium text-slate-400 mb-2.5">
                当前指纹库已覆盖的参考模型：
              </div>
              <div className="flex flex-wrap gap-1.5">
                {refLib.models.map((item) => (
                  <span
                    key={item.model}
                    className="rounded-md border border-slate-800 bg-slate-900/80 px-2 py-0.5 text-[11px] font-mono text-slate-300"
                  >
                    {item.model}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right login / register card */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-800/90 bg-[#0d1424]/95 backdrop-blur-xl p-8 flex flex-col justify-center shadow-2xl shadow-black/40">
          <div className="grid grid-cols-2 rounded-xl bg-slate-900/90 p-1 border border-slate-800 mb-6">
            <button
              type="button"
              onClick={() => {
                setMode('login')
                setError(null)
              }}
              className={`rounded-lg py-2 text-sm font-medium transition-all cursor-pointer ${
                mode === 'login'
                  ? 'bg-gradient-to-r from-cyan-500/20 via-blue-500/20 to-violet-500/20 text-white border border-blue-500/40 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              登录账号
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register')
                setError(null)
              }}
              className={`rounded-lg py-2 text-sm font-medium transition-all cursor-pointer ${
                mode === 'register'
                  ? 'bg-gradient-to-r from-cyan-500/20 via-blue-500/20 to-violet-500/20 text-white border border-blue-500/40 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              注册新用户
            </button>
          </div>

          <h2 className="text-xl font-semibold text-white mb-1">
            {mode === 'login' ? '欢迎回到 Vestigia' : '创建你的鉴真工作台账号'}
          </h2>
          <p className="text-xs text-slate-400 mb-6">
            {mode === 'login'
              ? '登录后即可输入自己的 API Key / Token 在线检测任意模型，并保存你的历史报告。'
              : '注册后可随时发起模型行为指纹检测并查看个人历史对比记录。'}
          </p>

          {error && (
            <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'login' ? (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  用户名或邮箱
                </label>
                <div className="relative">
                  <UserIcon className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    required
                    value={identifier}
                    onChange={(e) => setIdentifier(e.target.value)}
                    placeholder="输入用户名或邮箱"
                    className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                  />
                </div>
              </div>
            ) : (
              <>
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">用户名</label>
                  <div className="relative">
                    <UserIcon className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      required
                      minLength={3}
                      maxLength={32}
                      value={username}
                      onChange={(e) => setUsername(e.target.value)}
                      placeholder="3~32 位字母/数字/下划线"
                      className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5">邮箱</label>
                  <div className="relative">
                    <Mail className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                    <input
                      type="email"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="you@example.com"
                      className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                    />
                  </div>
                </div>
              </>
            )}

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">密码</label>
              <div className="relative">
                <Lock className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={mode === 'register' ? '至少 6 位密码' : '输入密码'}
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                />
              </div>
            </div>

            {mode === 'register' && (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">确认密码</label>
                <div className="relative">
                  <Lock className="w-4 h-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="password"
                    required
                    minLength={6}
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="再次输入密码"
                    className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 pl-10 pr-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-2 focus:ring-cyan-500/20"
                  />
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full mt-2 inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-500 to-violet-500 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-blue-500/25 hover:brightness-110 disabled:opacity-50 transition-all cursor-pointer"
            >
              {loading ? '处理中...' : mode === 'login' ? '立即登录' : '注册并进入工作台'}
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
