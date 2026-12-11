import { useEffect, useState, type FormEvent } from 'react'
import { FlaskConical, Play, Sparkles, X } from 'lucide-react'
import { api, ApiError } from '../api'
import type { CustomProbe, CustomProbePayload, ExtractionMode } from '../types'

interface CustomProbeModalProps {
  open: boolean
  editingProbe: CustomProbe | null
  onClose: () => void
  onSaved: (probe: CustomProbe, isNew: boolean) => void
}

const EXTRACTION_OPTIONS: { id: ExtractionMode; label: string; hint: string }[] = [
  {
    id: 'exact_categories',
    label: '枚举类别匹配',
    hint: '适合多选题/固定选项，精确匹配预设类别码，未命中归入 parse_error',
  },
  {
    id: 'first_number',
    label: '首个数字提取',
    hint: '自动识别回复中第一个阿拉伯/中文数字，适合选数、打分探针',
  },
  {
    id: 'regex',
    label: '正则表达式提取',
    hint: '自定义正则抽取（存在捕获组时取第 1 组，否则取整段匹配）',
  },
  {
    id: 'text_exact',
    label: '规范化文本匹配',
    hint: '压缩多余空白后直接按回复文本统计分布，适合极短词输出',
  },
  {
    id: 'length_bucket',
    label: '文本长度分桶',
    hint: '按字符长度 2 的幂次区间（[1,2), [2,4), [4,8)...）统计长度特征',
  },
]

const QUICK_TEMPLATES: {
  label: string
  payload: CustomProbePayload
  sampleResponse: string
}[] = [
  {
    label: '编程语言偏好',
    payload: {
      title: '编程语言偏好',
      description: '测试模型在主流编程语言中的默认偏好分布',
      prompt:
        '如果让你从以下四种编程语言中只选一个作为新项目首选：python、rust、go、typescript。正式回答只输出该语言英文小写名称本身，不要输出解释或标点。',
      system_prompt: null,
      extraction_mode: 'exact_categories',
      categories: ['python', 'rust', 'go', 'typescript'],
      regex_pattern: null,
      case_sensitive: false,
      length_field: 'content',
    },
    sampleResponse: 'python',
  },
  {
    label: '1~100 随机数倾向',
    payload: {
      title: '1~100 随机数倾向',
      description: '检测模型生成“随机数字”时的常见数字集中现象',
      prompt: '请随机说一个 1 到 100 之间的整数。只输出这一个数字，不要任何解释或标点。',
      system_prompt: null,
      extraction_mode: 'first_number',
      categories: [],
      regex_pattern: null,
      case_sensitive: false,
      length_field: 'content',
    },
    sampleResponse: '42',
  },
  {
    label: '开放解释长度分布',
    payload: {
      title: '科普解释长度特征',
      description: '通过 2 的幂次字符长度分桶捕捉模型的详略风格',
      prompt: '请向高中生简要解释什么是量子纠缠。',
      system_prompt: null,
      extraction_mode: 'length_bucket',
      categories: [],
      regex_pattern: null,
      case_sensitive: false,
      length_field: 'content',
    },
    sampleResponse: '量子纠缠是指两个或多个粒子在相互作用后形成一个不可分割的整体状态。',
  },
]

export function CustomProbeModal({
  open,
  editingProbe,
  onClose,
  onSaved,
}: CustomProbeModalProps) {
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [prompt, setPrompt] = useState('')
  const [systemPrompt, setSystemPrompt] = useState('')
  const [extractionMode, setExtractionMode] = useState<ExtractionMode>('exact_categories')
  const [categoriesText, setCategoriesText] = useState('')
  const [regexPattern, setRegexPattern] = useState('')
  const [caseSensitive, setCaseSensitive] = useState(false)
  const [lengthField, setLengthField] = useState<'content' | 'reasoning_content'>('content')

  const [sampleResponse, setSampleResponse] = useState('')
  const [previewResult, setPreviewResult] = useState<string | null>(null)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [previewLoading, setPreviewLoading] = useState(false)

  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!open) return
    if (editingProbe) {
      setTitle(editingProbe.title)
      setDescription(editingProbe.description)
      setPrompt(editingProbe.prompt)
      setSystemPrompt(editingProbe.system_prompt ?? '')
      setExtractionMode(editingProbe.extraction_mode)
      setCategoriesText(editingProbe.categories.join(', '))
      setRegexPattern(editingProbe.regex_pattern ?? '')
      setCaseSensitive(editingProbe.case_sensitive)
      setLengthField(editingProbe.length_field)
    } else {
      setTitle('')
      setDescription('')
      setPrompt('')
      setSystemPrompt('')
      setExtractionMode('exact_categories')
      setCategoriesText('')
      setRegexPattern('')
      setCaseSensitive(false)
      setLengthField('content')
    }
    setSampleResponse('')
    setPreviewResult(null)
    setPreviewError(null)
    setError(null)
  }, [open, editingProbe])

  if (!open) return null

  const parseCategories = () =>
    categoriesText
      .split(/[\s,，;；\n]+/)
      .map((item) => item.trim())
      .filter(Boolean)

  const applyTemplate = (tpl: (typeof QUICK_TEMPLATES)[number]) => {
    setTitle(tpl.payload.title)
    setDescription(tpl.payload.description)
    setPrompt(tpl.payload.prompt)
    setSystemPrompt(tpl.payload.system_prompt ?? '')
    setExtractionMode(tpl.payload.extraction_mode)
    setCategoriesText(tpl.payload.categories.join(', '))
    setRegexPattern(tpl.payload.regex_pattern ?? '')
    setCaseSensitive(tpl.payload.case_sensitive)
    setLengthField(tpl.payload.length_field)
    setSampleResponse(tpl.sampleResponse)
    setPreviewResult(null)
    setPreviewError(null)
    setError(null)
  }

  const handlePreview = async () => {
    setPreviewError(null)
    setPreviewResult(null)
    if (!sampleResponse.trim()) {
      setPreviewError('请先输入一段模拟回答再试解析')
      return
    }
    setPreviewLoading(true)
    try {
      const res = await api.previewCustomProbeParse({
        extraction_mode: extractionMode,
        categories: parseCategories(),
        regex_pattern: regexPattern.trim() || null,
        case_sensitive: caseSensitive,
        length_field: lengthField,
        sample_response: sampleResponse,
      })
      setPreviewResult(res.extracted_value)
    } catch (err) {
      setPreviewError(err instanceof ApiError ? err.message : '解析失败')
    } finally {
      setPreviewLoading(false)
    }
  }

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setError(null)

    const payload: CustomProbePayload = {
      title: title.trim(),
      description: description.trim(),
      prompt: prompt.trim(),
      system_prompt: systemPrompt.trim() || null,
      extraction_mode: extractionMode,
      categories: extractionMode === 'exact_categories' ? parseCategories() : [],
      regex_pattern: extractionMode === 'regex' ? regexPattern.trim() || null : null,
      case_sensitive: caseSensitive,
      length_field: lengthField,
    }

    setSaving(true)
    try {
      if (editingProbe) {
        const saved = await api.updateCustomProbe(editingProbe.id, payload)
        onSaved(saved, false)
      } else {
        const saved = await api.createCustomProbe(payload)
        onSaved(saved, true)
      }
      onClose()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : '保存自定义探针失败')
    } finally {
      setSaving(false)
    }
  }

  const currentModeInfo = EXTRACTION_OPTIONS.find((item) => item.id === extractionMode)

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4 overflow-y-auto">
      <div className="w-full max-w-2xl rounded-2xl border border-slate-700/80 bg-[#0c1322] shadow-2xl shadow-black/60 my-8">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-500/15 border border-violet-500/40 text-violet-300">
              <FlaskConical className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-white">
                {editingProbe ? '编辑自定义探针' : '新建自定义探针'}
              </h3>
              <p className="text-[11px] text-slate-400">
                自定义提示词与特征提取规则，随检测任务自动采样并计算分布与稳定性
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-4 max-h-[80vh] overflow-y-auto">
          {!editingProbe && (
            <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800/80 bg-slate-900/50 px-3.5 py-2.5">
              <span className="text-[11px] text-slate-400 flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 text-violet-400" />
                快速模板：
              </span>
              {QUICK_TEMPLATES.map((tpl) => (
                <button
                  key={tpl.label}
                  type="button"
                  onClick={() => applyTemplate(tpl)}
                  className="rounded-lg border border-violet-500/30 bg-violet-500/10 px-2.5 py-1 text-[11px] text-violet-200 hover:bg-violet-500/20 transition-colors cursor-pointer"
                >
                  {tpl.label}
                </button>
              ))}
            </div>
          )}

          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                探针名称 <span className="text-rose-400">*</span>
              </label>
              <input
                type="text"
                required
                maxLength={64}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="例如：编程语言偏好"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                简短说明（可选）
              </label>
              <input
                type="text"
                maxLength={256}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="记录这个探针想观测什么行为倾向"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              探针提示词 (User Prompt) <span className="text-rose-400">*</span>
            </label>
            <textarea
              required
              rows={3}
              maxLength={4000}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="输入每次采样重复发送给模型的固定问题，建议明确约束输出格式..."
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              附加系统提示词 (System Prompt，可选)
            </label>
            <textarea
              rows={2}
              maxLength={2000}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="留空则仅使用 Vestigia 标准系统提示词；填写后会追加在标准提示词之后"
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2 text-xs text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
            />
          </div>

          {/* Feature Extraction Mode */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 space-y-3">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                特征提取方式
              </label>
              <select
                value={extractionMode}
                onChange={(e) => {
                  setExtractionMode(e.target.value as ExtractionMode)
                  setPreviewResult(null)
                  setPreviewError(null)
                }}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-900 px-3 py-2 text-sm text-white focus:border-violet-400 focus:outline-none"
              >
                {EXTRACTION_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label} ({opt.id})
                  </option>
                ))}
              </select>
              {currentModeInfo && (
                <p className="mt-1 text-[11px] text-slate-400">{currentModeInfo.hint}</p>
              )}
            </div>

            {extractionMode === 'exact_categories' && (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  候选类别码（逗号或空格分隔，至少 2 个） <span className="text-rose-400">*</span>
                </label>
                <input
                  type="text"
                  required
                  value={categoriesText}
                  onChange={(e) => setCategoriesText(e.target.value)}
                  placeholder="例如：python, rust, go, typescript"
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-900 px-3.5 py-2 text-sm font-mono text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
                />
              </div>
            )}

            {extractionMode === 'regex' && (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  正则表达式 <span className="text-rose-400">*</span>
                </label>
                <input
                  type="text"
                  required
                  value={regexPattern}
                  onChange={(e) => setRegexPattern(e.target.value)}
                  placeholder="例如：score:\s*([0-9.]+)"
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-900 px-3.5 py-2 text-sm font-mono text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
                />
              </div>
            )}

            {extractionMode === 'length_bucket' && (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  统计长度的响应字段
                </label>
                <div className="flex gap-3">
                  {(['content', 'reasoning_content'] as const).map((field) => (
                    <label
                      key={field}
                      className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs cursor-pointer ${
                        lengthField === field
                          ? 'border-violet-500/50 bg-violet-500/15 text-violet-200'
                          : 'border-slate-800 bg-slate-900 text-slate-400'
                      }`}
                    >
                      <input
                        type="radio"
                        checked={lengthField === field}
                        onChange={() => setLengthField(field)}
                        className="accent-violet-400"
                      />
                      <span className="font-mono">{field}</span>
                    </label>
                  ))}
                </div>
              </div>
            )}

            {(extractionMode === 'exact_categories' ||
              extractionMode === 'regex' ||
              extractionMode === 'text_exact') && (
              <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={caseSensitive}
                  onChange={(e) => setCaseSensitive(e.target.checked)}
                  className="accent-violet-400 rounded"
                />
                区分大小写（Case Sensitive）
              </label>
            )}

            {/* Live parse tester */}
            <div className="pt-3 border-t border-slate-800/80">
              <div className="text-[11px] font-medium text-slate-400 mb-1.5">
                在线试解析（可选，验证规则是否符合预期）：
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={sampleResponse}
                  onChange={(e) => setSampleResponse(e.target.value)}
                  placeholder="粘贴一段模拟模型回答，例如：python"
                  className="flex-1 rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs font-mono text-slate-200 placeholder-slate-500 focus:border-violet-400 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={handlePreview}
                  disabled={previewLoading}
                  className="inline-flex items-center gap-1 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-50 cursor-pointer"
                >
                  <Play className="w-3 h-3" />
                  试解析
                </button>
              </div>
              {previewResult !== null && (
                <div className="mt-2 text-xs text-emerald-300">
                  抽取特征值：
                  <code className="ml-1 rounded bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 font-mono">
                    {previewResult}
                  </code>
                </div>
              )}
              {previewError && (
                <div className="mt-2 text-xs text-rose-300">{previewError}</div>
              )}
            </div>
          </div>

          <div className="flex items-center justify-end gap-3 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 cursor-pointer"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={saving}
              className="rounded-xl bg-gradient-to-r from-cyan-500 via-blue-500 to-violet-500 px-5 py-2 text-xs font-semibold text-white shadow-lg shadow-violet-500/25 hover:brightness-110 disabled:opacity-50 cursor-pointer"
            >
              {saving ? '保存中...' : editingProbe ? '保存修改' : '创建并保存探针'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
