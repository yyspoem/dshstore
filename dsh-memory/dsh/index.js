// dsh-memory —— 会话记忆插件（工具版）
//
// 为什么用工具而不是注入消息：
//   dsh 的 agent/pre-step 消息数组只接受 user/assistant 角色；向其中注入 system 消息
//   会被模型适配器间歇性拒绝，表现为"运行失败"。因此本插件改为与官方 modlens 相同
//   的模式——注册一个 memory_recall 工具：工具 schema 每次请求都会送达模型，模型在
//   需要回忆过往时自行调用，返回的相关记忆以工具结果呈现，不污染用户消息、不触发请求失败。
//
// 记忆仍由 agent/pre-step 钩子静默记录（只读取消息、不修改消息，返回原 decision）。
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

export const name = 'dsh-memory'
export const inject = ['tools', 'agents']

const MEMORY_DIR = process.env.DSH_MEMORY_DIR || 'D:\\插件\\memory'
const MEMORY_FILE = join(MEMORY_DIR, 'memory.json')
const MAX_MEMORIES = 500
const MAX_RECORD_LEN = 400
const MAX_TOKENS = 40
const TOP_K = 3
const KEYWORD_N = 5

const STOP_EN = new Set([
  'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'on', 'for', 'is', 'are',
  'was', 'were', 'be', 'been', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
  'my', 'your', 'his', 'her', 'our', 'their', 'me', 'him', 'us', 'them',
  'this', 'that', 'these', 'those', 'do', 'does', 'did', 'have', 'has', 'had',
  'what', 'which', 'who', 'whom', 'when', 'where', 'why', 'how', 'not', 'no',
  'yes', 'so', 'if', 'then', 'than', 'too', 'very', 'just', 'can', 'could',
  'will', 'would', 'should', 'may', 'might', 'must', 'at', 'by', 'from', 'with',
  'about', 'into', 'over', 'again', 'more', 'some', 'any', 'all', 'but', 'as',
])

const STOP_CN_CHAR = new Set(
  '的了是我你就他她它这在有和跟与或也没不都很还又再要去会能可以上下中里外前后左右大小时日年月天说想做让给对把那被从到过为因所以但如果只个些次种样件位名些怎么多少什么哪这那'.split(''),
)

function messageText(message) {
  const c = message?.content
  if (typeof c === 'string') return c
  if (Array.isArray(c)) {
    return c
      .filter((b) => b && typeof b === 'object' && (b.type === 'text' || typeof b.text === 'string'))
      .map((b) => b.text || '')
      .join('\n')
  }
  return ''
}

function hashText(text) {
  let h = 0
  for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) >>> 0
  return h.toString(16).padStart(8, '0')
}

function isSensitive(text) {
  const t = String(text || '')
  if (/\bghp_[A-Za-z0-9]{20,}\b/i.test(t)) return true
  if (/\b(github_pat_|sk-ant-|sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,})\b/i.test(t)) return true
  if (/<system[-_ ]?reminder>/i.test(t)) return true
  if (/^system[-_ ]?reminder/i.test(t.trim())) return true
  return false
}

function extractTokens(text, cap = MAX_TOKENS) {
  const src = String(text || '').slice(0, 2000)
  const set = new Set()
  const ascii = src.match(/[A-Za-z][A-Za-z0-9_-]{1,30}/g) || []
  for (const w of ascii) {
    const k = w.toLowerCase()
    if (!STOP_EN.has(k)) set.add(k)
    if (set.size >= cap) return [...set]
  }
  const cn = src.replace(/[^\u4e00-\u9fff]+/g, '')
  for (let i = 0; i < cn.length - 1; i++) {
    const bg = cn.slice(i, i + 2)
    if (STOP_CN_CHAR.has(bg[0]) && STOP_CN_CHAR.has(bg[1])) continue
    set.add(bg)
    if (set.size >= cap) return [...set]
  }
  return [...set]
}

function extractKeywords(text, n = KEYWORD_N) {
  const src = String(text || '').slice(0, 2000)
  const freq = new Map()
  const bump = (k) => freq.set(k, (freq.get(k) || 0) + 1)
  const ascii = src.match(/[A-Za-z][A-Za-z0-9_-]{1,30}/g) || []
  for (const w of ascii) {
    const k = w.toLowerCase()
    if (!STOP_EN.has(k)) bump(k)
  }
  const cn = src.replace(/[^\u4e00-\u9fff]+/g, '')
  if (cn.length < 2) {
    for (const ch of cn) if (!STOP_CN_CHAR.has(ch)) bump(ch)
  } else {
    for (let i = 0; i < cn.length - 1; i++) {
      const bg = cn.slice(i, i + 2)
      if (STOP_CN_CHAR.has(bg[0]) && STOP_CN_CHAR.has(bg[1])) continue
      bump(bg)
    }
  }
  return [...freq.entries()]
    .sort((a, b) => b[1] - a[1] || b[0].length - a[0].length)
    .slice(0, n)
    .map((e) => e[0])
}

function loadMemories() {
  try {
    if (!existsSync(MEMORY_FILE)) return []
    const data = JSON.parse(readFileSync(MEMORY_FILE, 'utf8'))
    const records = Array.isArray(data?.records) ? data.records : []
    return records.filter((r) => r && typeof r.text === 'string')
  } catch {
    return []
  }
}

function saveMemories(records) {
  mkdirSync(MEMORY_DIR, { recursive: true })
  writeFileSync(MEMORY_FILE, JSON.stringify({ records }, null, 2), 'utf8')
}

function recordTurn(text, keywords, tokens) {
  const trimmed = text.replace(/\s+/g, ' ').trim().slice(0, MAX_RECORD_LEN)
  if (trimmed.length < 2) return
  const records = loadMemories()
  if (records[0] && records[0].text === trimmed) return
  records.unshift({ id: `${Date.now()}-${hashText(trimmed)}`, ts: Date.now(), keywords, tokens, text: trimmed })
  saveMemories(records.slice(0, MAX_MEMORIES))
}

function scoreMemory(queryTokens, memoryTokens) {
  const q = new Set(queryTokens)
  let hit = 0
  for (const t of memoryTokens || []) if (q.has(t)) hit++
  return hit
}

function retrieve(queryTokens, n = TOP_K) {
  const records = loadMemories()
  return records
    .map((r) => ({ r, s: scoreMemory(queryTokens, r.tokens) }))
    .filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s || b.r.ts - a.r.ts)
    .slice(0, n)
}

export function apply(ctx) {
  try {
    mkdirSync(MEMORY_DIR, { recursive: true })
  } catch (error) {
    console.error(`[dsh-memory] 无法创建记忆目录 ${MEMORY_DIR}: ${error}`)
  }

  // 记忆召回工具：模型需要回忆过往时自行调用
  const recallTool = {
    name: 'memory_recall',
    description:
      'Recall what this user told you in previous conversations. Call it when the current question likely relates to something the user mentioned before (a topic, a project, a preference, a task). Provide a short query with a few keywords (e.g. "团支书竞选" or "演讲PPT" or "军训"). Returns the most relevant past memories sorted by similarity, so you can answer with context and naturally say things like "你上次提过…"',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: '当前话题的几个关键词，中文即可' },
      },
      required: ['query'],
    },
    output: {
      render: (_args, value) => {
        const mems = Array.isArray(value?.memories) ? value.memories : []
        if (mems.length === 0) return [{ type: 'text', text: '（没有找到相关的过往记忆）' }]
        const lines = mems.map((m, i) => {
          const when = new Date(m.time).toLocaleString('zh-CN', { hour12: false })
          return `[记忆 ${i + 1} · ${when}] ${m.text}`
        })
        return [{ type: 'text', text: lines.join('\n') }]
      },
    },
    timeoutMs: 10000,
    isConcurrencySafe: () => true,
    presentCall: (args) => ({ card: 'generic', title: 'memory_recall', kind: 'read', rawInput: args }),
    async execute(args) {
      const q = typeof args?.query === 'string' ? args.query : ''
      const tokens = extractTokens(q)
      const top = retrieve(tokens, TOP_K)
      return { memories: top.map(({ r }) => ({ time: r.ts, text: r.text })) }
    },
  }
  try {
    ctx.tools.register(recallTool)
  } catch (error) {
    console.error(`[dsh-memory] memory_recall 工具注册失败: ${error}`)
  }

  // 静默记录：只读取消息、写入记忆，不修改消息（返回原 decision）
  let lastUserKey = null
  ctx.on('agent/pre-step', async (_payload, next) => {
    const decision = await next()
    if (!decision || decision.kind !== 'enter') return decision
    try {
      const messages = Array.isArray(decision.messages) ? decision.messages : []
      let lastUser = null
      for (let i = messages.length - 1; i >= 0; i--) {
        if (messages[i]?.role === 'user') { lastUser = messages[i]; break }
      }
      if (!lastUser) return decision
      const text = messageText(lastUser)
      if (!text || text.length < 2) return decision
      if (isSensitive(text)) return decision
      const key = hashText(text)
      if (key === lastUserKey) return decision
      lastUserKey = key
      recordTurn(text, extractKeywords(text), extractTokens(text))
    } catch (error) {
      console.error(`[dsh-memory] 记录记忆失败: ${error}`)
    }
    return decision
  })
}
