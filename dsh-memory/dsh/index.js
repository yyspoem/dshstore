// dsh-memory —— 会话记忆插件
//
// 职责：
//   1. 每收到一条用户消息（即每轮对话），提取 3–5 个关键词作为该轮摘要标签，
//      并把该轮内容连同"全部 token 索引"作为一条「记忆」内部记录，按时间排序持久化。
//   2. 下一次对话时，用当前提问提取 token，对所有历史记忆做关键词相似度打分，
//      越相近的排越靠前，取前 2–3 条注入到模型上下文中。
//   3. 注入的上下文指示模型：在回答中自然参考这些记忆，可用
//      "哎呀，你在上次和我说的时候就提过呢" 这类情景语句点出"我记得"。
//
// 关键词提取与相似度均为本地确定性算法（无 LLM 调用、无外部依赖），运行时
// 不产生额外 token 费用。记忆存储目录默认 D:\插件\memory，可用环境变量
// DSH_MEMORY_DIR 覆盖。
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

export const name = 'dsh-memory'
export const inject = ['agents']

const MEMORY_DIR = process.env.DSH_MEMORY_DIR || 'D:\\插件\\memory'
const MEMORY_FILE = join(MEMORY_DIR, 'memory.json')
const MAX_MEMORIES = 500            // 记忆条数上限，超出丢最旧
const MAX_RECORD_LEN = 400          // 单条记忆正文上限（字符）
const MAX_TOKENS = 40               // 每条记忆用于匹配的 token 数量上限
const TOP_K = 3                     // 注入的记忆条数
const KEYWORD_N = 5                 // 摘要关键词数量

// 常见英文停用词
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

// 中文常见单字停用词（仅用于过滤单字与"停用词+停用词"的无效双字词）
const STOP_CN_CHAR = new Set(
  '的了是我你就他她它这在有和跟与或也没不都很还又再要去会能可以上下中里外前后左右大小时日年月天说想做让给对把那被从到过为因所以但如果只个些次种样件位名些怎么多少什么哪这那'.split(''),
)

// ---------------------------------------------------------------------------
// 文本提取：message.content 可能是 string，也可能是 [{type:'text',text:...}]
// ---------------------------------------------------------------------------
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

// 敏感内容（token / 系统提醒等）不记录、不检索
function isSensitive(text) {
  const t = String(text || '')
  if (/\bghp_[A-Za-z0-9]{20,}\b/i.test(t)) return true
  if (/\b(github_pat_|sk-ant-|sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{20,})\b/i.test(t)) return true
  if (/<system[-_ ]?reminder>/i.test(t)) return true
  if (/^system[-_ ]?reminder/i.test(t.trim())) return true
  return false
}

// ---------------------------------------------------------------------------
// token 化：ASCII 单词 + 中文双字词（用于相似度匹配，取全部去重，上限 MAX_TOKENS）
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 摘要关键词：从 token 里按"出现频率 + 词长"取 top N，作为该条记忆的 3–5 个标签
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 记忆存储：D:\插件\memory\memory.json = { records: [...] }，按时间倒序
// ---------------------------------------------------------------------------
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
  if (records[0] && records[0].text === trimmed) return // 与最新一条相同则去重
  records.unshift({
    id: `${Date.now()}-${hashText(trimmed)}`,
    ts: Date.now(),
    keywords,
    tokens,
    text: trimmed,
  })
  saveMemories(records.slice(0, MAX_MEMORIES))
}

// ---------------------------------------------------------------------------
// 相似度：查询 token 与记忆 token 的命中数，命中越多越靠前；同分按时间新的优先
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 注入上下文：把 2–3 条相关记忆拼成一段文本，附"自然提及"的指令
// ---------------------------------------------------------------------------
function buildMemoryContext(top) {
  const lines = top.map(({ r }, i) => {
    const when = new Date(r.ts).toLocaleString('zh-CN', { hour12: false })
    return `[记忆 ${i + 1} · ${when}] ${r.text}`
  })
  const instruction =
    '以上是你与该用户过往对话的记忆（按相关度从高到低）。' +
    '请在内容真正相关时，自然地参考这些记忆作答；如合适，可用' +
    '"哎呀，你在上次和我说的时候就提过呢"这类情景语句点出你记得，' +
    '让用户感到被记住。不要生硬复述记忆原文，不要编造记忆里没有的细节。'
  return `${lines.join('\n')}\n\n${instruction}`
}

// 把记忆文本追加到一条消息的 content（兼容 string 与 block 数组两种形态）
function appendToContent(message, text) {
  const c = message?.content
  if (typeof c === 'string') {
    return { ...message, content: `${c}\n\n${text}` }
  }
  if (Array.isArray(c)) {
    return { ...message, content: [...c, { type: 'text', text }] }
  }
  return { ...message, content: text }
}

// ---------------------------------------------------------------------------
// 插件入口
// ---------------------------------------------------------------------------
export function apply(ctx) {
  try {
    mkdirSync(MEMORY_DIR, { recursive: true })
  } catch (error) {
    console.error(`[dsh-memory] 无法创建记忆目录 ${MEMORY_DIR}: ${error}`)
  }

  let lastUserKey = null

  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    if (!decision || decision.kind !== 'enter') return decision

    // 整体兜底：本插件任何异常都绝不破坏消息发送，出错时原样放行
    try {
      const messages = Array.isArray(decision.messages) ? decision.messages : []
      let lastUserIndex = -1
      for (let i = messages.length - 1; i >= 0; i--) {
        if (messages[i]?.role === 'user') { lastUserIndex = i; break }
      }
      if (lastUserIndex < 0) return decision
      const lastUser = messages[lastUserIndex]

      const text = messageText(lastUser)
      if (!text || text.length < 2) return decision
      if (isSensitive(text)) return decision // 敏感内容不记录、不检索、不注入

      const key = hashText(text)
      if (key === lastUserKey) return decision // 同一轮内的后续 step，不重复处理
      lastUserKey = key

      const tokens = extractTokens(text)
      const keywords = extractKeywords(text)

      // 先检索（存储里只有历史记忆，避免"自己注入自己"）
      let top = []
      try {
        top = retrieve(tokens)
      } catch (error) {
        console.error(`[dsh-memory] 检索记忆失败: ${error}`)
      }

      // 再记录本轮
      try {
        recordTurn(text, keywords, tokens)
      } catch (error) {
        console.error(`[dsh-memory] 记录记忆失败: ${error}`)
      }

      if (top.length === 0) return decision

      // 注入：把记忆上下文追加到最后一条用户消息里，不新增消息、不改角色，
      // 与宿主对消息结构的假设保持兼容。
      const memoryText = buildMemoryContext(top)
      const nextMessages = messages.slice()
      nextMessages[lastUserIndex] = appendToContent(lastUser, memoryText)
      return { kind: 'enter', messages: nextMessages }
    } catch (error) {
      console.error(`[dsh-memory] pre-step 处理失败，放行原请求: ${error}`)
      return decision
    }
  })
}
