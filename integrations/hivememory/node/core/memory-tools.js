/**
 * 记忆工具的回声规则与最近轮次的截断，与 harness 无关。
 *
 * 连接器自己注册的四个记忆工具在回流时归一化为 HiveMemory 能力调用，只写动词
 * 与作用对象，不上传工具名：检索为 `SEARCH`，查询留在参数中；读取为 `READ`，
 * 参数 `aliases` 移出参数、作为作用对象；写入为 `WRITE`，没有作用对象；更新为
 * `UPDATE`，参数 `alias` 移出参数、作为唯一的作用对象。检索与读取取回的是已有
 * 记忆，写入与更新的内容已经由显式写入保存，HiveMemory 生成时都不会把它们再
 * 提取一遍。工具名就是 HiveMemory MCP 工具的名字；工具参数改名时，这张表与
 * HiveMemory 的 MCP server 同时修改。其他工具写工具名与完整参数。
 */

// 最近若干轮供 Gateway 理解上文；数量与服务端截取的最近轮数一致。
export const RECENT_TURNS = 3

// 最近轮次只供 Gateway 理解上文，用户消息与回复各截断到这个长度（按字符计），避免
// 一轮过大的内容拖着后续轮次一起超过服务端的请求体上限。
const RECENT_TEXT_LIMIT = 2000

// 截掉了内容的地方写上的截断提示。连接器不知道 HiveMemory 的语言设置，固定用英文。
const TRUNCATION_MARKER = '(truncated)'

// 写入、更新与读当前话题时由连接器填写的轮次信息参数，与 HiveMemory MCP server 的参数名一致。
export const TURN_PARAM = 'turn'

// 这个会话这一轮所在话题的句柄，与 HiveMemory 的写法相同。HiveMemory 读它时先为这一轮
// 确定话题，读取因此也要带上轮次信息。
export const CURRENT_TOPIC_HANDLE = 'topic:current'

/**
 * 记忆工具对应的 HiveMemory 能力：动词与作用对象所在的参数。
 * `single` 表示作用对象参数是单个 alias，否则是 alias 列表。`needsTurn` 说明什么时候
 * 要带上这一轮的信息：`always` 每次都要，`current-topic` 只在读当前话题时要。
 */
export const MEMORY_TOOLS = {
  memory_search: { verb: 'SEARCH' },
  memory_read: { verb: 'READ', targetParam: 'aliases', single: false, needsTurn: 'current-topic' },
  memory_write: { verb: 'WRITE', needsTurn: 'always' },
  memory_update: { verb: 'UPDATE', targetParam: 'alias', single: true, needsTurn: 'always' },
}

/** 这次调用是否要带上这一轮的信息；`args` 是模型给出的参数对象。 */
export function needsTurn(name, args) {
  const when = MEMORY_TOOLS[name]?.needsTurn
  if (when === 'current-topic') return Array.isArray(args.aliases) && args.aliases.includes(CURRENT_TOPIC_HANDLE)
  return when === 'always'
}

/**
 * 一次工具调用写入导入事件的字段（不含事件种类、序号与结局）。
 *
 * `args` 是模型给出的参数：对象原样复制，JSON 字符串先解析，其他值整体放在
 * `input` 下。本连接器的记忆工具去掉 `turn`（它由连接器补上，不属于这次调用的
 * 内容）并写动词与作用对象；作用对象形状不对时 HiveMemory 已以工具错误拒绝这次
 * 调用，按普通工具写出，因为服务端要求读取与更新带作用对象，否则会拒绝整轮。
 */
export function toolCallFields(callId, name, args) {
  const params = argumentObject(args)
  const memoryTool = MEMORY_TOOLS[name]
  if (memoryTool === undefined) return { action_id: callId, tool_name: name, tool_args: params }
  delete params[TURN_PARAM]
  let targets
  if (memoryTool.targetParam !== undefined) {
    targets = memoryTargets(memoryTool, params[memoryTool.targetParam])
    if (targets === null) return { action_id: callId, tool_name: name, tool_args: params }
    delete params[memoryTool.targetParam]
  }
  return {
    action_id: callId,
    verb: memoryTool.verb,
    targets,
    tool_args: Object.keys(params).length > 0 ? params : undefined,
  }
}

/** 按字符从开头截，不切开代理对；截掉了内容时在结尾写上截断提示，提示不计入字数。 */
export function truncate(text, limit = RECENT_TEXT_LIMIT) {
  const characters = Array.from(text)
  return characters.length <= limit ? text : characters.slice(0, limit).join('') + TRUNCATION_MARKER
}

/**
 * 截到 RECENT_TEXT_LIMIT 个字符以内的回复正文，从最后一条助手正文开始往前取。
 *
 * 一轮的最后一条助手正文通常是工作完成的汇报，比之前的过程播报完整，从开头截会把它截掉。
 * 所以从最后一条往前取：放得下的整条放进去；放不下的那一条从它的开头截到剩下的字数，结尾写上
 * 截断提示；更早的不再取，这时回复开头单独一段写上截断提示。取到的各条按原来的先后以空行拼接；
 * 空行计入字数，截断提示不计入；按字符计，不切开代理对。HiveMemory 截自己会话的最近轮次时用
 * 同一个规则。
 */
export function truncateReply(events) {
  const messages = events.filter(event => event.kind === 'assistant_message').map(event => event.content)
  const kept = []
  let remaining = RECENT_TEXT_LIMIT
  for (const message of [...messages].reverse()) {
    if (remaining <= 0) break
    kept.unshift(truncate(message, remaining))
    remaining -= Math.min(Array.from(message).length, remaining) + '\n\n'.length
  }
  if (kept.length < messages.length) kept.unshift(TRUNCATION_MARKER)
  return kept.join('\n\n')
}

function argumentObject(raw) {
  let value = raw
  if (typeof raw === 'string') {
    try {
      value = JSON.parse(raw)
    } catch {
      return { input: raw }
    }
  }
  return isPlainObject(value) ? { ...value } : { input: value }
}

/** 参数中的作用对象；形状不对时为 `null`。 */
function memoryTargets(memoryTool, value) {
  if (memoryTool.single) return typeof value === 'string' && value ? [value] : null
  const valid = Array.isArray(value) && value.length > 0 && value.every(item => typeof item === 'string')
  return valid ? value : null
}

function isPlainObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
