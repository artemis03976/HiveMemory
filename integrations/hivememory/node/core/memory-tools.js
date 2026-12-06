/**
 * 记忆工具的回声规则与最近轮次的取法，与 harness 无关。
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

// 最近轮次只供 Gateway 理解上文：用户消息与这一轮最后一条助手消息原样上传，长度与截断提示由
// HiveMemory 渲染提示词时决定。这里只设一个传输上限（按字符计），避免一轮过大的内容拖着后续轮次
// 一起超过服务端的请求体上限；它大于服务端任何一处截的长度，被它截过的文字到服务端总会再被截一次，
// 所以截掉时不写提示。
const RECENT_TEXT_LIMIT = 4000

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

/** 最近轮次的一段文字：按字符从开头截到传输上限，不切开代理对，不写截断提示。 */
export function capRecentText(text) {
  const characters = Array.from(text)
  return characters.length <= RECENT_TEXT_LIMIT ? text : characters.slice(0, RECENT_TEXT_LIMIT).join('')
}

/**
 * 一轮最后一条助手消息；没有助手消息时为空串。它通常是这一轮工作完成的汇报，之前的多是过程播报；
 * HiveMemory 给模型看一轮的回复时也只取它。
 */
export function finalAssistantMessage(events) {
  const messages = events.filter(event => event.kind === 'assistant_message')
  return messages.length > 0 ? messages[messages.length - 1].content : ''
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
