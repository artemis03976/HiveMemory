import assert from 'node:assert/strict'
import { test } from 'node:test'

import { HiveMemoryClient } from '../core/client.js'
import { configFromEnv } from '../core/config.js'
import { truncateReply } from '../core/memory-tools.js'
import { HARNESS as DSH } from '../dsh/index.js'
import { HARNESS } from '../pi/index.js'

const CONFIG = {
  principalId: 'harness:pi',
  clientName: 'hivememory-pi-connector',
  url: 'http://hm.test',
  agentId: 'pi',
  userId: 'u1',
  token: 'secret',
  timeoutMs: 1000,
}

/** 记录请求并按给定状态与响应体应答的 fetch；`status` 为 `null` 时模拟网络错误。 */
function fakeFetch(status, payload = {}) {
  const requests = []
  const fetchImpl = async (url, init) => {
    requests.push({ url, headers: init.headers, body: JSON.parse(init.body) })
    if (status === null) throw new TypeError('fetch failed')
    return new Response(typeof payload === 'string' ? payload : JSON.stringify(payload), { status })
  }
  return { fetchImpl, requests }
}

test('pi reads its own credential variable, agent and state directory', () => {
  const config = configFromEnv(HARNESS, {
    HIVEMEMORY_PI_TOKEN: ' pi-secret\n',
    HIVEMEMORY_CODEX_TOKEN: 'codex-secret',
    HIVEMEMORY_URL: 'http://127.0.0.1:9000/',
  })

  assert.equal(config.token, 'pi-secret')
  assert.equal(config.principalId, 'harness:pi')
  assert.equal(config.agentId, 'pi')
  assert.equal(config.url, 'http://127.0.0.1:9000')
  assert.match(config.stateDir, /pi-connector$/)
  assert.equal(configFromEnv(HARNESS, { HIVEMEMORY_CODEX_TOKEN: 'codex-secret' }).token, null)
})

test('dsh reads its own credential variable, not another harness in the same environment', () => {
  const config = configFromEnv(DSH, {
    HIVEMEMORY_CLAUDE_CODE_TOKEN: 'claude-code-token',
    HIVEMEMORY_PI_TOKEN: 'pi-token',
    HIVEMEMORY_DSH_TOKEN: 'dsh-token',
  })

  assert.equal(config.token, 'dsh-token')
  assert.equal(config.principalId, 'harness:dsh')
  assert.equal(config.agentId, 'dsh')
  assert.match(config.stateDir, /dsh-connector$/)
})

test('submit sends the principal, credential and user with the turn', async () => {
  const { fetchImpl, requests } = fakeFetch(200, { status: 'accepted' })

  const result = await new HiveMemoryClient(CONFIG, fetchImpl).submit({ external_turn_id: 't1' })

  assert.deepEqual(result, { kind: 'confirmed', status: 200, importStatus: 'accepted' })
  assert.equal(requests[0].url, 'http://hm.test/api/v1/import/turns')
  assert.equal(requests[0].headers['X-Principal-ID'], 'harness:pi')
  assert.equal(requests[0].headers.Authorization, 'Bearer secret')
  assert.equal(requests[0].headers['X-User-ID'], 'u1')
})

test('submit results are classified by status', async () => {
  const cases = [
    [null, 'retryable'],
    [429, 'retryable'],
    [503, 'retryable'],
    [413, 'rejected'],
    [422, 'rejected'],
    [401, 'misconfigured'],
    [403, 'misconfigured'],
    [404, 'misconfigured'],
    [500, 'server_error'],
  ]
  for (const [status, kind] of cases) {
    const { fetchImpl } = fakeFetch(status, { error: 'e', reason: 'r' })
    const result = await new HiveMemoryClient(CONFIG, fetchImpl).submit({})
    assert.equal(result.kind, kind, `status ${status}`)
  }
})

test('submit propagates the caller cancellation instead of classifying it', async () => {
  const controller = new AbortController()
  controller.abort()
  const fetchImpl = async (_url, init) => {
    init.signal.throwIfAborted()
  }

  await assert.rejects(new HiveMemoryClient(CONFIG, fetchImpl).submit({}, controller.signal), { name: 'AbortError' })
})

test('tool calls go to the MCP endpoint with the agent and the client name', async () => {
  const { fetchImpl, requests } = fakeFetch(200, { jsonrpc: '2.0', id: 1, result: { instructions: 'use it' } })

  const instructions = await new HiveMemoryClient(CONFIG, fetchImpl).instructions()

  assert.equal(instructions, 'use it')
  assert.equal(requests[0].url, 'http://hm.test/mcp')
  assert.equal(requests[0].headers['X-Agent-ID'], 'pi')
  assert.equal(requests[0].body.params.clientInfo.name, 'hivememory-pi-connector')
})

test('MCP failures are raised with a readable reason', async () => {
  const unreachable = fakeFetch(null)
  const failing = fakeFetch(200, { jsonrpc: '2.0', id: 1, error: { message: 'bad request' } })

  await assert.rejects(new HiveMemoryClient(CONFIG, unreachable.fetchImpl).listTools(), /is unreachable/)
  await assert.rejects(new HiveMemoryClient(CONFIG, failing.fetchImpl).listTools(), /bad request/)
})

// 最后一条通常是工作完成的汇报；从整段回复的开头截，留下的只是过程播报。截掉了内容的地方写上
// 截断提示，提示不计入字数。
test('reply truncation starts from the last assistant message and keeps the beginning of each', () => {
  const reply = messages => truncateReply([
    { kind: 'tool_call', sequence: 1, content: '' },
    ...messages.map((content, index) => ({ kind: 'assistant_message', sequence: index + 2, content })),
  ])

  // 都放得下：按先后以空行拼接，没有截断提示。
  assert.equal(reply(['先读一下', '结论']), '先读一下\n\n结论')
  // 最后一条本身放不下：只留它开头的部分，结尾写提示；更早的不取，开头单独一段写提示。
  assert.equal(reply(['过程', '汇'.repeat(2500)]), `(truncated)\n\n${'汇'.repeat(2000)}(truncated)`)
  // 最后一条放得下、前一条放不下：前一条只留开头并写提示，剩下的字数扣掉拼接用的空行。
  assert.equal(
    reply(['程'.repeat(500), '汇'.repeat(1990)]),
    `${'程'.repeat(8)}(truncated)\n\n${'汇'.repeat(1990)}`,
  )
  // 最后一条恰好占满：更早的整条不取，只在开头写提示。
  assert.equal(reply(['过程', '汇'.repeat(1999)]), `(truncated)\n\n${'汇'.repeat(1999)}`)
  // 按字符计，不切开代理对。
  assert.equal(reply(['😀'.repeat(2500)]), `${'😀'.repeat(2000)}(truncated)`)
})
