/** 短期话题池的估算与显示：话题停下后自动沉淀的剩余时间按秒级配置与毫秒时间戳换算，只对有未沉淀交互的话题计时；详情取自单独读到的话题详情，按编号列出进展与原文范围，不预告何时写下一条，详情还没到或读不到时写明，切换话题后迟到的详情被丢弃；卡片的副标题是最近一条进展记录（还没有写过一条时是话题摘要），并标出进展记录的条数；记忆加工不提供的几项显示为不可用，不写成零或已经处理完。 */
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'vite';

let vite, formatTokens, minutesUntilAutoSettle;
const originalStorage = globalThis.localStorage;
const originalFetch = globalThis.fetch;
const originalWindow = globalThis.window;
before(async () => {
  // 话题池页面导入的持久化 store 在加载时读取 localStorage。
  const stored = new Map();
  globalThis.localStorage = { getItem: key => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value), removeItem: key => stored.delete(key) };
  globalThis.window = { localStorage: globalThis.localStorage };
  vite = await createServer({ server: { middlewareMode: true, hmr: false }, appType: 'custom' });
  ({ formatTokens, minutesUntilAutoSettle } = await vite.ssrLoadModule('/src/utils/topicPool.ts'));
});
after(async () => { await vite?.close(); globalThis.localStorage = originalStorage; globalThis.window = originalWindow; globalThis.fetch = originalFetch; });

test('自动沉淀的剩余分钟向上取整，到期后为 0', () => {
  const now = Date.UTC(2026, 10, 11, 12, 0);
  const topic = (lastActive) => ({ lastActive, hasUnsettledInteractions: true });
  assert.equal(minutesUntilAutoSettle(topic(now - 3 * 60_000), 3600, now), 57);
  assert.equal(minutesUntilAutoSettle(topic(now - 59 * 60_000 - 30_000), 3600, now), 1);
  assert.equal(minutesUntilAutoSettle(topic(now - 61 * 60_000), 3600, now), 0);
});

test('没有未沉淀交互的话题不计时：沉淀之后话题留在池中，停下再久也不会再沉淀', () => {
  const now = Date.UTC(2026, 10, 11, 12, 0);
  assert.equal(
    minutesUntilAutoSettle({ lastActive: now - 61 * 60_000, hasUnsettledInteractions: false }, 3600, now),
    null,
  );
});

test('未沉淀标志不可用时不计时：无从估算，不显示自动沉淀', () => {
  const now = Date.UTC(2026, 10, 11, 12, 0);
  assert.equal(
    minutesUntilAutoSettle({ lastActive: now - 3 * 60_000, hasUnsettledInteractions: null }, 3600, now),
    null,
  );
});

const SETTINGS = { capacity: 5, settleAfterSeconds: 3600 };

function apiTopic(fields) {
  return {
    topic_id: 't1',
    topic_title: '部署脚本',
    last_update: 1_700_000_000,
    has_unsettled_interactions: true,
    progress_record: [],
    unrecorded_turn_count: 0,
    unrecorded_turns: [],
    ...fields,
  };
}

/** 本实例暂停记忆加工时的话题：来自记忆加工的几项都是 null。 */
function unavailableTopic(fields) {
  return apiTopic({
    total_tokens: null,
    has_unsettled_interactions: null,
    progress_record: null,
    unrecorded_turn_count: null,
    unrecorded_turns: null,
    ...fields,
  });
}

function apiEntry(text, coveredUntil, turnCount, writtenAt = 1_700_000_100) {
  return {
    text, from_turn_id: 'turn-a', to_turn_id: 'turn-b', to_event_seq: 3,
    covered_until: coveredUntil, turn_count: turnCount, written_at: writtenAt,
  };
}

/** 话题详情的响应：默认库可读、还没有进展。 */
function apiDetail(fields) {
  return {
    topic_id: 't1',
    topic_title: '部署脚本',
    topic_summary: '',
    block_count: 0,
    last_update: 1_700_000_000,
    last_turn: null,
    model_used: null,
    progress_entries: [],
    unrecorded_turn_count: 0,
    unrecorded_turns: [],
    ...fields,
  };
}

function detailEntry(number, first, last, writtenAt = 1_700_000_100) {
  return {
    entry_number: number, text: `第 ${number} 条的正文`, written_at: writtenAt,
    first_position: first, last_position: last,
    from_interaction_id: `i${first}`, to_interaction_id: `i${last}`, to_event_seq: 2,
  };
}

/** 渲染详情：列表项来自 rawTopic，详情来自 rawDetail；rawDetail 为 null 时表示详情还没到或读不到。 */
async function renderDetail(rawTopic, rawDetail, { settings = SETTINGS, detailError = null } = {}) {
  const { createElement } = await import('react');
  const { renderToStaticMarkup } = await import('react-dom/server');
  const { mapTopic, mapTopicDetail } = await vite.ssrLoadModule('/src/services/topicApi.ts');
  const { TopicDetail } = await vite.ssrLoadModule('/src/components/memory/TopicPool.tsx');
  const topic = mapTopic(rawTopic);
  const detail = rawDetail === null ? null : mapTopicDetail(rawDetail);
  const noop = () => {};
  return renderToStaticMarkup(createElement(TopicDetail, {
    topic, detail, detailError, settings, settleMinutes: null, now: topic.lastActive,
    onReference: noop, onSettle: noop, onDiscard: noop,
  }));
}

test('进展记录的覆盖位置与轮数换算为话题中的轮次区间，写下的时间换算为毫秒', async () => {
  const { mapTopic } = await vite.ssrLoadModule('/src/services/topicApi.ts');

  const topic = mapTopic(apiTopic({
    progress_record: [apiEntry('第一段', 2, 2, 1_700_000_100), apiEntry('第二段', 5, 3, 1_700_000_200)],
    unrecorded_turn_count: 1,
    unrecorded_turns: [{ turn_number: 6, user: '统计一下', assistant: '共 4 次' }],
  }));

  assert.deepEqual(topic.progressRecord, [
    { text: '第一段', fromTurn: 1, toTurn: 2, writtenAt: 1_700_000_100_000 },
    { text: '第二段', fromTurn: 3, toTurn: 5, writtenAt: 1_700_000_200_000 },
  ]);
  assert.equal(topic.unrecordedTurnCount, 1);
  assert.deepEqual(topic.unrecordedTurns, [{ turnNumber: 6, user: '统计一下', assistant: '共 4 次' }]);
});

test('详情的进展直接取原编号与首末位置，写成时间换算为毫秒；拿不到进展时为 null，与空列表区分', async () => {
  const { mapTopicDetail } = await vite.ssrLoadModule('/src/services/topicApi.ts');

  const detail = mapTopicDetail(apiDetail({
    progress_entries: [detailEntry(3, 9, 13, 1_700_000_200)],
    unrecorded_turn_count: 1,
    unrecorded_turns: [{ turn_number: 14, user: '统计一下', assistant: '共 4 次' }],
    model_used: 'glm-5',
  }));
  const unavailable = mapTopicDetail(apiDetail({ progress_entries: null, unrecorded_turn_count: null, unrecorded_turns: null }));

  assert.deepEqual(detail.progressEntries, [
    { entryNumber: 3, text: '第 3 条的正文', fromTurn: 9, toTurn: 13, writtenAt: 1_700_000_200_000 },
  ]);
  assert.deepEqual(detail.unrecordedTurns, [{ turnNumber: 14, user: '统计一下', assistant: '共 4 次' }]);
  assert.equal(detail.model, 'glm-5');
  assert.deepEqual([unavailable.progressEntries, unavailable.unrecordedTurnCount, unavailable.unrecordedTurns], [null, null, null]);
  assert.equal(mapTopicDetail(apiDetail({})).model, undefined);
});

test('详情按编号列出进展与原文范围，其后是还没有整理的轮数', async () => {
  const html = await renderDetail(apiTopic({}), apiDetail({
    progress_entries: [detailEntry(1, 1, 2), detailEntry(2, 3, 3)],
    unrecorded_turn_count: 2,
  }));

  assert.ok(html.indexOf('第 1 条的正文') < html.indexOf('第 2 条的正文'));
  assert.match(html, /第 1 条<\/span><span[^>]*>第 1–2 轮/);
  assert.match(html, /第 2 条<\/span><span[^>]*>第 3 轮<\/span><span>覆盖 1 轮/);
  assert.match(html, /2 条进展记录 · 已整理 3 \/ 5 轮/);
  assert.match(html, /还有 2 轮没有整理/);
});

test('还没有写成一条时，话题的进展是全部还没有整理的轮次，不预告何时写下一条', async () => {
  const html = await renderDetail(apiTopic({}), apiDetail({ unrecorded_turn_count: 14 }));

  assert.match(html, /还没有进展记录 · 14 轮没有整理/);
  assert.match(html, /还有 14 轮没有整理/);
  assert.doesNotMatch(html, /分钟后|写下第一条|会整理成/);
});

test('全部轮次都已整理时，详情写明已整理，不再显示还没有整理的轮数', async () => {
  const html = await renderDetail(apiTopic({}), apiDetail({ progress_entries: [detailEntry(1, 1, 4)] }));

  assert.match(html, /1 条进展记录 · 已整理全部 4 轮/);
  assert.match(html, /全部 4 轮都已整理/);
  assert.doesNotMatch(html, /还有 \d+ 轮没有整理/);
});

test('展开还没有整理的轮次时列出节选；后端只交出最近几轮时写明更早的轮数', async () => {
  const { createElement } = await import('react');
  const { renderToStaticMarkup } = await import('react-dom/server');
  const { UnrecordedTurnList } = await vite.ssrLoadModule('/src/components/memory/TopicPool.tsx');
  const turns = [
    { turnNumber: 13, user: '删除数据要不要二次确认？', assistant: '要。' },
    { turnNumber: 14, user: '退出时怎么办？', assistant: '先结算再退出。' },
  ];

  const html = renderToStaticMarkup(createElement(UnrecordedTurnList, { turns, total: 14 }));

  assert.match(html, /只列出最近 2 轮，更早的 12 轮没有展开/);
  assert.ok(html.indexOf('第 13 轮') < html.indexOf('第 14 轮'));
  assert.match(html, /删除数据要不要二次确认？/);
  assert.match(html, /先结算再退出。/);
});

test('详情还没到时写明正在读取，读不到时写出原因，列表项的标题照常显示', async () => {
  const loading = await renderDetail(apiTopic({}), null);
  const failed = await renderDetail(apiTopic({}), null, { detailError: '话题详情读取失败' });

  assert.match(loading, /正在读取话题详情…/);
  assert.match(failed, /话题详情读取失败/);
  for (const html of [loading, failed]) {
    assert.match(html, /部署脚本/);
    assert.doesNotMatch(html, /这个话题还没有摘要/);
  }
});

async function renderRow(raw) {
  const { createElement } = await import('react');
  const { renderToStaticMarkup } = await import('react-dom/server');
  const { mapTopic } = await vite.ssrLoadModule('/src/services/topicApi.ts');
  const { TopicRow } = await vite.ssrLoadModule('/src/components/memory/TopicPool.tsx');
  const topic = mapTopic(raw);
  return renderToStaticMarkup(createElement(TopicRow, {
    topic, selected: false, settleMinutes: null, now: topic.lastActive, onSelect: () => {},
  }));
}

test('话题卡片的副标题是最近一条进展记录，还没有写过一条时是话题摘要', async () => {
  const withProgress = await renderRow(apiTopic({
    topic_summary: '整理打包脚本',
    progress_record: [apiEntry('改好了打包步骤', 2, 2), apiEntry('定下先发 staging', 3, 1)],
  }));
  const withoutProgress = await renderRow(apiTopic({ topic_summary: '整理打包脚本', unrecorded_turn_count: 2 }));

  assert.match(withProgress, /<span class="line-clamp-2[^"]*">定下先发 staging<\/span>/);
  assert.doesNotMatch(withProgress, /整理打包脚本|改好了打包步骤/);
  assert.match(withoutProgress, /<span class="line-clamp-2[^"]*">整理打包脚本<\/span>/);
});

test('话题卡片标出进展记录的条数，还没有写过一条时不标', async () => {
  assert.match(await renderRow(apiTopic({ progress_record: [apiEntry('a', 1, 1), apiEntry('b', 3, 2), apiEntry('c', 4, 1)] })), /3 条进展/);
  assert.doesNotMatch(await renderRow(apiTopic({ unrecorded_turn_count: 2 })), /条进展/);
});

test('记忆加工不提供的几项映射为 null，不换成零或空列表', async () => {
  const { mapTopic } = await vite.ssrLoadModule('/src/services/topicApi.ts');

  const topic = mapTopic(unavailableTopic());

  assert.deepEqual(
    [topic.totalTokens, topic.hasUnsettledInteractions, topic.progressRecord, topic.unrecordedTurnCount, topic.unrecordedTurns],
    [null, null, null, null, null],
  );
});

test('记忆加工不可用时，卡片与详情不写 tokens、进展与整理状态，副标题用话题摘要', async () => {
  const raw = unavailableTopic({ block_count: 3, topic_summary: '打包脚本的发布顺序' });
  const detail = await renderDetail(raw, apiDetail({
    block_count: 3,
    last_turn: { user: '先发哪个环境？', assistant: '先发 staging。' },
    progress_entries: null,
    unrecorded_turn_count: null,
    unrecorded_turns: null,
  }));
  const row = await renderRow(raw);

  for (const html of [detail, row]) {
    assert.doesNotMatch(html, /tokens|进展|整理|沉淀/);
    assert.match(html, /3 个片段/);
  }
  assert.match(row, /<span class="line-clamp-2[^"]*">打包脚本的发布顺序<\/span>/);
  assert.match(detail, /先发 staging。/);
});

test('tokens 按量级取不同精度', () => {
  assert.equal(formatTokens(980), '980');
  assert.equal(formatTokens(18_400), '18.4k');
  assert.equal(formatTokens(131_072), '131k');
});

/** 按路径挂起请求的后端：测试决定每个请求何时、以什么响应返回。 */
function pendingBackend() {
  const waiting = new Map();
  globalThis.fetch = (url) => new Promise((resolve) => {
    waiting.set(new URL(String(url), 'http://localhost').pathname, resolve);
  });
  return async function respond(path, body, status = 200) {
    for (let i = 0; i < 100 && !waiting.has(path); i += 1) await new Promise((r) => setTimeout(r, 0));
    const resolve = waiting.get(path);
    assert.ok(resolve, `没有等待中的请求 ${path}`);
    waiting.delete(path);
    resolve(new Response(JSON.stringify(body), { status }));
  };
}

test('切换话题后，先前话题迟到的详情被丢弃；同一话题刷新时保留已有详情直到新结果到达', async () => {
  const { useTopicStore } = await vite.ssrLoadModule('/src/stores/topic/topicStore.ts');
  const respond = pendingBackend();
  try {
    useTopicStore.setState({ detailTopicId: null, detail: null, detailError: null });
    const readingA = useTopicStore.getState().fetchDetail('A');
    const readingB = useTopicStore.getState().fetchDetail('B');
    await respond('/api/v1/topics/B', apiDetail({ topic_id: 'B' }));
    await readingB;
    await respond('/api/v1/topics/A', apiDetail({ topic_id: 'A' }));
    await readingA;
    assert.deepEqual([useTopicStore.getState().detailTopicId, useTopicStore.getState().detail.id], ['B', 'B']);

    const refreshing = useTopicStore.getState().fetchDetail('B');
    assert.equal(useTopicStore.getState().detail.id, 'B');
    await respond('/api/v1/topics/B', apiDetail({ topic_id: 'B', unrecorded_turn_count: 3 }));
    await refreshing;
    assert.equal(useTopicStore.getState().detail.unrecordedTurnCount, 3);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('详情读不到时写出原因，话题列表不受影响', async () => {
  const { useTopicStore } = await vite.ssrLoadModule('/src/stores/topic/topicStore.ts');
  const respond = pendingBackend();
  try {
    const topics = [{ id: 'A' }, { id: 'B' }];
    useTopicStore.setState({ topics, detailTopicId: null, detail: null, detailError: null });
    const reading = useTopicStore.getState().fetchDetail('A');
    await respond('/api/v1/topics/A', { error: 'server.internal_error', detail: '读取失败' }, 500);
    await reading;

    const state = useTopicStore.getState();
    assert.equal(state.detail, null);
    assert.ok(state.detailError);
    assert.equal(state.topics, topics);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
