/**
 * Topic API Client
 *
 * Handles HTTP requests to the backend topic management API.
 *
 * 身份约定：Topic 请求统一携带 `user_id + workspace_id`
 * 基础选择（x-user-id / x-workspace-id 请求头），后端不接受 query 中的身份字段。
 */
import { apiErrorMessage } from '@/services/apiError';

import { identityHeaders } from '@/services/identity';
import type { ProgressEntry, Topic, TopicDetailData, TopicTurnExcerpt } from '@/types';
import { apiUrl } from '@/transports/backendUrl';
import { backendFetch } from '@/transports/connectionStatus';

/**
 * 话题池列表中的一项。进展条数与末条正文拿不到时（短期记忆停用、短期库没有打开等）为 null，
 * 还没有进展时条数为 0；完整进展只在话题详情中。
 */
export interface ApiTopicListItem {
  topic_id: string;
  topic_title?: string;
  topic_summary?: string;
  block_count?: number;
  /** 末轮首次收到的 Unix 时间戳（秒），空话题取建立时间。 */
  last_update: number;
  progress_count: number | null;
  latest_progress: string | null;
}

interface ApiTurnExcerpt {
  turn_number: number;
  user: string;
  assistant: string;
}

/** 短期记忆写成的一条进展；覆盖范围直接给出首末位置，不由相邻条目反推。 */
interface ApiDetailProgressEntry {
  entry_number: number;
  text: string;
  /** 写成这一条的 Unix 时间戳（秒）。 */
  written_at: number;
  first_position: number;
  last_position: number;
}

/** 单个话题的详情；进展、未整理轮数与节选拿不到时为 null，没有时为空列表与 0。 */
export interface ApiTopicDetail {
  topic_id: string;
  last_turn: { user: string; assistant: string } | null;
  model_used: string | null;
  progress_entries: ApiDetailProgressEntry[] | null;
  unrecorded_turn_count: number | null;
  unrecorded_turns: ApiTurnExcerpt[] | null;
}

interface ActiveTopicListResponse {
  topics: ApiTopicListItem[];
}

export function mapTopic(raw: ApiTopicListItem): Topic {
  return {
    id: raw.topic_id,
    title: raw.topic_title ?? '',
    topicSummary: raw.topic_summary || undefined,
    blockCount: raw.block_count ?? 0,
    lastActive: raw.last_update * 1000,
    progressCount: raw.progress_count,
    latestProgress: raw.latest_progress ?? undefined,
  };
}

function mapTurnExcerpt(turn: ApiTurnExcerpt): TopicTurnExcerpt {
  return { turnNumber: turn.turn_number, user: turn.user, assistant: turn.assistant };
}

function mapDetailProgressEntry(raw: ApiDetailProgressEntry): ProgressEntry {
  return {
    entryNumber: raw.entry_number,
    text: raw.text,
    fromTurn: raw.first_position,
    toTurn: raw.last_position,
    writtenAt: raw.written_at * 1000,
  };
}

export function mapTopicDetail(raw: ApiTopicDetail): TopicDetailData {
  return {
    id: raw.topic_id,
    lastTurn: raw.last_turn ?? undefined,
    model: raw.model_used ?? undefined,
    progressEntries: raw.progress_entries?.map(mapDetailProgressEntry) ?? null,
    unrecordedTurnCount: raw.unrecorded_turn_count,
    unrecordedTurns: raw.unrecorded_turns?.map(mapTurnExcerpt) ?? null,
  };
}

export async function fetchTopicDetail(topicId: string): Promise<TopicDetailData> {
  const res = await backendFetch(apiUrl(`/api/v1/topics/${encodeURIComponent(topicId)}`), {
    headers: identityHeaders(),
  });
  if (!res.ok) throw new Error(await apiErrorMessage(res, 'fetchTopicDetail failed'));
  return mapTopicDetail(await res.json());
}

export async function fetchTopics(): Promise<Topic[]> {
  const res = await backendFetch(apiUrl('/api/v1/topics'), {
    headers: identityHeaders(),
  });
  if (!res.ok) throw new Error(await apiErrorMessage(res, 'fetchTopics failed'));
  const data: ActiveTopicListResponse = await res.json();
  return data.topics.map(mapTopic);
}

export async function settleTopic(topicId: string): Promise<void> {
  const res = await backendFetch(apiUrl(`/api/v1/topics/${encodeURIComponent(topicId)}/settle`), {
    method: 'POST',
    headers: identityHeaders(),
  });
  if (!res.ok) throw new Error(await apiErrorMessage(res, 'settleTopic failed'));
}

export async function deleteTopic(topicId: string): Promise<void> {
  const res = await backendFetch(apiUrl(`/api/v1/topics/${encodeURIComponent(topicId)}`), {
    method: 'DELETE',
    headers: identityHeaders(),
  });
  if (!res.ok) throw new Error(await apiErrorMessage(res, 'deleteTopic failed'));
}
