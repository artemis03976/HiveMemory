export * from './types/agent';
export * from './types/attachment';
export * from './types/chat';
export * from './types/identity';
export * from './types/workspace';
export * from './types/memory';
export * from './types/memoryTask';
export * from './types/mtp';

import type { ChatRequestParams } from './types/chat';
import type { MTPVerb } from './types/mtp';

export type NavTab = 'chat' | 'database' | 'agents' | 'theme' | 'terminal' | 'settings';

/**
 * 短期话题池中的一个话题；没有标题时 `title` 为空字符串。
 *
 * 累计 token、未沉淀标志、进展记录与未整理轮次来自记忆加工；记忆加工不提供时为 null，
 * 表示此刻不可用，不是零、没有进展或已经沉淀。
 */
export interface Topic {
  id: string;
  title: string;
  /** 话题在聊什么。 */
  topicSummary?: string;
  lastTurn?: { user: string; assistant: string };
  /** 最近一轮使用的模型；尚未运行过时缺省。 */
  model?: string;
  blockCount: number;
  /** 最近一次写入的毫秒时间戳，由后端的写入时间换算。 */
  lastActive: number;
  totalTokens: number | null;
  /** 是否有还没有沉淀为长期记忆的交互；没有时话题停下也不会再触发沉淀。 */
  hasUnsettledInteractions: boolean | null;
  /** 话题的进展记录，按写下的顺序；还没有写过一条时为空列表。 */
  progressRecord: TopicProgressEntry[] | null;
  /** 进展记录还没有覆盖到的交互轮数。 */
  unrecordedTurnCount: number | null;
  /** 还没有整理的交互中最近的几轮的节选，按轮次先后；后端截取，可能少于总轮数。 */
  unrecordedTurns: TopicTurnExcerpt[] | null;
}

/** 一轮交互的节选：轮次号（话题中从 1 数起）、用户消息与回复，后端已截到固定长度。 */
export interface TopicTurnExcerpt {
  turnNumber: number;
  user: string;
  assistant: string;
}

/** 进展记录的一条：话题自上一条以来有了什么进展，覆盖话题中相邻的若干轮。 */
export interface TopicProgressEntry {
  text: string;
  /** 覆盖的第一轮与最后一轮在话题中的轮次号，从 1 数起。 */
  fromTurn: number;
  toTurn: number;
  /** 写下这一条的毫秒时间戳，由后端的时间换算。 */
  writtenAt: number;
}

/** 短期记忆写成的一条进展：原编号、正文、写成时间与它覆盖的原文范围。 */
export interface ProgressEntry {
  /** 同一话题从 1 起连续编号，写成之后不变。 */
  entryNumber: number;
  text: string;
  /** 覆盖的第一轮与最后一轮在话题中的位置，从 1 数起。 */
  fromTurn: number;
  toTurn: number;
  /** 写成这一条的毫秒时间戳，由后端的时间换算。 */
  writtenAt: number;
}

/**
 * 按标识读取的单个话题的详情：末轮、所用模型与短期记忆写成的全部进展。
 * 进展三项为 null 表示这一次拿不到进展（短期记忆停用、短期库没有打开等），不是还没有进展。
 */
export interface TopicDetailData {
  id: string;
  lastTurn?: { user: string; assistant: string };
  /** 末轮所用的模型；未知或空话题时缺省。 */
  model?: string;
  progressEntries: ProgressEntry[] | null;
  /** 进展还没有覆盖的交互轮数，可能多于展开的节选。 */
  unrecordedTurnCount: number | null;
  /** 进展还没有覆盖的交互中最近几轮的节选，按轮次先后。 */
  unrecordedTurns: TopicTurnExcerpt[] | null;
}

/** 用户为一轮对话指定的话题，随发送请求带上。 */
export interface DesignatedTopic {
  id: string;
  title: string;
}

export interface MtpAction {
  id?: string;
  type: MTPVerb | 'UNKNOWN';
  command: string;
  target?: string;
  params?: Record<string, unknown> | string;
  status: 'pending' | 'executing' | 'success' | 'error';
  response?: string;
  resultMessage?: string;
  stats?: Record<string, unknown>;
  timestamp?: number;
}

export interface TextBlock {
  kind: 'text';
  text: string;
}

export interface MtpBlock {
  kind: 'mtp';
  action: MtpAction;
}

export type InlineBlock = TextBlock | MtpBlock;

export interface SubAgentBlock {
  kind: 'sub_agent';
  agentId: string;
  task: string;
  status: 'running' | 'completed' | 'error';
  contentBlocks: InlineBlock[];
  finalText?: string;
}

export type ContentBlock = InlineBlock | SubAgentBlock;

export interface Message {
  interactionId?: string;
  failureReason?: string | null;
  topicId?: string;
  outcome?: 'completed' | 'cancelled' | 'failed';
  id: string;
  role: 'agent' | 'user' | 'assistant' | 'system';
  content: string;
  contentBlocks?: ContentBlock[];
  mtpAction?: MtpAction;
  timestamp?: number;
  isStreaming?: boolean;
  error?: string;
  agent_id?: string;
  /**
   * 用户消息发出时的请求选项：Agent、附件快照、指定话题、记忆检索开关与模型选择。
   * 重新生成按它原样再发一轮；会话历史不保存这些选项，从历史恢复的消息没有它。
   */
  request?: Omit<ChatRequestParams, 'message' | 'session_id'>;
}
