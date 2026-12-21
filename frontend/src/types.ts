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
/** 话题池列表中的一项：话题本身的资料，以及短期记忆写成的进展条数与末条正文。完整进展见话题详情。 */
export interface Topic {
  id: string;
  title: string;
  /** 话题在聊什么。 */
  topicSummary?: string;
  /** 话题收到的交互轮数。 */
  blockCount: number;
  /** 末轮首次收到的毫秒时间戳，空话题取建立时间，由后端的时间换算。 */
  lastActive: number;
  /** 短期记忆写成的进展条数；还没有写成时为 0，拿不到时为 null。 */
  progressCount: number | null;
  /** 末条进展的完整正文；还没有写成或拿不到时缺省。 */
  latestProgress?: string;
}

/** 一轮交互的节选：轮次号（话题中从 1 数起）、用户消息与回复，后端已截到固定长度。 */
export interface TopicTurnExcerpt {
  turnNumber: number;
  user: string;
  assistant: string;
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
