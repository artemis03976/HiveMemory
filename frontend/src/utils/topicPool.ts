import type { Topic } from '@/types';

/**
 * 话题卡片与话题选择器的副标题：末条进展的正文，拿不到进展或还没有写成时用话题摘要；
 * 都没有时为 undefined。显示处按行数截断，只露出开头的节选。
 */
export function topicSubtitle(topic: Pick<Topic, 'latestProgress' | 'topicSummary'>): string | undefined {
  return topic.latestProgress || topic.topicSummary;
}
