/**
 * 短期话题池的状态：话题列表、记忆图书馆中选中的话题与它的详情，以及结算与丢弃。
 * 结算与丢弃先从列表中移除，失败时恢复列表并把错误交给调用方提示。
 * 列表与详情分别载入、分别出错：详情读不到时列表照常显示。
 */

import { create } from 'zustand';
import { devtools } from 'zustand/middleware';
import { fetchTopicDetail, fetchTopics, settleTopic, deleteTopic } from '@/services/topicApi';
import { localErrorText } from '@/transports/connectionStatus';
import type { Topic, TopicDetailData } from '@/types';

interface TopicStore {
  topics: Topic[];
  isLoading: boolean;
  error: string | null;
  /** 记忆图书馆中选中的话题；从对话页跳转过来时由跳转方设定。 */
  selectedTopicId: string | null;
  /** 最近一次请求的是哪个话题的详情；详情与它的错误都属于这个话题。 */
  detailTopicId: string | null;
  detail: TopicDetailData | null;
  detailError: string | null;

  fetchTopics: () => Promise<void>;
  /** 读取一个话题的详情：换了话题时先清空旧详情，只接收最近一次请求的结果。 */
  fetchDetail: (topicId: string) => Promise<void>;
  selectTopic: (topicId: string) => void;
  settleTopic: (topicId: string) => Promise<void>;
  deleteTopic: (topicId: string) => Promise<void>;
}

// 每次读取详情递增；迟到的响应不是最近一次请求时丢弃，不会套到后来选中的话题上。
let latestDetailRequest = 0;

export const useTopicStore = create<TopicStore>()(
  devtools(
    (set, get) => ({
      topics: [],
      isLoading: false,
      error: null,
      selectedTopicId: null,
      detailTopicId: null,
      detail: null,
      detailError: null,

      fetchTopics: async () => {
        set({ isLoading: true, error: null });
        try {
          const topics = await fetchTopics();
          set({ topics, isLoading: false });
        } catch (e) {
          set({ isLoading: false, error: localErrorText(e instanceof Error ? e.message : '话题读取失败') });
        }
      },

      fetchDetail: async (topicId) => {
        const request = ++latestDetailRequest;
        // 同一话题刷新时保留已有详情直到新结果到达，换了话题时先清空
        set((state) => ({
          detailTopicId: topicId,
          detail: state.detailTopicId === topicId ? state.detail : null,
          detailError: null,
        }));
        try {
          const detail = await fetchTopicDetail(topicId);
          if (request === latestDetailRequest) set({ detail });
        } catch (e) {
          if (request === latestDetailRequest) {
            set({ detail: null, detailError: localErrorText(e instanceof Error ? e.message : '话题详情读取失败') });
          }
        }
      },

      selectTopic: (topicId) => set({ selectedTopicId: topicId }),

      settleTopic: async (topicId) => {
        const prev = get().topics;
        set({ topics: prev.filter((t) => t.id !== topicId) });
        try {
          await settleTopic(topicId);
        } catch (e) {
          set({ topics: prev });
          throw e;
        }
      },

      deleteTopic: async (topicId) => {
        const prev = get().topics;
        set({ topics: prev.filter((t) => t.id !== topicId) });
        try {
          await deleteTopic(topicId);
        } catch (e) {
          set({ topics: prev });
          throw e;
        }
      },
    }),
    { name: 'TopicStore' }
  )
);
