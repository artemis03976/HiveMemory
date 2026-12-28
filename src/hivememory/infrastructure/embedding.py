"""BGE-M3 稠密嵌入服务（FastEmbed ONNX）。

同一进程内按模型名只有一个服务，几个检索索引可以共用它，各自登记与归还。加载与推理都在服务的
推理线程中执行；加载或推理失败照常抛出，不以空向量代替。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from hivememory.infrastructure.model_service import SingletonModelService

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

BGE_M3_MODEL = "Xenova/bge-m3"
BGE_M3_DIMENSION = 1024
_CUSTOM_BGE_M3_FILE = "onnx/model_int8.onnx"
# 写入的稠密文本由标题（≤200 字符）、类型、标签与摘要（≤500 字符）组成，1024 token 足够；按模型
# 自身的 8192 token 截断时，一条长输入的激活内存会瞬时升到数 GB。
_MAX_INPUT_TOKENS = 1024


def is_embedding_failure(error: Exception) -> bool:
    """FastEmbed 取不到模型时抛 ValueError。ONNX 的原生异常没有共同的专用基类。"""
    if isinstance(error, (OSError, RuntimeError, ValueError)):
        return True
    return type(error).__module__.startswith("onnxruntime.")


class BGEM3EmbeddingService(SingletonModelService["TextEmbedding"]):
    """把一段文本编码为 1024 维的稠密向量。"""

    dimension = BGE_M3_DIMENSION

    def _load_model(self) -> TextEmbedding:
        """加载 BGE-M3 的 int8 ONNX 模型，并把输入截断设为 1024 token。"""
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType
        from tokenizers import Tokenizer

        logger.info("正在加载嵌入模型: model=%s", self.model_name)
        try:
            TextEmbedding.add_custom_model(
                model=BGE_M3_MODEL,
                pooling=PoolingType.CLS,
                normalization=True,
                sources=ModelSource(hf=BGE_M3_MODEL),
                dim=BGE_M3_DIMENSION,
                model_file=_CUSTOM_BGE_M3_FILE,
            )
        except ValueError:
            # 同一进程里已经登记过。
            pass
        # 关闭 ONNX Runtime 的 CPU 内存池：开启时推理的峰值分配在推理结束后仍留在进程内。
        model = TextEmbedding(
            model_name=self.model_name, cache_dir=self.cache_dir, enable_cpu_mem_arena=False
        )
        tokenizer = getattr(model.model, "tokenizer", None)
        if not isinstance(tokenizer, Tokenizer):
            raise RuntimeError("BGE-M3 模型没有可设置截断的分词器，无法限制输入长度")
        tokenizer.enable_truncation(max_length=_MAX_INPUT_TOKENS)
        # 截断设置完成后才交给推理。
        return model

    async def encode(self, text: str) -> list[float]:
        """在推理线程中编码一段文本；模型未加载时先加载。"""
        return await self._run_with_model(_embed, text)


def _embed(model: TextEmbedding, text: str) -> list[float]:
    (vector,) = model.embed([text])
    values: list[float] = vector.tolist()
    return values


__all__ = ["BGE_M3_DIMENSION", "BGE_M3_MODEL", "BGEM3EmbeddingService", "is_embedding_failure"]
