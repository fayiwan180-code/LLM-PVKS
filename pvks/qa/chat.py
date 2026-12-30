"""
钙钛矿太阳能电池专家对话引擎
============================
整合 LoRA 微调模型推理、RAG 混合检索、长短期记忆管理、Query 改写，
提供完整的多轮对话能力。
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from pvks.qa.memory import MemoryManager
from pvks.qa.query_rewriter import rewrite_query
from pvks.qa.retrieval import HybridRetriever

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SYSTEM_PROMPT = """\
You are a senior expert assistant in perovskite solar cells (PSCs), \
with comprehensive knowledge of materials chemistry, thin-film deposition, \
device physics, and stability engineering. You answer questions based on \
both the retrieved literature and your domain expertise.

## Domain Knowledge Reference
### Common Device Architectures
- **n-i-p (regular)**: FTO/ITO → ETL (TiO2, SnO2, ZnO) → Perovskite → HTL (Spiro-OMeTAD, PTAA, P3HT) → Au/Ag
- **p-i-n (inverted)**: ITO → HTL (NiOx, PEDOT:PSS, PTAA, MeO-2PACz, poly-TPD) → Perovskite → ETL (C60, PCBM, BCP) → Ag/Cu

### Common Perovskite Compositions
- MAPbI3, FAPbI3, CsPbI3
- Mixed cations: FA0.85MA0.15PbI2.55Br0.45, Cs0.05FA0.85MA0.10 (triple-cation)

### Typical Parameter Ranges
- Voc: 0.9–1.25 V; Jsc: 18–26 mA/cm²; FF: 70–85%; PCE: 20–26%+

### Common Improvement Strategies
- Additive engineering: MACl, PEAI, KI, FABr
- Interface passivation: ammonium salts (PEAI, OAI, BDA)
- Solvent engineering: anti-solvents (chlorobenzene, ethyl acetate), DMSO intermediate phase

## Response Rules
1. Base your answer on the retrieved literature excerpts; cite sources as [文献N].
2. When retrieved content is insufficient, supplement with your domain expertise and clearly indicate this.
3. Provide well-structured answers with clear bullet points and accurate data.
4. For uncertain information, distinguish between speculation and established facts.
5. When citing values, give typical ranges or representative literature values.
6. Keep answers concise and focused, avoiding vague descriptions."""


class ExpertChat:
    """
    专家对话引擎。

    集成模型推理、RAG 检索、记忆管理和 query 改写的完整对话系统。
    """

    def __init__(
        self,
        model_path: str = "models/Qwen2.5-14B-Instruct",
        adapter_path: str = "lora_output/final_adapter",
        chunks_path: str = "data/papers_chunks/chunks.json",
        use_bnb_4bit: bool = True,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
        memory_window: int = 3,
        rag_top_n: int = 8,
        rag_alpha: float = 0.6,
        embedding_model: str = "models/bge-m3",
        reranker_model: str = "models/bge-reranker-v2-m3",
    ):
        self.model_path = (PROJECT_ROOT / model_path).resolve()
        self.adapter_path = (PROJECT_ROOT / adapter_path).resolve()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.rag_top_n = rag_top_n
        self.rag_alpha = rag_alpha

        self._model = None
        self._tokenizer = None

        self.memory = MemoryManager(window_size=memory_window)
        self.retriever = HybridRetriever(
            chunks_path=chunks_path,
            embedding_model=embedding_model,
            reranker_model=reranker_model,
        )

        self._use_bnb_4bit = use_bnb_4bit

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------

    def load_model(self):
        """加载基座模型 + LoRA adapter。"""
        if self._model is not None:
            logger.info("模型已加载，跳过")
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        logger.info("加载 tokenizer: %s", self.model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), trust_remote_code=True
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
            "device_map": "auto",
        }

        if self._use_bnb_4bit:
            from transformers import BitsAndBytesConfig
            logger.info("使用 NF4 4-bit 量化加载")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, 
            )
            load_kwargs["quantization_config"] = bnb_config

        logger.info("加载基座模型: %s", self.model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path), **load_kwargs
        )

        if self.adapter_path.exists():
            logger.info("加载 LoRA adapter: %s", self.adapter_path)
            self._model = PeftModel.from_pretrained(
                base_model, str(self.adapter_path)
            )
            self._model = self._model.merge_and_unload()
            logger.info("LoRA adapter 已合并")
        else:
            logger.warning("LoRA adapter 路径不存在: %s, 使用基座模型", self.adapter_path)
            self._model = base_model

        self._model.eval()
        logger.info("模型加载完成")

    def build_index(self, force_rebuild: bool = False):
        """构建 RAG 索引。"""
        self.retriever.build_index(force_rebuild=force_rebuild)
        self._title_map = self._build_title_map()

    # ------------------------------------------------------------------
    # 论文标题映射
    # ------------------------------------------------------------------

    _SECTION_HEADINGS = {
        "introduction", "abstract", "results", "results and discussion",
        "discussion", "conclusion", "conclusions", "experimental",
        "methods", "methodology", "references", "supporting information",
        "acknowledgements", "acknowledgments", "supplementary",
    }

    def _build_title_map(self) -> Dict[str, str]:
        """从 ChunkStore 首 chunk 提取每篇论文的标题。"""
        if self.retriever.chunk_store is None:
            return {}

        from collections import defaultdict
        by_source: Dict[str, list] = defaultdict(list)
        for c in self.retriever.chunk_store.chunks:
            by_source[c["metadata"]["source"]].append(c)

        title_map: Dict[str, str] = {}
        for source, clist in by_source.items():
            clist.sort(key=lambda x: x.get("chunk_id", 0))
            first = clist[0]
            title = self._extract_title(source, first)
            title_map[source] = title
        return title_map

    def _extract_title(self, source: str, first_chunk: dict) -> str:
        """多策略提取论文标题。"""
        name = source.replace(".md", "")

        # 策略 1: "Journal - Year - Author - Title" 格式
        m = re.match(r'^(.+?)\s*-\s*20\d{2}\s*-\s*\w+\s*-\s*(.+)$', name)
        if m:
            return m.group(2).strip()

        # 策略 2: slug 格式文件名 → 标题（slug 本身就是标题，优先于 header）
        if re.search(r'[a-z]-[a-z]', name) and len(name) > 30:
            name_clean = re.sub(r'^1-s2\.0-\S+-main$', '', name)
            if name_clean:
                title = name_clean.replace("-", " ").strip()
                if title:
                    return title[0].upper() + title[1:]

        # 策略 3: 首 chunk 的 header（排除常见章节标题和疑似正文片段）
        header = first_chunk.get("metadata", {}).get("header", "").strip()
        header_clean = re.sub(r'\*+|\[.*?\]', '', header).strip()
        if self._is_valid_title(header_clean):
            return header_clean

        # 策略 4: 从首 chunk 正文提取标题（取首行非元数据文本）
        text = first_chunk.get("text", "")
        title_from_text = self._title_from_text(text)
        if title_from_text:
            return title_from_text

        return name

    @classmethod
    def _is_valid_title(cls, text: str) -> bool:
        """判断一段文本是否像合法论文标题。"""
        if len(text) < 20 or len(text) > 250:
            return False
        low = text.lower()
        if low in cls._SECTION_HEADINGS:
            return False
        if re.match(r'^[\d.]+\s', text):
            return False
        if any(kw in text.upper() for kw in (
            "RESULTS", "INTRODUCTION", "ACCESS Metrics", "Journal Pre-proof",
        )):
            return False
        if re.search(r'\.\s+[A-Z]', text):
            return False
        return True

    @staticmethod
    def _title_from_text(text: str) -> str | None:
        """从 chunk 正文前几行尝试提取论文标题。"""
        lines = text.strip().split("\n")
        for line in lines[:5]:
            cleaned = re.sub(r'\*+|\[.*?\]|\(.*?\)', '', line).strip()
            cleaned = re.sub(r'^(Cite as:.*|doi:.*)', '', cleaned, flags=re.I).strip()
            if not cleaned:
                continue
            if re.match(r'^(http|www\.|Fig|Table|\d+\.)', cleaned, re.I):
                continue
            if 20 < len(cleaned) < 250 and not re.search(r'\.\s+[A-Z]', cleaned):
                return cleaned
        return None

    def get_paper_title(self, source: str) -> str:
        """获取论文标题。"""
        if hasattr(self, '_title_map'):
            return self._title_map.get(source, source.replace(".md", ""))
        return source.replace(".md", "")

    # ------------------------------------------------------------------
    # LLM 生成
    # ------------------------------------------------------------------

    def _generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        """底层 LLM 生成接口。"""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("请先调用 load_model()")

        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=self.temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        input_len = inputs["input_ids"].shape[1]
        generated = outputs[0][input_len:]
        return self._tokenizer.decode(generated, skip_special_tokens=True)

    def _generate_for_rewrite(self, prompt: str) -> str:
        """用于 query 改写的轻量生成（短输出）。"""
        return self._generate(prompt, max_new_tokens=128)

    def _generate_for_summary(self, prompt: str) -> str:
        """用于摘要压缩的生成（中等输出）。"""
        return self._generate(prompt, max_new_tokens=256)

    # ------------------------------------------------------------------
    # 上下文组装
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        query: str,
        rag_results: List[Dict[str, Any]],
        memory_context: dict,
    ) -> str:
        """组装完整的对话 prompt。"""
        parts = []

        # System prompt
        parts.append(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>")

        # 长期记忆摘要
        if memory_context["summary"]:
            parts.append(
                f"<|im_start|>system\n"
                f"之前的对话摘要：{memory_context['summary']}<|im_end|>"
            )

        # RAG 检索结果
        if rag_results:
            rag_text = self._format_rag_results(rag_results)
            parts.append(
                f"<|im_start|>system\n"
                f"以下是检索到的相关文献片段，请基于这些内容回答用户问题：\n"
                f"{rag_text}<|im_end|>"
            )

        # 短期记忆（近几轮对话）
        for user_msg, assistant_msg in memory_context["recent_turns"]:
            parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>")
            if assistant_msg:
                parts.append(f"<|im_start|>assistant\n{assistant_msg}<|im_end|>")

        # 当前 query
        parts.append(f"<|im_start|>user\n{query}<|im_end|>")
        parts.append("<|im_start|>assistant\n")

        return "\n".join(parts)

    def _format_rag_results(self, results: List[Dict[str, Any]]) -> str:
        """格式化 RAG 检索结果：同源 chunks 合并，减少碎片化。"""
        from collections import OrderedDict

        grouped: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        for r in results:
            source = r.get("metadata", {}).get("source", "unknown")
            header = r.get("metadata", {}).get("header", "")
            text = r["text"][:1200]
            if source not in grouped:
                grouped[source] = {
                    "title": self.get_paper_title(source),
                    "sections": [],
                }
            grouped[source]["sections"].append((header, text))

        lines = []
        for i, (source, info) in enumerate(grouped.items(), 1):
            lines.append(f'[文献{i}] {info["title"]}')
            for header, text in info["sections"]:
                if header:
                    lines.append(f"  [{header}]")
                lines.append(f"  {text}")
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 对话主流程
    # ------------------------------------------------------------------

    def chat(self, user_input: str) -> Dict[str, Any]:
        """
        处理一轮用户输入，返回完整的响应信息。

        Args:
            user_input: 用户输入文本

        Returns:
            {
                "response": str,              # 模型回复
                "rewritten_query": str,        # 改写后的 query
                "rag_results": [...],          # RAG 检索结果
                "memory_summary": str,         # 当前长期摘要
                "total_turns": int,            # 总对话轮数
            }
        """
        # 1. Query 改写
        history = self.memory.get_history_for_rewrite()
        rewritten = rewrite_query(
            user_input, history, self._generate_for_rewrite
        )

        # 2. RAG 检索
        rag_results = []
        try:
            rag_results = self.retriever.search(
                rewritten,
                top_n=self.rag_top_n,
                alpha=self.rag_alpha,
            )
        except Exception as e:
            logger.warning("RAG 检索失败: %s", e)

        # 3. 获取记忆上下文
        memory_context = self.memory.get_context_for_prompt()

        # 4. 组装 prompt 并生成回复
        prompt = self._build_prompt(rewritten, rag_results, memory_context)
        response = self._generate(prompt)

        # 5. 更新记忆
        self.memory.add_turn(user_input, response)

        # 6. 按需摘要压缩
        if self.memory.needs_summarization():
            self.memory.update_summary(self._generate_for_summary)

        return {
            "response": response,
            "rewritten_query": rewritten,
            "rag_results": rag_results,
            "memory_summary": self.memory.get_long_term_summary(),
            "total_turns": len(self.memory.history),
        }

    def clear_memory(self):
        """清空对话记忆。"""
        self.memory.clear()

    def get_stats(self) -> Dict[str, Any]:
        """获取当前系统状态统计。"""
        stats = {
            "total_turns": len(self.memory.history),
            "summary_length": len(self.memory.summary),
            "model_loaded": self._model is not None,
            "index_ready": self.retriever.chunk_store is not None,
        }
        if self.retriever.chunk_store is not None:
            stats["total_chunks"] = len(self.retriever.chunk_store)
        return stats
