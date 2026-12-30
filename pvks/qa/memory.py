"""
长短期记忆管理器
================
- 短期记忆：滑动窗口保留最近 K 轮完整对话
- 长期记忆：超出窗口的对话通过 LLM 增量式摘要压缩
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)

SUMMARIZE_PROMPT_TEMPLATE = """你是一个对话摘要助手，专注于钙钛矿太阳能电池领域。

任务：将以下对话内容压缩为一段简洁的摘要。

摘要规则：
1. 保留所有关键实体：材料名称（如 MAPbI3、Spiro-OMeTAD）、数值（PCE、Voc 等）、器件结构。
2. 保留用户关注的核心问题和已得到的关键结论。
3. 删除寒暄、重复内容和过渡性语句。
4. 摘要长度控制在 200 字以内。
5. 使用中文输出。

{existing_summary_section}

需要压缩的新对话：
{new_turns}

请输出压缩后的摘要："""


class MemoryManager:
    """
    管理多轮对话的长短期记忆。

    短期记忆: 最近 K 轮原始对话 (user, assistant) 元组
    长期记忆: 被滑出窗口的对话的增量式摘要文本
    """

    def __init__(self, window_size: int = 3):
        self.window_size = window_size
        self.history: List[Tuple[str, str]] = []  # 所有轮次
        self.summary: str = ""  # 长期摘要
        self._summarized_up_to: int = 0  # 已被摘要覆盖的轮次索引

    def add_turn(self, user_msg: str, assistant_msg: str):
        """添加一轮对话。"""
        self.history.append((user_msg, assistant_msg))

    def get_short_term(self) -> List[Tuple[str, str]]:
        """获取短期记忆（最近 K 轮原始对话）。"""
        return self.history[-self.window_size:]

    def get_long_term_summary(self) -> str:
        """获取长期记忆摘要。"""
        return self.summary

    def needs_summarization(self) -> bool:
        """判断是否有新的轮次需要被摘要压缩。"""
        overflow_boundary = len(self.history) - self.window_size
        return overflow_boundary > self._summarized_up_to

    def update_summary(self, generate_fn: Callable[[str], str]):
        """
        将滑出短期窗口的对话增量压缩进长期摘要。

        Args:
            generate_fn: LLM 生成函数，接受 prompt 返回文本
        """
        if not self.needs_summarization():
            return

        overflow_boundary = len(self.history) - self.window_size
        new_turns = self.history[self._summarized_up_to:overflow_boundary]

        if not new_turns:
            return

        turns_text = self._format_turns(new_turns)

        if self.summary:
            existing_section = f"已有的历史摘要：\n{self.summary}\n"
        else:
            existing_section = ""

        prompt = SUMMARIZE_PROMPT_TEMPLATE.format(
            existing_summary_section=existing_section,
            new_turns=turns_text,
        )

        try:
            new_summary = generate_fn(prompt).strip()
            if new_summary:
                self.summary = new_summary
                self._summarized_up_to = overflow_boundary
                logger.info(
                    "摘要更新完成, 覆盖 %d 轮, 摘要长度 %d 字符",
                    overflow_boundary, len(self.summary),
                )
            else:
                logger.warning("摘要生成为空，保留旧摘要")
        except Exception as e:
            logger.warning("摘要生成失败: %s", e)

    def get_context_for_prompt(self) -> dict:
        """
        获取用于组装 prompt 的记忆上下文。

        Returns:
            {
                "summary": str,          # 长期摘要
                "recent_turns": [...],    # 短期记忆 [(user, assistant), ...]
                "total_turns": int,       # 总对话轮数
            }
        """
        return {
            "summary": self.summary,
            "recent_turns": self.get_short_term(),
            "total_turns": len(self.history),
        }

    def get_history_for_rewrite(self) -> List[Tuple[str, str]]:
        """获取用于 query 改写的对话历史（短期窗口内的）。"""
        return self.get_short_term()

    def clear(self):
        """清空所有记忆。"""
        self.history.clear()
        self.summary = ""
        self._summarized_up_to = 0
        logger.info("记忆已清空")

    @staticmethod
    def _format_turns(turns: List[Tuple[str, str]]) -> str:
        lines = []
        for user_msg, assistant_msg in turns:
            lines.append(f"用户：{user_msg}")
            if assistant_msg:
                lines.append(f"助手：{assistant_msg}")
        return "\n".join(lines)
