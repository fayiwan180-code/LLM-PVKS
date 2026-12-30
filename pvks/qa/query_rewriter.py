"""
Query 改写模块
==============
基于对话历史，利用 LLM 对用户当前 query 进行改写：
  - 指代消解（"它的 PCE 是多少" → "MAPbI3 器件的 PCE 是多少"）
  - 省略补全（"那 HTL 呢" → "该 p-i-n 结构器件使用的 HTL 材料是什么"）
  - 领域缩写展开
"""

from __future__ import annotations

import logging
from typing import Callable, List, Tuple

logger = logging.getLogger(__name__)

REWRITE_PROMPT_TEMPLATE = """你是一个钙钛矿太阳能电池领域的查询改写助手。

任务：根据对话历史，将用户最新的问题改写为一个**独立、完整、适合用于文献检索**的查询语句。

改写规则：
1. 消解代词和指代（如"它"、"这个"、"该材料"），替换为具体的实体名称。
2. 补全省略的上下文信息，使查询无需对话历史即可理解。
3. 保留原始问题的核心意图，不要添加原问题中没有的额外约束。
4. 展开常见领域缩写（PCE=光电转换效率, FF=填充因子, Voc=开路电压, Jsc=短路电流密度, ETL=电子传输层, HTL=空穴传输层）。
5. 如果问题已经足够清晰完整，直接返回原始问题即可。
6. 只返回改写后的查询语句，不要有任何解释。

对话历史：
{history}

用户最新问题：{query}

改写后的查询："""


def format_history_for_rewrite(
    history: List[Tuple[str, str]],
    max_turns: int = 3,
) -> str:
    """将对话历史格式化为改写 prompt 所需的字符串。"""
    recent = history[-max_turns:] if len(history) > max_turns else history
    lines = []
    for user_msg, assistant_msg in recent:
        lines.append(f"用户：{user_msg}")
        if assistant_msg:
            # 截断过长的助手回复
            short = assistant_msg[:200] + "..." if len(assistant_msg) > 200 else assistant_msg
            lines.append(f"助手：{short}")
    return "\n".join(lines)


def build_rewrite_prompt(query: str, history: List[Tuple[str, str]]) -> str:
    """构建完整的改写 prompt。"""
    history_text = format_history_for_rewrite(history)
    if not history_text:
        history_text = "（无历史对话）"
    return REWRITE_PROMPT_TEMPLATE.format(history=history_text, query=query)


def rewrite_query(
    query: str,
    history: List[Tuple[str, str]],
    generate_fn: Callable[[str], str],
) -> str:
    """
    改写用户 query。

    Args:
        query: 用户原始输入
        history: 对话历史 [(user, assistant), ...]
        generate_fn: LLM 生成函数，接受 prompt 返回生成文本

    Returns:
        改写后的 query（如果无需改写则返回原始 query）
    """
    if not history:
        logger.debug("无对话历史，跳过 query 改写")
        return query

    prompt = build_rewrite_prompt(query, history)
    try:
        rewritten = generate_fn(prompt).strip()
        # 防御性检查：如果改写结果为空或过长，回退到原始 query
        max_len = max(len(query) * 5, 500)
        if not rewritten or len(rewritten) > max_len:
            logger.warning("改写结果异常（长度 %d 超过上限 %d），使用原始 query",
                           len(rewritten) if rewritten else 0, max_len)
            return query
        logger.info("Query 改写: '%s' → '%s'", query, rewritten)
        return rewritten
    except Exception as e:
        logger.warning("Query 改写失败: %s，使用原始 query", e)
        return query
