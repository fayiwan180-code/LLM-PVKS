"""
robust_json_parser  —  工业级 LLM JSON 输出解析器
==================================================
专为"从 LLM 文本响应中提取结构化 JSON"场景设计。

依赖:
  pip install json-repair          # Step C 容错解析

使用:
  from pvks.extraction.json_parser import robust_json_parse
  result = robust_json_parse(llm_raw_text, label="materials")
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ======================================================================
# Step 1  —  预处理：从 LLM 原始输出中提取 JSON 候选字符串
# ======================================================================

_RE_MD_BLOCK = re.compile(
    r"```(?:json|JSON)?\s*\n?([\s\S]*?)```",
    re.DOTALL,
)


def _extract_candidate(raw: str) -> Optional[str]:
    """从 LLM 原始输出中提取最可能的 JSON 字符串。

    优先级:
      1. ```json ... ``` 代码块内容
      2. 第一个 '{' 到最后一个 '}' 之间的内容 (贪婪匹配)
      3. 第一个 '[' 到最后一个 ']' 之间的内容 (兼容数组)
    """
    if not raw:
        return None

    text = raw.strip()

    # --- 优先从 Markdown 代码块中提取 ---
    md_match = _RE_MD_BLOCK.search(text)
    if md_match:
        inner = md_match.group(1).strip()
        if inner:
            return inner

    # --- 剥离残余的 ``` 标记后定位括号边界 ---
    text = re.sub(r"```(?:json|JSON)?\s*", "", text)
    text = text.replace("```", "")

    # 字典优先
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]
    if first_brace != -1:
        return text[first_brace:]

    # 兼容数组
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        return text[first_bracket : last_bracket + 1]
    if first_bracket != -1:
        return text[first_bracket:]

    return None


# ======================================================================
# Step 2  —  常见错误清洗
# ======================================================================

def _sanitize(text: str) -> str:
    """修复 LLM 生成 JSON 中最常见的语法问题。"""
    # 2-1) 移除 ASCII 控制字符 (保留 \n \r \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

    # 2-2) 修复未转义的换行——仅在 JSON 字符串值内部出现的裸换行
    #      JSON 标准不允许值内部出现真实换行，需转为 \\n
    #      用捕获组代替 variable-width lookbehind (兼容 Python 3.10)
    text = re.sub(
        r'(:\s*")((?:[^"\\]|\\.)*?)(")',
        lambda m: m.group(1) + m.group(2).replace("\n", "\\n").replace("\r", "") + m.group(3),
        text,
    )

    # 2-3) 移除尾逗号:  ,} → }  ,] → ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    # 2-4) 单引号 key/value → 双引号 (简易策略)
    #      用捕获组代替 variable-width lookbehind (兼容 Python 3.10)
    text = re.sub(
        r"""([\[{,:])\s*'([^']*?)'(?=\s*[,\]}:])""",
        r'\1"\2"',
        text,
    )

    # 2-5) 修复缺少逗号的相邻键值对: }" "key → }", "key
    text = re.sub(r'}\s*"', '}, "', text)
    # "value" "key" → "value", "key"  (仅在不紧跟 : 的情况下)
    text = re.sub(r'"\s+"(?=[^:]*?":)', '", "', text)

    return text


# ======================================================================
# Step 3D  —  截断修复：自动补全未闭合括号
# ======================================================================

def _try_close_brackets(text: str) -> str:
    """对被 max_tokens 截断的 JSON 补全右括号/右方括号。

    策略: 扫描所有未匹配的 { 和 [，从尾部依次补全。
    同时处理截断发生在字符串值中间的情况（先闭合引号）。
    """
    in_string = False
    escape = False
    stack: list[str] = []
    last_significant = ""
    string_start = -1
    truncated_string_is_key = False

    for index, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            string_start = index
            truncated_string_is_key = bool(
                stack and stack[-1] == "}" and last_significant in ("{", ",")
            )
            continue
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
        if not ch.isspace():
            last_significant = ch

    if not stack:
        return text

    suffix = ""
    if in_string and truncated_string_is_key:
        text = text[:string_start].rstrip()
        if text.endswith(","):
            text = text[:-1].rstrip()
    elif in_string:
        suffix += '"'
    # 截断可能发生在 value 后、逗号前——但加逗号不安全，不加更安全
    # 先清理可能的尾部悬挂逗号/冒号
    text_stripped = text.rstrip()
    if text_stripped and text_stripped[-1] in (",", ":"):
        dangling = text_stripped[-1]
        if dangling == ",":
            text_stripped = text_stripped[:-1]
        else:
            suffix = "null" + suffix
        text = text_stripped

    suffix += "".join(reversed(stack))
    return text + suffix


# ======================================================================
# Step 3  —  渐进式解析 (A → B → C → D)
# ======================================================================

def _try_loads(text: str) -> Optional[Any]:
    """json.loads 包装，失败返回 None。"""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _try_raw_decode(text: str) -> Optional[Any]:
    """用 raw_decode 只取第一个完整 JSON 对象 (应对 Extra data)。"""
    try:
        obj, _ = json.JSONDecoder().raw_decode(text)
        return obj
    except (json.JSONDecodeError, ValueError):
        return None


def _try_json_repair(text: str) -> Optional[Any]:
    """调用 json-repair 库做容错解析 (Step C)。"""
    try:
        from json_repair import repair_json  # pip install json-repair
        repaired = repair_json(text, return_objects=True)
        return repaired
    except ImportError:
        logger.debug("json-repair 未安装, 跳过 Step C")
        return None
    except Exception:
        return None


def _parse_with_fallbacks(candidate: str, label: str) -> Optional[Any]:
    """四级降级解析策略。"""

    # --- Step A: 直接解析 ---
    obj = _try_loads(candidate)
    if obj is not None:
        return obj

    obj = _try_raw_decode(candidate)
    if obj is not None:
        logger.info("[%s] Step A: raw_decode 成功", label)
        return obj

    # --- Step B: 清洗后重试 ---
    cleaned = _sanitize(candidate)
    obj = _try_loads(cleaned)
    if obj is not None:
        logger.info("[%s] Step B: 清洗后解析成功", label)
        return obj

    obj = _try_raw_decode(cleaned)
    if obj is not None:
        logger.info("[%s] Step B: 清洗 + raw_decode 成功", label)
        return obj

    # --- Step C: json-repair 容错解析 ---
    obj = _try_json_repair(cleaned)
    if obj is not None:
        logger.info("[%s] Step C: json-repair 修复成功", label)
        return obj

    # --- Step D: 截断修复 (补全括号) ---
    closed = _try_close_brackets(cleaned)
    if closed != cleaned:
        obj = _try_loads(closed)
        if obj is not None:
            logger.info("[%s] Step D: 补全括号后解析成功", label)
            return obj

        obj = _try_json_repair(closed)
        if obj is not None:
            logger.info("[%s] Step D: 补全括号 + json-repair 成功", label)
            return obj

    return None


# ======================================================================
# Step 4  —  语义空值标准化：字符串 "null"/"N/A"/"" → Python None
# ======================================================================

_NULL_STRINGS: set[str] = {
    "null", "none", "n/a", "na", "nan",
    "undefined", "unknown", "not reported", "not available", "",
}


def _normalize_nulls(obj: Any) -> Any:
    """递归将字符串形式的空值 ("null"/"N/A"/"unknown"/"") 转为 Python None。

    解决 Prompt 强制双引号导致模型把缺省值写成字符串 "null" 的陷阱，
    避免下游 _deep_merge_results 把字符串 "null" 当成 Truthy 覆盖有效值。
    """
    if obj is None:
        return None
    if isinstance(obj, str):
        if obj.strip().lower() in _NULL_STRINGS:
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _normalize_nulls(v) for k, v in obj.items()}
    if isinstance(obj, list):
        cleaned = [_normalize_nulls(v) for v in obj]
        # 列表内过滤掉 None 避免污染多值字段 (如 additives)
        return [v for v in cleaned if v is not None]
    return obj


# ======================================================================
# 公共 API
# ======================================================================

def robust_json_parse(raw: str, label: str = "") -> Dict[str, Any]:
    """从 LLM 原始输出中尽最大努力提取合法 JSON 字典。

    返回值:
      - 成功: 解析后的 dict
      - 失败: {"_parse_error": "描述信息"}  (永远不会抛异常或崩溃)

    工作流:
      1. 预处理 → 提取候选 JSON 字符串
      2. 渐进式解析 (直接 → 清洗 → json-repair → 补全括号)
      3. 标准化返回
    """
    if not raw or not raw.strip():
        logger.warning("[%s] LLM 返回为空", label)
        return {"_parse_error": f"[{label}] LLM 返回为空字符串"}

    candidate = _extract_candidate(raw)
    if not candidate:
        logger.warning("[%s] 未找到有效的 JSON 边界 | 原始前50字符: %s",
                       label, repr(raw[:50]))
        return {"_parse_error": f"[{label}] 未找到 JSON 边界"}

    obj = _parse_with_fallbacks(candidate, label)

    if obj is None:
        logger.error("[%s] JSON 解析最终失败 | 候选前100字符: %s",
                     label, repr(candidate[:100]))
        return {"_parse_error": f"[{label}] 所有解析策略均失败"}

    # Step 4: 语义空值标准化（字符串 "null"/"N/A"/"" → None）
    obj = _normalize_nulls(obj)

    # 标准化: 如果解析出 list，包装为 dict
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list):
        return {"_items": obj}

    logger.warning("[%s] 解析结果非 dict/list, 类型=%s", label, type(obj).__name__)
    return {"_parse_error": f"[{label}] 解析结果类型异常: {type(obj).__name__}"}
