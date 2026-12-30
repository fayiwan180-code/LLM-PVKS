"""
钙钛矿太阳能电池论文 — 多智能体结构化数据提取流水线 (API v4)
=============================================================
核心框架: LangGraph (状态机编排) + OpenAI-compatible API (远程推理)
工作流:  read_document → qualification_agent → materials_agent → performance_agent → merge_results

v4 改进 (相对 v3):
  A. 正则回退兜底 (Regex Fallback): LLM 漏提 Voc/Jsc/FF 时, 直接从原文正则搜索
  B. 表格感知分块 (Table-Aware Chunking): 确保表格不被截断到两个 chunk 中
  F. 自查式 JV Rescue: 用专项 prompt 明确告知 LLM "你漏提了", 定向补全

输入: chunks.json (按 metadata.source 分组还原为每篇论文全文)
输出: output-dir/ 下单一 JSONL 文件，每行一篇文献的完整 JSON 对象
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, END

from pvks.extraction.prompts import get_agent_prompt, merge_agent_results
from pvks.extraction.json_parser import robust_json_parse

# ===========================================================================
# 环境变量 & 日志
# ===========================================================================
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ===========================================================================
# 默认路径 (均可通过命令行参数覆盖)
# ===========================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHUNKS_PATH  = "data/papers_chunks/chunks.json"
DEFAULT_OUTPUT_DIR   = "results"
DEFAULT_OUTPUT_JSONL = "extracted.jsonl"

# ===========================================================================
# API 配置 (从 .env 读取，可通过命令行覆盖)
# ===========================================================================
API_KEY:      str = os.getenv("LLM_API_KEY", "")
API_BASE_URL: str = os.getenv("LLM_BASE_URL", "")
API_MODEL:    str = os.getenv("LLM_MODEL", "claude-opus-4-7-cc")

# 与模型无关的客户端/分块参数；o4-mini 等推理模型可能对 temperature 有固定要求，见下方注释。
LLM_TEMPERATURE:    float = 0.0  # 若 API 报错，可改为 1.0（部分推理模型仅支持默认温度）
LLM_MAX_TOKENS:     int   = 4096
LLM_MAX_CHAR_CHUNK: int   = 24000
LLM_CHUNK_OVERLAP:  int   = 2000
API_MAX_RETRIES:    int   = 3
API_RETRY_DELAY:    float = 5.0
PERF_MAX_ATTEMPTS:  int   = 2    # Performance 自愈环最大推理轮数 (含首轮)


def _use_max_completion_tokens() -> bool:
    """部分新模型 (如 o4-mini、gpt-5) 要求 max_completion_tokens，传 max_tokens 会 400。

    显式控制: 环境变量 LLM_USE_MAX_COMPLETION_TOKENS=true|false
    未设置时: 按模型名启发式判断。
    """
    flag = os.getenv("LLM_USE_MAX_COMPLETION_TOKENS", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    m = (API_MODEL or "").lower().strip()
    if re.match(r"^o\d", m):
        return True
    if m.startswith("gpt-5"):
        return True
    return False


def _use_json_response_format() -> bool:
    """部分模型 (如 Kimi-K2.5) 不支持 response_format=json_object，传参会 400。

    显式控制: 环境变量 LLM_USE_JSON_RESPONSE_FORMAT=true|false
    未设置时: 按模型名启发式判断（模型名含 kimi 则关闭）。
    """
    flag = os.getenv("LLM_USE_JSON_RESPONSE_FORMAT", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    m = (API_MODEL or "").lower().strip()
    if "kimi" in m:
        return False
    return True


# ===========================================================================
# OpenAI-Compatible 客户端 (延迟初始化)
# ===========================================================================
_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not API_KEY:
            raise RuntimeError(
                "未设置 LLM_API_KEY。请在 .env 文件或环境变量中配置。"
            )
        _client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
        logger.info("API 客户端已初始化 — base_url=%s, model=%s", API_BASE_URL, API_MODEL)
        logger.info(
            "输出长度限制: %s=%d",
            "max_completion_tokens" if _use_max_completion_tokens() else "max_tokens",
            LLM_MAX_TOKENS,
        )
        if _use_json_response_format():
            logger.info("JSON 输出: response_format=json_object")
        else:
            logger.info("JSON 输出: 仅 system prompt 约束（模型不支持 response_format）")
    return _client


# ===========================================================================
# chunks.json 读取与分组
# ===========================================================================

def load_chunks(chunks_path: str) -> Dict[str, str]:
    """读取 chunks.json, 按 metadata.source 分组拼接为完整论文文本。"""
    fp = (PROJECT_ROOT / chunks_path).resolve()
    logger.info("读取 chunks: %s", fp)
    with open(fp, encoding="utf-8") as f:
        chunks = json.load(f)

    groups: Dict[str, list] = defaultdict(list)
    for c in chunks:
        source = c.get("metadata", {}).get("source", "unknown")
        groups[source].append(c)

    papers: Dict[str, str] = {}
    for source, chunk_list in groups.items():
        chunk_list.sort(key=lambda x: x.get("chunk_id", 0))
        papers[source] = "\n\n".join(c["text"] for c in chunk_list)

    logger.info("共解析出 %d 篇论文, 总 %d 个 chunks", len(papers), len(chunks))
    papers = {src: clean_fulltext(txt) for src, txt in papers.items()}
    return papers


# ===========================================================================
# 文本清洗 (输入预处理)
# ===========================================================================

_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SUBSCRIPT_MAP   = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

_RE_REFERENCES     = re.compile(
    r"(?:^|\n)\s*(?:References|Bibliography|REFERENCES|参考文献)\s*\n",
    re.IGNORECASE,
)
_RE_MD_IMAGE       = re.compile(r"!\[.*?\]\(.*?\)")
_RE_MD_HEADING     = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_RE_MD_BOLD_ITALIC = re.compile(r"\*{1,3}(.*?)\*{1,3}")
_RE_MULTI_NEWLINES = re.compile(r"\n{4,}")


def clean_fulltext(text: str) -> str:
    """清洗论文全文，减少 OCR / PDF→Markdown 转换引入的噪声。"""
    if not text:
        return text

    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014]", "-", text)
    text = text.translate(_SUPERSCRIPT_MAP)
    text = text.translate(_SUBSCRIPT_MAP)

    text = re.sub(r"cm\s*\[[-−?]\]\s*\[?\d?\]?", "cm-2", text)
    text = re.sub(r"cm\s*[⁻\-]\s*[²2]", "cm-2", text)
    text = re.sub(r"mA\s*/\s*cm\s*2", "mA/cm2", text)
    text = text.replace("⁲", "2")

    text = _RE_MD_IMAGE.sub("", text)
    text = _RE_MD_HEADING.sub("", text)
    text = _RE_MD_BOLD_ITALIC.sub(r"\1", text)

    m = _RE_REFERENCES.search(text)
    if m:
        before_refs = text[:m.start()]
        if len(before_refs) > 500:
            text = before_refs
            logger.debug("截断 References 段落 (保留 %d 字符)", len(text))

    text = _RE_MULTI_NEWLINES.sub("\n\n\n", text)
    return text.strip()


# ===========================================================================
# 图状态定义 (Graph State)
# ===========================================================================

class PipelineState(TypedDict):
    doc_filename: str
    fulltext: str
    qualification_result: Dict[str, Any]
    materials_result: Dict[str, Any]
    performance_result: Dict[str, Any]
    merged_result: Dict[str, Any]
    errors: list[str]
    perf_retry_count: int    # Performance 自愈环已推理轮数


# ===========================================================================
# [v4 方案B] 表格感知分块 (Table-Aware Chunking)
# ===========================================================================

_RE_TABLE_LINE = re.compile(r"^\s*\|", re.MULTILINE)
_RE_TABLE_BLOCK = re.compile(
    r"((?:^[ \t]*\|.*\n?){2,})",
    re.MULTILINE,
)


def _find_table_spans(text: str) -> List[tuple[int, int]]:
    """识别文本中所有表格区域的 (start, end) 位置。

    匹配连续 2 行以上以 '|' 开头的区域（Markdown 表格格式）。
    """
    spans = []
    for m in _RE_TABLE_BLOCK.finditer(text):
        spans.append((m.start(), m.end()))
    return spans


def _is_inside_table(pos: int, table_spans: List[tuple[int, int]]) -> Optional[int]:
    """如果 pos 在某个表格区域内部，返回该表格的起始位置；否则返回 None。"""
    for start, end in table_spans:
        if start < pos < end:
            return start
    return None


def _split_into_chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    """[v4] 表格感知分块: 按字符数拆分，保证表格不被截断。

    改进点 (vs v3):
    - 预扫描所有 Markdown 表格区域
    - 如果切分点落在表格内部，前移到表格起始位置前
    - 保证每个 chunk 内的表格完整性
    """
    if len(text) <= max_chars:
        return [text]

    table_spans = _find_table_spans(text)

    chunks: list[str] = []
    start = 0
    step = max_chars - overlap

    while start < len(text):
        end = min(start + max_chars, len(text))

        if end < len(text):
            chunk_text = text[start:end]

            last_para = chunk_text.rfind("\n\n")
            if last_para > step // 2:
                candidate_end = start + last_para
            else:
                candidate_end = end

            table_start = _is_inside_table(candidate_end, table_spans)
            if table_start is not None and table_start > start:
                candidate_end = table_start
                logger.debug(
                    "分块点 %d 在表格内部, 前移至表格前 %d",
                    start + last_para if last_para > step // 2 else end,
                    candidate_end,
                )

            end = candidate_end

        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append(chunk_text)

        if end >= len(text):
            break
        start = max(start + 1, end - overlap)

    logger.info(
        "文本 %d 字符 → 分为 %d 块 (块大小 %d, 重叠 %d, 表格区域 %d 个)",
        len(text), len(chunks), max_chars, overlap, len(table_spans),
    )
    return chunks if chunks else [text]


# ===========================================================================
# 多块结果深度合并
# ===========================================================================

def _deep_merge_results(results: list[Dict[str, Any]]) -> Dict[str, Any]:
    """将多个 chunk 的 JSON 提取结果深度合并。"""
    if not results:
        return {}
    if len(results) == 1:
        return results[0]

    merged: Dict[str, Any] = {}
    for d in results:
        for key, value in d.items():
            if key.startswith("_"):
                continue
            if key not in merged or not merged[key]:
                merged[key] = value
            elif isinstance(merged[key], list) and isinstance(value, list):
                seen: set[str] = set()
                for item in merged[key]:
                    seen.add(
                        json.dumps(item, sort_keys=True, ensure_ascii=False)
                        if isinstance(item, (dict, list)) else str(item)
                    )
                for item in value:
                    item_key = (
                        json.dumps(item, sort_keys=True, ensure_ascii=False)
                        if isinstance(item, (dict, list)) else str(item)
                    )
                    if item_key not in seen:
                        merged[key].append(item)
                        seen.add(item_key)
            elif isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = _deep_merge_results([merged[key], value])
    return merged


# ===========================================================================
# Performance Agent 专用合并：PCE 仲裁
# ===========================================================================

def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"[-+]?\d*\.?\d+", val)
        if m:
            try:
                return float(m.group())
            except ValueError:
                return None
    return None


def _merge_performance_by_pce(results: list[Dict[str, Any]]) -> Dict[str, Any]:
    """Performance Agent 专用合并器 — PCE 最高块优先 + 缺失字段从近似块补全。"""
    if not results:
        return {}
    if len(results) == 1:
        return results[0]

    _JV_KEYS = ("Voc_V", "Jsc_mA_cm2", "FF_percent", "PCE_percent")

    scored: list[tuple[float, Dict[str, Any], int]] = []
    for idx, res in enumerate(results):
        params = res.get("champion_device_params") or {}
        if not isinstance(params, dict):
            continue
        pce = _to_float(params.get("PCE_percent"))
        if pce is not None:
            scored.append((pce, params, idx))

    if not scored:
        logger.info("[performance] 所有块均未给出可比较 PCE, 退化为通用深合并")
        return _deep_merge_results(results)

    scored.sort(key=lambda x: x[0], reverse=True)
    best_pce, best_params, best_idx = scored[0]
    best_params = dict(best_params)

    logger.info(
        "[performance] PCE 仲裁: 最优第 %d/%d 块 (PCE=%.2f)",
        best_idx + 1, len(results), best_pce,
    )

    for key in _JV_KEYS:
        if best_params.get(key) is not None:
            continue
        for donor_pce, donor_params, donor_idx in scored[1:]:
            if best_pce > 0 and abs(donor_pce - best_pce) / best_pce > 0.10:
                break
            donor_val = donor_params.get(key)
            if donor_val is not None:
                best_params[key] = donor_val
                logger.info(
                    "[performance] 补全 %s 从第 %d 块 (PCE=%.2f)",
                    key, donor_idx + 1, donor_pce,
                )
                break

    merged = _deep_merge_results(results)
    merged["champion_device_params"] = best_params
    return merged


# ===========================================================================
# API 调用 (带重试)
# ===========================================================================

def _call_api(prompt_text: str, agent_name: str) -> str:
    """调用 OpenAI 兼容 Chat Completions API，返回原始文本。带指数退避重试。"""
    client = _get_client()

    use_mct = _use_max_completion_tokens()
    if use_mct:
        max_kw: Dict[str, Any] = {"max_completion_tokens": LLM_MAX_TOKENS}
    else:
        max_kw = {"max_tokens": LLM_MAX_TOKENS}

    create_kwargs: Dict[str, Any] = {
        "model": API_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a scientific data extraction assistant. "
                    "Return ONLY valid JSON. No markdown, no explanation."
                ),
            },
            {"role": "user", "content": prompt_text},
        ],
        "temperature": LLM_TEMPERATURE,
        **max_kw,
    }
    if _use_json_response_format():
        create_kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(1, API_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(**create_kwargs)
            content = response.choices[0].message.content or ""
            usage = response.usage
            if usage:
                logger.info(
                    "  [%s] tokens: prompt=%d, completion=%d, total=%d",
                    agent_name,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.total_tokens,
                )
            return content

        except Exception as exc:
            delay = API_RETRY_DELAY * (2 ** (attempt - 1))
            logger.warning(
                "[%s] API 调用失败 (第 %d/%d 次): %s — %.1fs 后重试",
                agent_name, attempt, API_MAX_RETRIES, exc, delay,
            )
            if attempt < API_MAX_RETRIES:
                time.sleep(delay)

    raise RuntimeError(f"[{agent_name}] API 调用在 {API_MAX_RETRIES} 次重试后仍失败")


def _call_agent_single(agent_name: str, text: str, **hints: Any) -> Dict[str, Any]:
    """对单段文本执行一次 API 推理 + JSON 解析。"""
    prompt_text = get_agent_prompt(agent_name, text, **hints)
    logger.info("  输入约 %d 字符", len(prompt_text))

    try:
        raw_output = _call_api(prompt_text, agent_name)
    except Exception as exc:
        logger.error("[%s] API 调用异常: %s", agent_name, exc)
        return {"_call_error": f"[{agent_name}] API 推理失败: {exc}"}

    logger.info("◀ [%s] Agent 返回 %d 字符", agent_name, len(raw_output))
    return robust_json_parse(raw_output, label=agent_name)


def _call_agent(agent_name: str, state: PipelineState, **hints: Any) -> Dict[str, Any]:
    """主入口: 文本过长时自动分块 Map-Reduce, 否则单次推理。"""
    fulltext = state["fulltext"]
    chunks = _split_into_chunks(fulltext, LLM_MAX_CHAR_CHUNK, LLM_CHUNK_OVERLAP)

    logger.info(
        "▶ 调用 [%s] Agent …%s",
        agent_name,
        f" hints={hints}" if hints else "",
    )

    if len(chunks) == 1:
        return _call_agent_single(agent_name, chunks[0], **hints)

    logger.info("[%s] 长文本分 %d 块进行 Map-Reduce", agent_name, len(chunks))
    chunk_results: list[Dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        logger.info("[%s] 处理第 %d/%d 块", agent_name, i + 1, len(chunks))
        result = _call_agent_single(agent_name, chunk, **hints)
        if not result.get("_call_error") and not result.get("_parse_error"):
            chunk_results.append(result)

    if not chunk_results:
        return {"_call_error": f"[{agent_name}] 所有分块均推理失败"}

    if len(chunk_results) == 1:
        return chunk_results[0]

    if agent_name == "performance":
        merged = _merge_performance_by_pce(chunk_results)
    else:
        merged = _deep_merge_results(chunk_results)
    logger.info("[%s] Map-Reduce 完成, 合并 %d 块结果", agent_name, len(chunk_results))
    return merged


# ===========================================================================
# 节点函数 (Node Functions)
# ===========================================================================

def read_document_node(state: PipelineState) -> Dict[str, Any]:
    fname = state.get("doc_filename", "unknown")
    if state.get("fulltext"):
        logger.info("✔ [%s] 全文已加载 (%d 字符)", fname, len(state["fulltext"]))
        return {}
    logger.warning("⚙ [%s] fulltext 为空, 请检查输入", fname)
    return {"errors": ["fulltext 为空"]}


def _agent_node(
    agent_name: str,
    result_key: str,
    state: PipelineState,
    **hints: Any,
) -> Dict[str, Any]:
    result = _call_agent(agent_name, state, **hints)
    updates: Dict[str, Any] = {result_key: result}
    err = result.get("_parse_error") or result.get("_call_error")
    if err:
        updates["errors"] = state.get("errors", []) + [err]
    return updates


def qualification_agent_node(state: PipelineState) -> Dict[str, Any]:
    return _agent_node("qualification", "qualification_result", state)


def materials_agent_node(state: PipelineState) -> Dict[str, Any]:
    qual = state.get("qualification_result", {}) or {}
    architecture = qual.get("architecture") or "unknown"
    if architecture and architecture != "unknown":
        logger.info("[materials] 注入架构上下文: %s", architecture)
    return _agent_node(
        "materials",
        "materials_result",
        state,
        architecture_hint=architecture,
    )


# ===========================================================================
# [v4 方案A] 正则回退兜底 (Regex Fallback)
# ===========================================================================

_RE_VOC = re.compile(
    r"(?:V\s*oc|open[- ]circuit\s+voltage)"
    r"\s*(?:[=:≈~]|of\s+|was\s+|reached\s+)?\s*"
    r"([\d.]+)\s*(m?V)\b",
    re.IGNORECASE,
)
_RE_JSC = re.compile(
    r"(?:J\s*sc|short[- ]circuit\s+current(?:\s+density)?)"
    r"\s*(?:[=:≈~]|of\s+|was\s+|reached\s+)?\s*"
    r"([\d.]+)\s*(mA[\s/]*cm)",
    re.IGNORECASE,
)
_RE_FF = re.compile(
    r"(?:FF|fill\s+factor)"
    r"\s*(?:[=:≈~]|of\s+|was\s+|reached\s+)?\s*"
    r"([\d.]+)\s*(%?)",
    re.IGNORECASE,
)

_RE_TABLE_JV_ROW = re.compile(
    r"\|[^|]*?([\d.]+)\s*(?:m?V)?"
    r"\s*\|[^|]*?([\d.]+)\s*(?:mA[\s/]*cm[²2-]*)?"
    r"\s*\|[^|]*?([\d.]+)\s*%?"
    r"\s*\|[^|]*?([\d.]+)\s*%?"
    r"\s*\|",
    re.IGNORECASE,
)


def _best_regex_match(matches: list[tuple], field: str) -> Optional[str]:
    """从多个正则匹配中选择最佳值。

    策略: 优先选范围内的值; 如有多个, 选最后出现的 (靠近结论/最优值)。
    """
    if not matches:
        return None

    ranges = {
        "Voc_V": (0.1, 2.0),
        "Jsc_mA_cm2": (1.0, 45.0),
        "FF_percent": (0.15, 90.0),
    }
    lo, hi = ranges.get(field, (0, 1e9))

    valid = []
    for val_str, unit in matches:
        try:
            num = float(val_str)
        except ValueError:
            continue

        if field == "Voc_V" and unit.lower().startswith("m"):
            num = num / 1000.0
            val_str = f"{num:.4g}"
            unit = "V"

        if field == "FF_percent" and 0 < num < 1:
            num = num * 100.0
            val_str = f"{num:.1f}"

        if lo <= num <= hi:
            valid.append(f"{val_str} {unit}".strip())

    return valid[-1] if valid else None


def _regex_fallback_from_tables(fulltext: str, target_pce: Optional[float]) -> Dict[str, Optional[str]]:
    """从表格行中尝试提取与目标 PCE 最接近的完整 JV 参数行。"""
    result: Dict[str, Optional[str]] = {"Voc_V": None, "Jsc_mA_cm2": None, "FF_percent": None}
    if target_pce is None:
        return result

    best_row = None
    best_pce_diff = float("inf")

    for m in _RE_TABLE_JV_ROW.finditer(fulltext):
        try:
            voc_f = float(m.group(1))
            jsc_f = float(m.group(2))
            ff_f = float(m.group(3))
            pce_f = float(m.group(4))
        except ValueError:
            continue

        if voc_f > 10:
            voc_f = voc_f / 1000.0
        if ff_f > 1 and ff_f <= 100:
            pass
        elif 0 < ff_f < 1:
            ff_f = ff_f * 100

        if not (0.1 <= voc_f <= 2.0 and 1 <= jsc_f <= 45 and 15 <= ff_f <= 90 and 0.1 <= pce_f <= 35):
            continue

        diff = abs(pce_f - target_pce)
        if diff < best_pce_diff:
            best_pce_diff = diff
            best_row = (voc_f, jsc_f, ff_f, pce_f)

    if best_row and best_pce_diff <= target_pce * 0.10:
        voc_f, jsc_f, ff_f, _ = best_row
        result["Voc_V"] = f"{voc_f:.4g} V"
        result["Jsc_mA_cm2"] = f"{jsc_f:.4g} mA/cm2"
        result["FF_percent"] = f"{ff_f:.4g}%"
        logger.info(
            "[regex-table] 从表格行找到 JV 参数: Voc=%.3f, Jsc=%.2f, FF=%.1f (PCE差=%.2f)",
            voc_f, jsc_f, ff_f, best_pce_diff,
        )

    return result


def _regex_fallback_jv(fulltext: str, params: Dict[str, Any], target_pce: Optional[float]) -> Dict[str, Any]:
    """[v4 方案A] 对 null 的 JV 参数尝试正则直接提取。

    优先从表格行提取 (更可靠), 然后从文本关键词匹配补充。
    """
    missing_keys = [
        k for k in ("Voc_V", "Jsc_mA_cm2", "FF_percent")
        if params.get(k) is None
    ]
    if not missing_keys:
        return params

    table_results = _regex_fallback_from_tables(fulltext, target_pce)
    for key in list(missing_keys):
        if table_results.get(key):
            params[key] = table_results[key]
            missing_keys.remove(key)
            logger.info("[regex-fallback] 表格补全 %s = %s", key, table_results[key])

    if not missing_keys:
        return params

    regex_map = {
        "Voc_V": _RE_VOC,
        "Jsc_mA_cm2": _RE_JSC,
        "FF_percent": _RE_FF,
    }

    for key in missing_keys:
        regex = regex_map.get(key)
        if regex is None:
            continue
        matches = regex.findall(fulltext)
        if matches:
            best = _best_regex_match(matches, key)
            if best:
                params[key] = best
                logger.info("[regex-fallback] 文本补全 %s = %s (共 %d 个候选)", key, best, len(matches))

    return params


# ===========================================================================
# [v4 方案F] 自查式 JV Rescue — 替代 v3 简单重试
# ===========================================================================

def _get_missing_jv_info(params: Dict[str, Any]) -> tuple[list[str], Dict[str, str]]:
    """返回 (缺失字段列表, 已有字段的当前值字典)。"""
    _JV_MAP = {
        "Voc_V": "Voc",
        "Jsc_mA_cm2": "Jsc",
        "FF_percent": "FF",
    }
    missing = []
    current = {}
    for key, label in _JV_MAP.items():
        val = params.get(key)
        if val is None:
            missing.append(label)
        current[key] = str(val) if val is not None else "null"
    return missing, current


def _jv_rescue_via_llm(state: PipelineState, params: Dict[str, Any]) -> Dict[str, Any]:
    """[v4 方案F] 用自查式 prompt 专门补全缺失的 Voc/Jsc/FF。"""
    pce_val = params.get("PCE_percent")
    if pce_val is None:
        return params

    missing_labels, current_vals = _get_missing_jv_info(params)
    if not missing_labels:
        return params

    logger.info(
        "[jv-rescue] 启动自查式 JV 补全: PCE=%s, 缺失=%s",
        pce_val, missing_labels,
    )

    fulltext = state["fulltext"]
    chunks = _split_into_chunks(fulltext, LLM_MAX_CHAR_CHUNK, LLM_CHUNK_OVERLAP)

    jv_segments = _find_jv_rich_segments(fulltext)
    if jv_segments:
        context = "\n\n---\n\n".join(jv_segments)
        if len(context) > LLM_MAX_CHAR_CHUNK:
            context = context[:LLM_MAX_CHAR_CHUNK]
    elif len(chunks) == 1:
        context = chunks[0]
    else:
        context = fulltext[:LLM_MAX_CHAR_CHUNK]

    rescue_result = _call_agent_single(
        "jv_rescue",
        context,
        pce_value=str(pce_val),
        current_voc=current_vals["Voc_V"],
        current_jsc=current_vals["Jsc_mA_cm2"],
        current_ff=current_vals["FF_percent"],
        missing_params=", ".join(missing_labels),
    )

    if rescue_result.get("_call_error") or rescue_result.get("_parse_error"):
        logger.warning("[jv-rescue] LLM 调用失败: %s", rescue_result)
        return params

    filled_count = 0
    for key in ("Voc_V", "Jsc_mA_cm2", "FF_percent"):
        if params.get(key) is not None:
            continue
        rescue_val = rescue_result.get(key)
        if rescue_val is not None:
            params[key] = rescue_val
            filled_count += 1
            logger.info("[jv-rescue] 补全 %s = %s", key, rescue_val)

    pce_rescue = rescue_result.get("PCE_percent")
    if params.get("PCE_percent") is None and pce_rescue is not None:
        params["PCE_percent"] = pce_rescue

    logger.info("[jv-rescue] 完成, 共补全 %d 个字段", filled_count)
    return params


# ===========================================================================
# [v4 方案E 辅助] JV 关键词高密度区域定位 (Locate-then-Extract)
# ===========================================================================

_RE_JV_KEYWORDS = re.compile(
    r"\b(Voc|V\s*oc|Jsc|J\s*sc|FF|fill\s+factor|open[- ]circuit|short[- ]circuit"
    r"|mA/cm|mA\s*cm|photovoltaic\s+param|device\s+perform|J-V|I-V)\b",
    re.IGNORECASE,
)


def _find_jv_rich_segments(fulltext: str, window: int = 3000, min_density: int = 3) -> list[str]:
    """找到含 JV 关键词密度最高的文本窗口。

    用于 JV Rescue 时提供更聚焦的上下文，减少 LLM 的注意力稀释。
    """
    if len(fulltext) <= window:
        return [fulltext]

    scored: list[tuple[int, int, str]] = []
    half_step = window // 2

    for i in range(0, len(fulltext) - window // 2, half_step):
        segment = fulltext[i: i + window]
        density = len(_RE_JV_KEYWORDS.findall(segment))
        if density >= min_density:
            scored.append((density, i, segment))

    scored.sort(key=lambda x: x[0], reverse=True)

    selected: list[str] = []
    used_ranges: list[tuple[int, int]] = []
    for density, start, segment in scored[:3]:
        overlaps = any(
            not (start + window < us or start > ue)
            for us, ue in used_ranges
        )
        if not overlaps:
            selected.append(segment)
            used_ranges.append((start, start + window))

    return selected


# ===========================================================================
# [v3 继承] JV null 检测 + [v4] 三层恢复策略
# ===========================================================================

def _has_null_jv(result: Dict[str, Any]) -> bool:
    """检查 performance 结果的四项 JV 参数是否全部为 null。"""
    params = result.get("champion_device_params") or {}
    if not isinstance(params, dict):
        return True
    return all(
        params.get(k) is None
        for k in ("Voc_V", "Jsc_mA_cm2", "FF_percent", "PCE_percent")
    )


def _has_partial_jv(result: Dict[str, Any]) -> bool:
    """检查是否存在 PCE 但缺少至少一个 Voc/Jsc/FF。"""
    params = result.get("champion_device_params") or {}
    if not isinstance(params, dict):
        return False
    pce = params.get("PCE_percent")
    if pce is None:
        return False
    return any(
        params.get(k) is None
        for k in ("Voc_V", "Jsc_mA_cm2", "FF_percent")
    )


def performance_agent_node(state: PipelineState) -> Dict[str, Any]:
    """Performance Agent 节点 (Layer 1 核心推理)。

    JV 全 null 时由图的条件边 (should_retry_performance) 回跳本节点重跑，
    构成 LangGraph 自愈环，最多 PERF_MAX_ATTEMPTS 轮；第 2 轮起注入
    qualification 的 PCE 作为 pce_hint。Layer 2/3 兜底移至 performance_recover_node。
    """
    attempt = state.get("perf_retry_count", 0)
    qual = state.get("qualification_result") or {}
    pce_hint = qual.get("PCE")

    hints: Dict[str, Any] = {}
    if attempt > 0 and pce_hint:
        logger.info("[performance] 自愈环第 %d 轮, 注入 pce_hint=%s", attempt + 1, pce_hint)
        hints["pce_hint"] = pce_hint

    result = _agent_node("performance", "performance_result", state, **hints)
    result["perf_retry_count"] = attempt + 1
    return result


def should_retry_performance(state: PipelineState) -> str:
    """条件边: JV 全 null 且有 pce_hint 且未达最大轮数 → 回跳重跑, 否则进入恢复节点。"""
    perf = state.get("performance_result", {}) or {}
    attempt = state.get("perf_retry_count", 0)
    pce_hint = (state.get("qualification_result") or {}).get("PCE")

    if _has_null_jv(perf) and pce_hint and attempt < PERF_MAX_ATTEMPTS:
        logger.info(
            "[performance] JV 全 null, 回跳 performance_agent 重跑 (%d/%d)",
            attempt, PERF_MAX_ATTEMPTS,
        )
        return "retry"
    return "recover"


def performance_recover_node(state: PipelineState) -> Dict[str, Any]:
    """Performance 恢复节点 (自愈环出口后): Layer 2 JV Rescue + Layer 3 正则兜底。"""
    perf = state.get("performance_result", {}) or {}
    params = (perf.get("champion_device_params") or {}) if isinstance(perf, dict) else {}
    if not isinstance(params, dict):
        params = {}

    if _has_partial_jv(perf):
        logger.info("[performance] Layer 2: 启动自查式 JV Rescue")
        params = _jv_rescue_via_llm(state, dict(params))
        perf["champion_device_params"] = params

    if _has_partial_jv(perf):
        pce_num = _to_float(params.get("PCE_percent"))
        logger.info("[performance] Layer 3: 启动正则回退兜底")
        params = _regex_fallback_jv(state["fulltext"], params, pce_num)
        perf["champion_device_params"] = params

    return {"performance_result": perf}


# ---------------------------------------------------------------------------
# PCE 回填: qualification → champion_device_params
# ---------------------------------------------------------------------------

def _backfill_pce_from_qualification(
    merged: Dict[str, Any], state: PipelineState
) -> None:
    """当 Performance Agent 的 PCE 为空但 Qualification Agent 有 PCE 时，回填。"""
    params = merged.get("champion_device_params")
    if not isinstance(params, dict):
        return

    perf_pce = params.get("PCE_percent")
    if perf_pce is not None:
        return

    qual = state.get("qualification_result") or {}
    qual_pce = qual.get("PCE")
    if not qual_pce:
        return

    logger.info("PCE 回填: qualification PCE=%s → champion_device_params.PCE_percent", qual_pce)
    params["PCE_percent"] = qual_pce


# ---------------------------------------------------------------------------
# [v3 继承] Qualification-Performance PCE 交叉校验
# ---------------------------------------------------------------------------

def _crosscheck_pce(merged: Dict[str, Any], state: PipelineState) -> None:
    """比较 qualification 与 performance 的 PCE，差异过大时优先取较低值。"""
    params = merged.get("champion_device_params")
    if not isinstance(params, dict):
        return

    perf_pce = _to_float(params.get("PCE_percent"))
    if perf_pce is None:
        return

    qual = state.get("qualification_result") or {}
    qual_pce = _to_float(qual.get("PCE"))
    if qual_pce is None or qual_pce <= 0:
        return

    if perf_pce <= qual_pce:
        return

    ratio = (perf_pce - qual_pce) / qual_pce
    if ratio > 0.30:
        logger.warning(
            "PCE 交叉校验: performance=%.2f vs qualification=%.2f (偏高 %.0f%%), 采用 qualification 值",
            perf_pce, qual_pce, ratio * 100,
        )
        params["PCE_percent"] = qual.get("PCE")


def merge_results_node(state: PipelineState) -> Dict[str, Any]:
    """合并三个 Agent 的输出 + 多重校验 + 后处理。"""
    merged = merge_agent_results([
        state.get("qualification_result", {}),
        state.get("materials_result", {}),
        state.get("performance_result", {}),
    ])

    merged = _crosscheck_architecture_materials(merged)
    _backfill_pce_from_qualification(merged, state)
    _crosscheck_pce(merged, state)

    if _has_partial_jv(merged):
        pce_num = _to_float(
            (merged.get("champion_device_params") or {}).get("PCE_percent")
        )
        logger.info("[merge] 合并后仍有 partial-JV, 最终正则兜底")
        params = merged.get("champion_device_params", {})
        merged["champion_device_params"] = _regex_fallback_jv(
            state["fulltext"], params, pce_num,
        )

    merged = _postprocess_results(merged)

    logger.info("✔ 结果合并完成，共 %d 个顶层键", len(merged))
    return {"merged_result": merged}


# ===========================================================================
# [v3 继承] 架构-材料交叉校验
# ===========================================================================

_NIP_HTLS = {"spiro-ometad", "spiro-meotad", "spiro", "ptaa", "p3ht", "cuscn"}
_NIP_ETLS = {"tio2", "sno2", "zno", "cds", "nb2o5", "ceox"}
_PIN_HTLS = {"niox", "nio", "pedot:pss", "pedot", "ptaa", "meo-2pacz",
             "polytpd", "poly-tpd", "cuo", "cuox", "cu2o", "sam"}
_PIN_ETLS = {"c60", "pcbm", "pc61bm", "pc71bm", "bcp", "zno"}

_AMBIGUOUS_HTLS = _NIP_HTLS & _PIN_HTLS
_AMBIGUOUS_ETLS = _NIP_ETLS & _PIN_ETLS


def _norm_mat(name: Any) -> str:
    """标准化材料名称: 去除空格/下划线/连字符, 转小写。"""
    if not name or not isinstance(name, str):
        return ""
    return re.sub(r"[\s_\-]+", "", name).lower()


def _primary_component(normalized_name: str) -> str:
    """提取复合材料的主成分 (第一个 "/" 前的部分)。"""
    if "/" in normalized_name:
        return normalized_name.split("/")[0]
    return normalized_name


def _mat_in_set(normalized_name: str, mat_set: set) -> bool:
    """主成分匹配: 用材料的主成分与集合做精确 + 子串匹配。"""
    if not normalized_name:
        return False
    primary = _primary_component(normalized_name)
    if primary in mat_set:
        return True
    for mat in mat_set:
        if mat in primary or primary in mat:
            return True
    return False


def _is_ambiguous(normalized_name: str) -> bool:
    """检查材料是否为两栖材料（同时出现在 n-i-p 和 p-i-n 的同类集合中）。"""
    primary = _primary_component(normalized_name)
    return primary in _AMBIGUOUS_HTLS or primary in _AMBIGUOUS_ETLS


def _crosscheck_architecture_materials(merged: Dict[str, Any]) -> Dict[str, Any]:
    """如果 architecture 与 ETL/HTL 物理矛盾，自动互换 ETL/HTL。"""
    arch = _norm_mat(merged.get("architecture"))
    materials = merged.get("materials")
    if not isinstance(materials, dict):
        return merged

    htl_raw = materials.get("htl_material")
    etl_raw = materials.get("etl_material")
    htl_n = _norm_mat(htl_raw)
    etl_n = _norm_mat(etl_raw)

    if _is_ambiguous(htl_n) or _is_ambiguous(etl_n):
        logger.debug(
            "交叉校验跳过: 存在两栖材料 (HTL=%s, ETL=%s)", htl_raw, etl_raw,
        )
        return merged

    need_swap = False

    if arch in ("nip", "n-i-p"):
        if _mat_in_set(etl_n, _PIN_ETLS) and not _mat_in_set(htl_n, _PIN_HTLS):
            need_swap = True
        elif _mat_in_set(htl_n, _NIP_ETLS):
            need_swap = True
    elif arch in ("pin", "p-i-n"):
        if _mat_in_set(htl_n, _NIP_HTLS) and not _mat_in_set(etl_n, _NIP_HTLS):
            need_swap = True
        elif _mat_in_set(etl_n, _NIP_ETLS) and not _mat_in_set(htl_n, _NIP_ETLS):
            need_swap = True
        elif _mat_in_set(htl_n, _PIN_ETLS) and _mat_in_set(etl_n, _PIN_HTLS):
            need_swap = True

    if need_swap and htl_raw and etl_raw:
        logger.warning(
            "架构-材料矛盾 (%s): HTL=%s ↔ ETL=%s — 自动互换",
            arch, htl_raw, etl_raw,
        )
        materials["htl_material"] = etl_raw
        materials["etl_material"] = htl_raw

    return merged


# ===========================================================================
# [v3 继承 + v4 增强] 后处理
# ===========================================================================

_ABSORBER_SUBS = [
    (re.compile(r"CH3NH3", re.IGNORECASE), "MA"),
    (re.compile(r"HC\(NH2\)2", re.IGNORECASE), "FA"),
    (re.compile(r"methylammonium", re.IGNORECASE), "MA"),
    (re.compile(r"formamidinium", re.IGNORECASE), "FA"),
]

_DEPOSITION_NORMALIZE: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?:one[- ]step|two[- ]step|multi[- ]step|sequential)\s+", re.IGNORECASE), ""),
    (re.compile(r"anti[- ]?solvent[- ]?assisted\s+", re.IGNORECASE), ""),
    (re.compile(r"spin[- ]?coat(?:ing|ed)?", re.IGNORECASE), "Spin-coating"),
    (re.compile(r"(?:thermal |vacuum |co-|flash )?evaporat(?:ion|ed)", re.IGNORECASE), "Evaporation"),
    (re.compile(r"dual[- ]?source\s+vapor\s+deposition", re.IGNORECASE), "Evaporation"),
    (re.compile(r"doctor[- ]?blad(?:ing|ed)", re.IGNORECASE), "Doctor-blading"),
    (re.compile(r"blade[- ]?coat(?:ing|ed)", re.IGNORECASE), "Doctor-blading"),
    (re.compile(r"slot[- ]?die(?:\s+coat(?:ing|ed))?", re.IGNORECASE), "Slot-die coating"),
    (re.compile(r"spray[- ]?coat(?:ing|ed)", re.IGNORECASE), "Spray-coating"),
    (re.compile(r"electro[- ]?spray(?:ing)?", re.IGNORECASE), "Spray-coating"),
    (re.compile(r"inkjet[- ]?print(?:ing|ed)?", re.IGNORECASE), "Inkjet printing"),
    (re.compile(r"screen[- ]?print(?:ing|ed)?", re.IGNORECASE), "Screen printing"),
    (re.compile(r"dip[- ]?coat(?:ing|ed)?", re.IGNORECASE), "Dip-coating"),
    (re.compile(r"chemical\s+bath\s+deposition|cbd", re.IGNORECASE), "Dip-coating"),
    (re.compile(r"electro[- ]?deposit(?:ion|ed)?", re.IGNORECASE), "Electrodeposition"),
    (re.compile(r"sputter(?:ing|ed)?|rf\s+sputtering", re.IGNORECASE), "Sputtering"),
    (re.compile(r"\bALD\b|atomic\s+layer\s+deposition", re.IGNORECASE), "ALD"),
    (re.compile(r"\bCVD\b|chemical\s+vap(?:or|our)\s+deposition", re.IGNORECASE), "CVD"),
    (re.compile(r"\bPLD\b|pulsed\s+laser\s+deposition", re.IGNORECASE), "PLD"),
    (re.compile(r"solution[- ]?process(?:ed|ing)?|solution\s+(?:deposition|casting)", re.IGNORECASE), "Spin-coating"),
]


def _normalize_deposition_method(raw: Any) -> Optional[str]:
    """将模型输出的沉积方法标准化为评估期望的规范术语。"""
    if not raw or not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s:
        return None

    for pattern, replacement in _DEPOSITION_NORMALIZE:
        m = pattern.search(s)
        if m:
            if replacement == "":
                s = pattern.sub("", s).strip()
            else:
                return replacement

    return raw.strip()


_JV_RANGES = {
    "Voc_V":       (0.1,  2.0),
    "Jsc_mA_cm2":  (1.0,  45.0),
    "FF_percent":  (0.15, 90.0),
    "PCE_percent": (0.1,  35.0),
}

_RE_ERROR_BAR = re.compile(r"([-+]?\d*\.?\d+)\s*[±+\-/]\s*\d*\.?\d+")
_RE_UNIT_MV = re.compile(r"([\d.]+)\s*m[Ve]V?\b", re.IGNORECASE)


def _extract_pure_number(val: Any) -> Optional[float]:
    """从带单位/误差的字符串中提取纯数值。"""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    s = re.sub(r"[%％]", "", s)
    m_err = _RE_ERROR_BAR.search(s)
    if m_err:
        try:
            return float(m_err.group(1))
        except ValueError:
            pass
    m = re.search(r"[-+]?\d*\.?\d+", s)
    return float(m.group()) if m else None


def _convert_mv_to_v(val: Any) -> Any:
    """将 mV 单位的值转换为 V。保留字符串格式。"""
    if not isinstance(val, str):
        return val
    m = _RE_UNIT_MV.search(val)
    if m:
        try:
            num = float(m.group(1))
            if num > 10:
                converted = num / 1000.0
                return f"{converted:.4g} V"
        except ValueError:
            pass
    return val


def _postprocess_results(merged: Dict[str, Any]) -> Dict[str, Any]:
    """数值标准化、范围校验、absorber 标准化、沉积方法标准化。"""

    params = merged.get("champion_device_params")
    if isinstance(params, dict):
        voc_raw = params.get("Voc_V")
        if voc_raw is not None:
            converted = _convert_mv_to_v(voc_raw)
            if converted != voc_raw:
                logger.info("Voc 单位转换: %s → %s", voc_raw, converted)
                params["Voc_V"] = converted

        for key in ("Voc_V", "Jsc_mA_cm2", "FF_percent", "PCE_percent"):
            raw = params.get(key)
            num = _extract_pure_number(raw)
            if num is None:
                continue

            if key == "Voc_V" and num > 100:
                num = num / 1000.0

            if key == "FF_percent" and 0 < num < 1:
                num = num * 100.0

            lo, hi = _JV_RANGES[key]
            if not (lo <= num <= hi):
                logger.warning(
                    "数值超范围: %s = %.4f (范围 %.1f-%.1f), 置 null",
                    key, num, lo, hi,
                )
                params[key] = None
                continue

    materials = merged.get("materials")
    if isinstance(materials, dict):
        absorber = materials.get("absorber_composition")
        if isinstance(absorber, str) and absorber.strip():
            for pattern, replacement in _ABSORBER_SUBS:
                absorber = pattern.sub(replacement, absorber)
            absorber = re.sub(r"\s+", "", absorber)
            materials["absorber_composition"] = absorber

    fabrication = merged.get("fabrication")
    if isinstance(fabrication, dict):
        dep_raw = fabrication.get("deposition_method")
        if dep_raw:
            dep_norm = _normalize_deposition_method(dep_raw)
            if dep_norm and dep_norm != dep_raw:
                logger.info("沉积方法标准化: %s → %s", dep_raw, dep_norm)
            fabrication["deposition_method"] = dep_norm

    return merged


# ===========================================================================
# 构建 LangGraph 工作流
# ===========================================================================

def build_graph() -> StateGraph:
    graph = StateGraph(PipelineState)

    graph.add_node("read_document",       read_document_node)
    graph.add_node("qualification_agent", qualification_agent_node)
    graph.add_node("materials_agent",     materials_agent_node)
    graph.add_node("performance_agent",   performance_agent_node)
    graph.add_node("performance_recover", performance_recover_node)
    graph.add_node("merge_results",       merge_results_node)

    graph.set_entry_point("read_document")
    graph.add_edge("read_document",       "qualification_agent")
    graph.add_edge("qualification_agent", "materials_agent")
    graph.add_edge("materials_agent",     "performance_agent")

    # Performance 自愈环: JV 全 null 且未达最大轮数时回跳 performance_agent
    graph.add_conditional_edges(
        "performance_agent",
        should_retry_performance,
        {
            "retry":   "performance_agent",
            "recover": "performance_recover",
        },
    )

    graph.add_edge("performance_recover", "merge_results")
    graph.add_edge("merge_results",       END)

    return graph.compile()


# ===========================================================================
# 执行入口
# ===========================================================================

def run_pipeline(fulltext: str, doc_filename: str = "unknown") -> Dict[str, Any]:
    app = build_graph()
    initial_state: Dict[str, Any] = {
        "doc_filename": doc_filename,
        "fulltext": fulltext,
        "qualification_result": {},
        "materials_result": {},
        "performance_result": {},
        "merged_result": {},
        "errors": [],
        "perf_retry_count": 0,
    }
    return app.invoke(initial_state)


def run_batch(
    chunks_path: str,
    output_dir: str,
    output_jsonl: str = DEFAULT_OUTPUT_JSONL,
) -> list[Dict[str, Any]]:
    """批量处理: 读取 chunks.json → 按论文分组 → 逐篇提取 → 写入单一 JSONL。"""
    papers = load_chunks(chunks_path)
    out_path = (PROJECT_ROOT / output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path / output_jsonl
    logger.info("输出目录: %s", out_path)
    logger.info("合并输出 (JSONL): %s", jsonl_path)

    all_results: list[Dict[str, Any]] = []

    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for idx, (source, fulltext) in enumerate(sorted(papers.items()), 1):
            logger.info("-" * 60)
            logger.info("[%d/%d] 处理论文: %s", idx, len(papers), source)
            logger.info("-" * 60)

            if not fulltext.strip():
                logger.warning("跳过空文本: %s", source)
                continue

            final = run_pipeline(fulltext=fulltext, doc_filename=source)
            all_results.append(final)

            save_payload = {
                "source_file": source,
                "merged_result": final.get("merged_result", {}),
                "qualification_result": final.get("qualification_result", {}),
                "materials_result": final.get("materials_result", {}),
                "performance_result": final.get("performance_result", {}),
                "errors": final.get("errors", []),
            }
            jf.write(json.dumps(save_payload, ensure_ascii=False) + "\n")
            jf.flush()
            logger.info("✔ 已写入 JSONL 第 %d 行: %s", len(all_results), source)

    logger.info("=" * 60)
    logger.info(
        "全部完成！共处理 %d / %d 篇文献 → %s",
        len(all_results), len(papers), jsonl_path,
    )
    logger.info("=" * 60)
    return all_results


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="钙钛矿太阳能电池论文 — 多 Agent 结构化数据提取流水线 (API v4)"
    )
    parser.add_argument(
        "--chunks-path", default=DEFAULT_CHUNKS_PATH,
        help=f"chunks.json 路径 (默认: {DEFAULT_CHUNKS_PATH})",
    )
    parser.add_argument(
        "--output-dir", default=DEFAULT_OUTPUT_DIR,
        help=f"输出目录 (默认: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--output-jsonl", default=DEFAULT_OUTPUT_JSONL,
        help=f"合并结果文件名 (默认: {DEFAULT_OUTPUT_JSONL})",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="LLM API Key (覆盖 .env 中的配置)",
    )
    parser.add_argument(
        "--api-base-url", default=None,
        help="API Base URL (覆盖 .env 中的配置)",
    )
    parser.add_argument(
        "--model", default=None,
        help="模型名称 (覆盖 .env 中的配置)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.api_key:
        API_KEY = args.api_key
    if args.api_base_url:
        API_BASE_URL = args.api_base_url
    if args.model:
        API_MODEL = args.model

    logger.info("=" * 60)
    logger.info("钙钛矿太阳能电池论文 — 多 Agent 数据提取流水线 (API v4)")
    logger.info("模型: %s | API: %s", API_MODEL, API_BASE_URL)
    logger.info("=" * 60)

    _get_client()

    results = run_batch(
        chunks_path=args.chunks_path,
        output_dir=args.output_dir,
        output_jsonl=args.output_jsonl,
    )

    for r in results:
        fname = r.get("doc_filename", "unknown")
        print(f"\n{'=' * 60}")
        print(f"===  [{fname}] 合并结果  ===")
        print("=" * 60)
        print(json.dumps(r.get("merged_result", {}), indent=2, ensure_ascii=False))
        if r.get("errors"):
            print(f"\n⚠  [{fname}] 错误:")
            for e in r["errors"]:
                print(f"   - {e}")
