"""
科学文献 Markdown 预处理器
==========================
移除 Introduction / Conclusion / References / Acknowledgements 等
与材料数据提取无关的章节，只保留核心内容 (实验方法、结果与讨论等)。

适配格式:
  - Markdown # 标题:  #### Introduction, ### 1. Introduction
  - 编号节:           1. Introduction, 4. Conclusion
  - 全大写:           INTRODUCTION, REFERENCES
  - ACS ■ 前缀:       # ■ [INTRODUCTION], # ■ [REFERENCES]
  - 独立行:           Background, Results, Conclusions, Acknowledgements

用法:
  python -m pvks.extraction.preprocess markdown --input-dir data/evaluation_markdown --output-dir data/evaluation_markdown_cleaned
  python -m pvks.extraction.preprocess chunks --input-json data/evaluation_chunks/chunks/chunks.json --output-json data/evaluation_chunks/chunks/chunks_cleaned.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ======================================================================
# 章节分类规则
# ======================================================================

# 需要移除的章节关键词 (小写匹配)
_REMOVE_KEYWORDS: List[str] = [
    "introduction",
    "background",
    "conclusion",
    "conclusions",
    "reference",
    "references",
    "bibliography",
    "notes and references",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "author information",
    "author contributions",
    "author contribution",
    "author details",
    "authors' contributions",
    "associated content",
    "supporting information",
    "supplemental information",
    "supplementary",
    "conflicts of interest",
    "conflict of interest",
    "competing interests",
]

# 需要保留的章节关键词 (优先级高于 REMOVE)
_KEEP_KEYWORDS: List[str] = [
    "result",
    "results",
    "results and discussion",
    "discussion",
    "experimental",
    "experiment",
    "experimental section",
    "experimental sections",
    "experimental procedures",
    "methods",
    "method",
    "materials and methods",
    "device fabrication",
    "fabrication",
    "characterization",
    "photovoltaic",
    "film preparation",
    "synthesis",
    "measurements",
]


def _normalize_header(text: str) -> str:
    """将标题文本标准化为小写纯文本，便于关键词匹配。"""
    s = text.lower().strip()
    # 剥离 markdown # 前缀
    s = re.sub(r"^#+\s*", "", s)
    # 剥离 ACS ■ 前缀和方括号
    s = re.sub(r"[■▪●•]", "", s)
    s = s.replace("[", "").replace("]", "")
    # 剥离编号前缀: "1.", "2.1.", "3.2.1"
    s = re.sub(r"^\d+(\.\d+)*\.?\s*", "", s)
    # 剥离常见装饰
    s = s.replace("*", "").replace("_", " ").replace("#", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _classify_header(normalized: str) -> str:
    """将标准化后的标题分类为 'keep' / 'remove' / 'unknown'。"""
    if not normalized:
        return "unknown"

    # 先检查 KEEP (更具体)
    for kw in _KEEP_KEYWORDS:
        if kw in normalized or normalized in kw:
            return "keep"

    # 再检查 REMOVE
    for kw in _REMOVE_KEYWORDS:
        if kw in normalized or normalized in kw:
            return "remove"

    # "summary" 精确匹配: 仅当标题恰好是 "summary" 时才删除,
    # 避免误删 "summary and outlook" 等综述章节
    if normalized == "summary":
        return "remove"

    return "unknown"


# ======================================================================
# 章节边界检测
# ======================================================================

# 匹配 markdown # 标题
_RE_MD_HEADER = re.compile(r"^(#{1,6})\s+(.+)$")

# 匹配编号章节 (仅顶层: "1. Introduction", 不匹配 "2.1. xxx")
_RE_NUMBERED = re.compile(r"^(\d+)\.\s+([A-Z].{2,60})$")

# 匹配全大写独立行 (至少 4 个字母字符)
_RE_ALL_CAPS = re.compile(r"^([A-Z][A-Z\s&]{3,60})$")

# 匹配 ACS ■ 格式: # ■ INTRODUCTION 或 # ■ [REFERENCES]
_RE_ACS_SECTION = re.compile(r"^#+\s*[■▪●•]\s*\[?(.+?)\]?\s*$")

# 匹配独立行标题 (首字母大写, 1-5 个单词, 无标点结尾)
_RE_STANDALONE = re.compile(r"^([A-Z][a-z]+(?:\s+[A-Za-z'']+){0,4})\s*$")


def _detect_header(line: str) -> Tuple[bool, str]:
    """检测一行是否为章节标题。

    返回 (is_header, normalized_title)
    """
    stripped = line.strip()
    if not stripped or len(stripped) < 3:
        return False, ""

    # 1) ACS ■ 格式
    m = _RE_ACS_SECTION.match(stripped)
    if m:
        return True, _normalize_header(m.group(1))

    # 2) Markdown # 标题
    m = _RE_MD_HEADER.match(stripped)
    if m:
        title = m.group(2).strip()
        norm = _normalize_header(title)
        if len(norm) < 3 or "doi:" in norm or "http" in norm:
            return False, ""
        return True, norm

    # 3) 编号章节
    m = _RE_NUMBERED.match(stripped)
    if m:
        return True, _normalize_header(m.group(2))

    # 4) 全大写行
    m = _RE_ALL_CAPS.match(stripped)
    if m:
        norm = _normalize_header(m.group(1))
        return True, norm

    # 5) 独立行标题
    m = _RE_STANDALONE.match(stripped)
    if m:
        norm = _normalize_header(m.group(1))
        return True, norm

    return False, ""


# ======================================================================
# 核心处理逻辑
# ======================================================================

def clean_markdown(text: str, filename: str = "") -> str:
    """移除文献 Markdown 中的非核心章节。

    保留: 摘要/Abstract、实验方法、结果与讨论、标题和元信息
    移除: Introduction, Conclusion, References, Acknowledgements 等
    """
    lines = text.split("\n")
    result_lines: List[str] = []
    current_section = "unknown"  # 当前处于哪种章节
    removed_sections: List[str] = []

    for line in lines:
        is_header, norm_title = _detect_header(line)

        if is_header:
            classification = _classify_header(norm_title)
            if classification == "remove":
                current_section = "remove"
                removed_sections.append(norm_title)
                continue
            elif classification == "keep":
                current_section = "keep"
                result_lines.append(line)
                continue
            else:
                current_section = "unknown"
                result_lines.append(line)
                continue

        # 非标题行: 根据当前章节状态决定保留/跳过
        if current_section == "remove":
            continue
        else:
            result_lines.append(line)

    cleaned = "\n".join(result_lines)

    # 压缩连续空行 (超过 2 行合并为 2 行)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip()

    if removed_sections:
        logger.info("[%s] 移除章节: %s", filename or "unknown",
                    ", ".join(removed_sections))

    original_len = len(text)
    cleaned_len = len(cleaned)
    reduction = (1 - cleaned_len / original_len) * 100 if original_len > 0 else 0

    if reduction > 70 and original_len > 5000:
        logger.warning(
            "[%s] 疑似过度删除 (%.1f%%), 回退到仅截断 References",
            filename or "unknown", reduction,
        )
        ref_match = re.search(
            r"\n\s*(?:References|Bibliography|REFERENCES|参考文献)\s*\n",
            text, re.IGNORECASE,
        )
        if ref_match and ref_match.start() > 500:
            cleaned = text[:ref_match.start()].strip()
        else:
            cleaned = text.strip()
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned_len = len(cleaned)
        reduction = (1 - cleaned_len / original_len) * 100 if original_len > 0 else 0

    logger.info("[%s] %d → %d 字符 (减少 %.1f%%)",
                filename or "unknown", original_len, cleaned_len, reduction)

    return cleaned


# ======================================================================
# 批量处理
# ======================================================================

def process_markdown_dir(input_dir: Path, output_dir: Path) -> None:
    """批量处理一个目录中的所有 .md 文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_files = sorted(input_dir.glob("*.md"))

    if not md_files:
        logger.warning("目录中没有找到 .md 文件: %s", input_dir)
        return

    logger.info("共 %d 个 .md 文件待处理", len(md_files))
    total_original = 0
    total_cleaned = 0

    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        total_original += len(text)
        cleaned = clean_markdown(text, filename=md_file.name)
        total_cleaned += len(cleaned)
        out_file = output_dir / md_file.name
        out_file.write_text(cleaned, encoding="utf-8")

    reduction = (1 - total_cleaned / total_original) * 100 if total_original > 0 else 0
    logger.info("=" * 60)
    logger.info("全部完成! %d 个文件, 总计 %d → %d 字符 (减少 %.1f%%)",
                len(md_files), total_original, total_cleaned, reduction)


def process_chunks_json(input_path: Path, output_path: Path) -> None:
    """处理 chunks.json: 对每个 chunk 的 text 字段做清洗。"""
    with open(input_path, encoding="utf-8") as f:
        chunks = json.load(f)

    logger.info("共 %d 个 chunks 待处理", len(chunks))
    total_original = 0
    total_cleaned = 0

    for chunk in chunks:
        text = chunk.get("text", "")
        source = chunk.get("metadata", {}).get("source", "")
        total_original += len(text)
        cleaned = clean_markdown(text, filename=source)
        total_cleaned += len(cleaned)
        chunk["text"] = cleaned

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    reduction = (1 - total_cleaned / total_original) * 100 if total_original > 0 else 0
    logger.info("=" * 60)
    logger.info("全部完成! %d 个 chunks, 总计 %d → %d 字符 (减少 %.1f%%)",
                len(chunks), total_original, total_cleaned, reduction)
    logger.info("输出: %s", output_path)


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="科学文献 Markdown 预处理: 移除 Introduction / Conclusion / References 等章节",
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # 子命令: markdown 目录
    p_md = sub.add_parser("markdown", help="处理 .md 文件目录")
    p_md.add_argument("--input-dir", required=True, help="输入 .md 目录")
    p_md.add_argument("--output-dir", required=True, help="输出 .md 目录")

    # 子命令: chunks.json
    p_ch = sub.add_parser("chunks", help="处理 chunks.json")
    p_ch.add_argument("--input-json", required=True, help="输入 chunks.json")
    p_ch.add_argument("--output-json", required=True, help="输出 chunks_cleaned.json")

    args = parser.parse_args()

    if args.mode == "markdown":
        process_markdown_dir(Path(args.input_dir), Path(args.output_dir))
    elif args.mode == "chunks":
        process_chunks_json(Path(args.input_json), Path(args.output_json))


if __name__ == "__main__":
    main()
