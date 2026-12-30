"""
数据准备: chunks.json + deepseek-chat JSONL → SFT 训练数据
============================================================
将论文原文 (从 chunks.json 按 source 拼接) 与 DeepSeek-chat 的结构化提取结果
配对, 生成可直接用于 LoRA 微调的 JSONL 训练集。

用法:
    python -m pvks.training.prepare \
        --chunks-path data/papers_chunks/chunks.json \
        --results-path results/extracted.jsonl \
        --output-dir data_sft \
        --max-input-chars 16000 \
        --val-ratio 0.1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── 合并后的结构化提取指令 (供 SFT 使用) ───────────────────────────
SYSTEM_PROMPT = """\
You are a structured data extraction agent for perovskite solar cell research papers.
Extract the following information and return ONLY a valid JSON object.

RULES:
1. Return ONLY valid JSON starting with { and ending with }.
2. Set missing values to null. Never use "N/A" or "".
3. Do not perform calculations or unit conversions. Extract exact values.

ARCHITECTURE:
- Determine from device stack: ETL on transparent conductor → n-i-p; HTL on transparent conductor → p-i-n.
- Output one of: "n-i-p", "p-i-n", "other", or null.

CHAMPION DEVICE:
- Extract Voc, Jsc, FF, PCE for the device with HIGHEST PCE from THIS paper's OWN work.
- Voc: 0.3–1.3 V, Jsc: 5–30 mA/cm2, FF: 30–85%, PCE: 1–30%.

Return this JSON format:
{
  "objective": "<research objective | null>",
  "architecture": "<n-i-p | p-i-n | other | null>",
  "PCE": "<highest PCE with unit | null>",
  "materials": {
    "absorber_composition": "<formula | null>",
    "absorber_additives": ["<additive>"],
    "htl_material": "<HTL | null>",
    "htl_dopants": ["<dopant>"],
    "etl_material": "<ETL | null>",
    "electrode_material": "<electrode | null>"
  },
  "fabrication": {
    "deposition_method": "<method | null>",
    "annealing_parameters": "<temp and time | null>",
    "anti_solvent_process": "<anti-solvent | null>"
  },
  "champion_device_params": {
    "Voc_V": "<value with unit | null>",
    "Jsc_mA_cm2": "<value with unit | null>",
    "FF_percent": "<value with unit | null>",
    "PCE_percent": "<value with unit | null>"
  },
  "stability": {
    "mpp_stability_summary": "<summary | null>",
    "thermal_stability_summary": "<summary | null>"
  },
  "mechanism": {
    "performance_improvement_reason": "<reason | null>",
    "carrier_dynamics_change_trpl": "<TRPL summary | null>",
    "stability_enhancement_mechanism": "<reason | null>"
  }
}"""


def load_papers_from_chunks(chunks_path: str) -> Dict[str, str]:
    """读取 chunks.json, 按 metadata.source 拼接为完整论文文本。"""
    fp = (PROJECT_ROOT / chunks_path).resolve()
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

    return papers


def load_results(results_path: str) -> Dict[str, Dict]:
    """读取 JSONL 结果, 按 source_file 索引。"""
    fp = (PROJECT_ROOT / results_path).resolve()
    results: Dict[str, Dict] = {}
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            src = record.get("source_file", "")
            if src:
                results[src] = record
    return results


def strip_sources(obj: Any) -> Any:
    """递归移除 _sources 字段以节省 token。"""
    if isinstance(obj, dict):
        return {k: strip_sources(v) for k, v in obj.items() if k != "_sources"}
    if isinstance(obj, list):
        return [strip_sources(item) for item in obj]
    return obj


def build_training_sample(
    paper_text: str,
    merged_result: Dict,
    max_input_chars: int,
) -> Dict[str, str]:
    """构造一条 SFT 训练样本。"""
    cleaned = strip_sources(merged_result)
    completion = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))

    if len(paper_text) > max_input_chars:
        paper_text = paper_text[:max_input_chars] + "\n\n[... truncated ...]"

    prompt = f"{SYSTEM_PROMPT}\n\nText:\n```{paper_text}```"

    return {"prompt": prompt, "completion": completion}


def parse_args():
    parser = argparse.ArgumentParser(description="准备 SFT 训练数据")
    parser.add_argument(
        "--chunks-path",
        default="data/papers_chunks/chunks.json",
        help="chunks.json 路径",
    )
    parser.add_argument(
        "--results-path",
        default="results/extracted.jsonl",
        help="结构化提取结果 JSONL",
    )
    parser.add_argument(
        "--output-dir",
        default="data_sft",
        help="输出目录",
    )
    parser.add_argument(
        "--max-input-chars",
        type=int,
        default=16000,
        help="论文文本最大字符数 (超出截断)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="验证集比例",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    print(f"加载论文文本: {args.chunks_path}")
    papers = load_papers_from_chunks(args.chunks_path)
    print(f"  共 {len(papers)} 篇论文")

    print(f"加载提取结果: {args.results_path}")
    results = load_results(args.results_path)
    print(f"  共 {len(results)} 条结果")

    # 配对
    samples: List[Dict[str, str]] = []
    matched = 0
    skipped_no_paper = 0
    skipped_no_result = 0
    skipped_errors = 0

    for source_file, record in results.items():
        if source_file not in papers:
            skipped_no_paper += 1
            continue

        merged = record.get("merged_result")
        if not merged:
            skipped_no_result += 1
            continue

        errors = record.get("errors", [])
        if errors:
            skipped_errors += 1
            continue

        paper_text = papers[source_file]
        sample = build_training_sample(paper_text, merged, args.max_input_chars)
        samples.append(sample)
        matched += 1

    print(f"\n配对统计:")
    print(f"  成功配对:    {matched}")
    print(f"  未找到论文:  {skipped_no_paper}")
    print(f"  无结果:      {skipped_no_result}")
    print(f"  有错误跳过:  {skipped_errors}")

    # 打乱并拆分 train/val
    random.shuffle(samples)
    n_val = max(1, int(len(samples) * args.val_ratio))
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    # 写出
    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in [("train", train_samples), ("val", val_samples)]:
        fp = out_dir / f"{split_name}.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for s in split_data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"写入 {fp} — {len(split_data)} 条")

    # 统计 token 长度分布 (粗估: 1 token ≈ 4 chars)
    prompt_lens = [len(s["prompt"]) // 4 for s in samples]
    comp_lens = [len(s["completion"]) // 4 for s in samples]
    total_lens = [p + c for p, c in zip(prompt_lens, comp_lens)]

    print(f"\nToken 长度估算 (1 token ≈ 4 chars):")
    print(f"  Prompt:     min={min(prompt_lens)}, max={max(prompt_lens)}, "
          f"median={sorted(prompt_lens)[len(prompt_lens)//2]}")
    print(f"  Completion: min={min(comp_lens)}, max={max(comp_lens)}, "
          f"median={sorted(comp_lens)[len(comp_lens)//2]}")
    print(f"  Total:      min={min(total_lens)}, max={max(total_lens)}, "
          f"median={sorted(total_lens)[len(total_lens)//2]}")

    pct_over_4k = sum(1 for t in total_lens if t > 4096) / len(total_lens) * 100
    pct_over_8k = sum(1 for t in total_lens if t > 8192) / len(total_lens) * 100
    print(f"  > 4096 tokens: {pct_over_4k:.1f}%")
    print(f"  > 8192 tokens: {pct_over_8k:.1f}%")


if __name__ == "__main__":
    main()
