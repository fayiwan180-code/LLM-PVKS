"""
命令行交互式对话界面
====================
终端环境下的多轮对话入口。

用法:
    python -m pvks.qa.cli
    python -m pvks.qa.cli --model-path models/Qwen2.5-14B-Instruct --no-bnb-4bit

内置命令:
    /clear  — 清空对话记忆
    /save   — 保存对话历史到 JSON 文件
    /stats  — 显示系统状态
    /quit   — 退出
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="钙钛矿太阳能电池专家对话系统 (CLI)")

    p.add_argument("--model-path", default="models/Qwen2.5-14B-Instruct")
    p.add_argument("--adapter-path", default="lora_output/final_adapter")
    p.add_argument("--chunks-path", default="data/papers_chunks/chunks.json")
    p.add_argument("--embedding-model", default="models/bge-m3")
    p.add_argument("--reranker-model", default="models/bge-reranker-v2-m3")

    p.add_argument("--use-bnb-4bit", action="store_true", default=True)
    p.add_argument("--no-bnb-4bit", dest="use_bnb_4bit", action="store_false")

    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--memory-window", type=int, default=3)
    p.add_argument("--rag-top-n", type=int, default=8)
    p.add_argument("--rag-alpha", type=float, default=0.6)

    p.add_argument("--rebuild-index", action="store_true",
                   help="强制重建 RAG 索引")

    return p.parse_args()


def save_history(chat_engine):
    """保存对话历史到 JSON 文件。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = PROJECT_ROOT / f"chat_history_{ts}.json"
    data = {
        "timestamp": ts,
        "turns": [
            {"user": u, "assistant": a}
            for u, a in chat_engine.memory.history
        ],
        "summary": chat_engine.memory.summary,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n对话已保存至: {save_path}")


def print_rag_sources(rag_results, chat_engine):
    """打印 RAG 检索来源（统一使用论文标题）。"""
    if not rag_results:
        return
    print("\n--- 参考文献 ---")
    for i, r in enumerate(rag_results, 1):
        source = r.get("metadata", {}).get("source", "unknown")
        score = r.get("score", 0)
        title = chat_engine.get_paper_title(source)
        print(f"  [{i}] {title}  (score: {score:.3f})")
    print("----------------")


def main():
    args = parse_args()

    from pvks.qa.chat import ExpertChat

    print("=" * 60)
    print("  钙钛矿太阳能电池专家对话系统")
    print("=" * 60)
    print("正在加载模型和索引，请稍候...\n")

    chat = ExpertChat(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        chunks_path=args.chunks_path,
        use_bnb_4bit=args.use_bnb_4bit,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        memory_window=args.memory_window,
        rag_top_n=args.rag_top_n,
        rag_alpha=args.rag_alpha,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
    )

    chat.load_model()
    chat.build_index(force_rebuild=args.rebuild_index)

    print("\n模型和索引加载完成！")
    print("输入问题开始对话，输入 /quit 退出。")
    print("可用命令: /clear /save /stats /quit\n")

    while True:
        try:
            user_input = input("用户> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd == "/quit":
                print("再见！")
                break
            elif cmd == "/clear":
                chat.clear_memory()
                print("对话记忆已清空。\n")
                continue
            elif cmd == "/save":
                save_history(chat)
                continue
            elif cmd == "/stats":
                stats = chat.get_stats()
                print("\n--- 系统状态 ---")
                for k, v in stats.items():
                    print(f"  {k}: {v}")
                print("----------------\n")
                continue
            else:
                print(f"未知命令: {cmd}\n")
                continue

        result = chat.chat(user_input)

        if result["rewritten_query"] != user_input:
            print(f"[改写] {result['rewritten_query']}")

        print_rag_sources(result["rag_results"], chat)
        print(f"\n助手> {result['response']}\n")


if __name__ == "__main__":
    main()
