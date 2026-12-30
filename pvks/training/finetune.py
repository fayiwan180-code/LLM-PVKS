"""
LoRA 微调 Qwen2.5-14B-Instruct
================================
基于 DeepSeek-chat 蒸馏数据, 对 Qwen2.5-14B-Instruct 进行 LoRA SFT,
使其具备钙钛矿太阳能电池论文的结构化数据提取能力。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ═══════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════

class SFTDataset(Dataset):
    """Completion-only SFT 数据集: prompt 部分 label=-100, completion 部分计算 loss。"""

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_seq_length: int = 4096,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.samples: List[Dict[str, str]] = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

        logger.info("加载 %d 条样本 from %s", len(self.samples), data_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        prompt = sample["prompt"]
        completion = sample["completion"]

        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)

        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            eos_id = self.tokenizer.pad_token_id

        input_ids = prompt_ids + completion_ids + [eos_id]

        if len(input_ids) > self.max_seq_length:
            # 优先截断 prompt (保留论文后半段 + 完整 completion)
            max_prompt = self.max_seq_length - len(completion_ids) - 1
            if max_prompt < 256:
                # completion 太长, 两边都截
                max_prompt = 256
                max_comp = self.max_seq_length - max_prompt - 1
                completion_ids = completion_ids[:max_comp]
            prompt_ids = prompt_ids[:max_prompt]
            input_ids = prompt_ids + completion_ids + [eos_id]

        prompt_len = len(prompt_ids)
        labels = [-100] * prompt_len + completion_ids + [eos_id]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class PaddingCollator:
    """动态 padding 到 batch 内最大长度。"""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(f["input_ids"].size(0) for f in features)

        input_ids_list = []
        labels_list = []
        attention_mask_list = []

        for f in features:
            pad_len = max_len - f["input_ids"].size(0)
            input_ids_list.append(
                torch.cat([f["input_ids"], torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
            )
            labels_list.append(
                torch.cat([f["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
            )
            attention_mask_list.append(
                torch.cat([f["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
            )

        return {
            "input_ids": torch.stack(input_ids_list),
            "labels": torch.stack(labels_list),
            "attention_mask": torch.stack(attention_mask_list),
        }


# ═══════════════════════════════════════════════════════════════════
# 模型加载与 LoRA 配置
# ═══════════════════════════════════════════════════════════════════

def discover_target_modules(model) -> List[str]:
    """自动发现 attention projection 层名称。"""
    target_names = set()
    for name, _ in model.named_modules():
        basename = name.split(".")[-1]
        if basename in ("q_proj", "k_proj", "v_proj", "o_proj"):
            target_names.add(basename)
    if not target_names:
        logger.warning("未自动发现 attention projection, 回退到默认名称")
        target_names = {"q_proj", "k_proj", "v_proj", "o_proj"}
    return sorted(target_names)


def load_model_and_tokenizer(args):
    """加载 Qwen2.5-14B-Instruct 模型和 tokenizer, 配置 LoRA。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    model_dir = (PROJECT_ROOT / args.model_path).resolve()
    logger.info("模型目录: %s", model_dir)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 模型加载
    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
    }

    if args.use_bnb_4bit:
        from transformers import BitsAndBytesConfig
        logger.info("使用 bitsandbytes NF4 4-bit 量化加载")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["quantization_config"] = bnb_config
    else:
        logger.info("使用 BF16 全精度加载 (需要 ~28GB 显存仅用于权重)")

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)

    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False

    # 发现 target modules
    target_modules = discover_target_modules(model)
    logger.info("LoRA target modules: %s", target_modules)

    # LoRA 配置
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        modules_to_save=None,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        logger.info("Gradient checkpointing 已启用")

    return model, tokenizer


# ═══════════════════════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════════════════════

def train(args):
    from transformers import TrainingArguments, Trainer

    model, tokenizer = load_model_and_tokenizer(args)

    data_dir = PROJECT_ROOT / args.data_dir
    train_dataset = SFTDataset(
        str(data_dir / "train.jsonl"), tokenizer, args.max_seq_length
    )
    val_dataset = SFTDataset(
        str(data_dir / "val.jsonl"), tokenizer, args.max_seq_length
    )
    collator = PaddingCollator(tokenizer.pad_token_id)

    output_dir = str(PROJECT_ROOT / args.output_dir)

    total_steps = (len(train_dataset) // (args.batch_size * args.gradient_accumulation_steps)) * args.num_epochs
    warmup_steps = max(1, int(total_steps * 0.05))

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to="none",
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    logger.info("开始训练 — %d 训练样本, %d 验证样本", len(train_dataset), len(val_dataset))
    logger.info("有效 batch size = %d × %d = %d",
                args.batch_size, args.gradient_accumulation_steps,
                args.batch_size * args.gradient_accumulation_steps)

    trainer.train()

    # 保存 LoRA adapter
    final_dir = os.path.join(output_dir, "final_adapter")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info("LoRA adapter 已保存至 %s", final_dir)


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="LoRA 微调 Qwen2.5-14B-Instruct")

    # 路径
    p.add_argument("--model-path", default="models/Qwen2.5-14B-Instruct")
    p.add_argument("--data-dir", default="data_sft")
    p.add_argument("--output-dir", default="lora_output")

    # LoRA
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)

    # 训练
    p.add_argument("--max-seq-length", type=int, default=4096,
                   help="最大序列长度 (48GB 显存建议 4096)")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8,
                   help="梯度累积步数 (有效 batch = batch_size × 此值)")
    p.add_argument("--num-epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                   action="store_false")

    # 量化: 默认开启 NF4 4-bit, 48GB 显存安全
    p.add_argument("--use-bnb-4bit", action="store_true", default=True,
                   help="用 bitsandbytes NF4 4-bit 加载 (默认开启, 48GB 显存安全)")
    p.add_argument("--no-bnb-4bit", dest="use_bnb_4bit", action="store_false",
                   help="禁用 4-bit 量化, 使用 BF16 全精度 (需要 ~30GB+ 显存)")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 显存预检
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info("GPU: %s, VRAM: %.1f GB", torch.cuda.get_device_name(0), vram_gb)
        if vram_gb < 40:
            logger.warning("显存 < 40GB, 建议确保 --use-bnb-4bit 已开启并减小 --max-seq-length")
    else:
        logger.error("未检测到 CUDA GPU!")
        sys.exit(1)

    train(args)
