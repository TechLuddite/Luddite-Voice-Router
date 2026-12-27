#!/usr/bin/env python3
"""LoRA fine-tuning of ibm-granite/granite-4.0-350m for the Omarchy Voice Router.

Trains with assistant-only cross-entropy loss masking on the exact Granite 4.0
<tool_call>...</tool_call><|end_of_text|> completion span, then saves both the
PEFT LoRA adapter and the merged BF16 HuggingFace checkpoint for GGUF export.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import schema  # noqa: E402

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "input_linear",
    "output_linear",
]


def build_tokenized_example(ex: dict[str, Any], tokenizer: Any) -> dict[str, list[int]]:
    prompt = tokenizer.apply_chat_template(
        ex["messages"],
        tools=schema.ROUTER_TOOLS,
        add_generation_prompt=True,
        tokenize=False,
    )
    tool_call_json = json.dumps(
        {"name": ex["tool_name"], "arguments": ex["tool_args"]},
        ensure_ascii=False,
    )
    completion = f"<tool_call>\n{tool_call_json}\n</tool_call>{tokenizer.eos_token}"

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    comp_ids = tokenizer.encode(completion, add_special_tokens=False)

    input_ids = prompt_ids + comp_ids
    labels = [-100] * len(prompt_ids) + comp_ids
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


@dataclass
class PadCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids = []
        labels = []
        attention_mask = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class MaskedHeadTrainer(Trainer):
    """Project lm_head only on unmasked assistant tokens.

    Granite 4.0 has a 100k vocab and ~1,500-token tool prompt while the
    assistant <tool_call> target is ~25 tokens. Skipping lm_head on masked
    prompt tokens avoids allocating ~5 GB of unused FP32 logits per step.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        outputs = base.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        hidden = outputs.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        active_hidden = hidden[mask]
        active_labels = shift_labels[mask]
        logits = base.lm_head(active_hidden) / base.config.logits_scaling
        loss = torch.nn.functional.cross_entropy(logits.float(), active_labels)
        return (loss, {"logits": logits.detach()}) if return_outputs else loss


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="ibm-granite/granite-4.0-350m")
    p.add_argument("--train-data", default=str(SCRIPT_DIR.parent / "data" / "train.jsonl"))
    p.add_argument("--eval-data", default=str(SCRIPT_DIR.parent / "data" / "eval.jsonl"))
    p.add_argument("--output-dir", default=str(SCRIPT_DIR.parent / "artifacts"))
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_root = Path(args.output_dir)
    run_dir = out_root / "checkpoints"
    adapter_dir = out_root / "lora-adapter"
    merged_dir = out_root / "merged-bf16"
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Loading tokenizer & base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_raw = [json.loads(line) for line in Path(args.train_data).read_text().splitlines() if line.strip()]
    eval_raw = [json.loads(line) for line in Path(args.eval_data).read_text().splitlines() if line.strip()]

    print(f"Tokenizing {len(train_raw)} train + {len(eval_raw)} eval examples...")
    train_ds = Dataset.from_list([build_tokenized_example(ex, tokenizer) for ex in train_raw])
    eval_ds = Dataset.from_list([build_tokenized_example(ex, tokenizer) for ex in eval_raw])
    max_train_len = max(len(x) for x in train_ds["input_ids"])
    print(f"Max sequence length: {max_train_len} tokens")

    # Sanity-check first example's unmasked labels
    sample_labels = [t for t in train_ds[0]["labels"] if t != -100]
    print(f"Sample unmasked target: {tokenizer.decode(sample_labels, skip_special_tokens=False)!r}")

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=30,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.grad_checkpointing else None,
        logging_steps=20,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )

    trainer = MaskedHeadTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(pad_token_id=tokenizer.pad_token_id),
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    print(f"Training complete in {time.perf_counter() - t0:.1f}s")
    print(f"Train metrics: {train_result.metrics}")
    print(f"Best eval metrics: {eval_metrics}")

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter -> {adapter_dir}")

    print("Merging LoRA weights into BF16 base checkpoint...")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    # Preserve upstream Granite 4.0 config.json so transformers 5.x's
    # "full_attention" normalization doesn't break llama.cpp's pure-attention
    # granite arch detection.
    try:
        import shutil
        from huggingface_hub import hf_hub_download
        base_cfg = hf_hub_download(args.base_model, "config.json", local_files_only=True)
        shutil.copy2(base_cfg, merged_dir / "config.json")
    except Exception as exc:
        print(f"Warning: could not copy upstream config.json: {exc}")
    print(f"Saved merged BF16 model -> {merged_dir}")

    summary = {
        "base_model": args.base_model,
        "train_examples": len(train_raw),
        "eval_examples": len(eval_raw),
        "epochs": args.epochs,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": TARGET_MODULES,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
