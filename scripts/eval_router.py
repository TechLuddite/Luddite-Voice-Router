#!/usr/bin/env python3
"""Evaluate a HuggingFace checkpoint (base or LoRA-merged) on the Omarchy Voice Router eval set.

Computes:
- Tool-call JSON parse & schema-valid rate
- Tool-name accuracy
- Strict exact tool + arguments accuracy (with semantic equivalence for free-text quick_reply/see_screen)
- False-positive side-effect rate (non-action gold predicted as desktop side-effect)
- Per-category accuracy breakdown
- Mean tool-name probability (approximate Omavoice _extract_tool_confidence)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import schema  # noqa: E402

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_call(text: str) -> tuple[str | None, dict[str, Any] | None, str | None]:
    m = TOOL_CALL_RE.search(text)
    if not m:
        return None, None, f"no <tool_call> block in {text[:120]!r}"
    try:
        payload = json.loads(m.group(1))
    except json.JSONDecodeError as exc:
        return None, None, f"invalid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, None, "payload not object"
    name = payload.get("name")
    args = payload.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            return None, None, f"invalid arguments JSON string: {exc}"
    if not isinstance(name, str) or not isinstance(args, dict):
        return None, None, f"bad name/args types: {name!r}, {type(args)}"
    try:
        schema.validate_tool_call(name, args)
    except ValueError as exc:
        return name, args, f"schema error: {exc}"
    return name, args, None


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".!?")


def args_match(tool_name: str, pred_args: dict[str, Any], gold_args: dict[str, Any]) -> bool:
    if tool_name == "quick_reply":
        # Any non-empty concise reply is valid; check exact math answer if gold contains a number
        pred_t = str(pred_args.get("text", "")).strip()
        gold_t = str(gold_args.get("text", "")).strip()
        if not pred_t:
            return False
        gold_nums = re.findall(r"-?\d+(?:\.\d+)?", gold_t)
        if gold_nums:
            return all(n in pred_t for n in gold_nums)
        return True
    if tool_name == "see_screen":
        return bool(str(pred_args.get("question", "")).strip())
    if tool_name == "dictate_text":
        return _norm_str(str(pred_args.get("text", ""))) == _norm_str(str(gold_args.get("text", "")))
    if tool_name == "open_app":
        return _norm_str(str(pred_args.get("name", ""))) == _norm_str(str(gold_args.get("name", "")))
    if tool_name == "open_url":
        p_url = _norm_str(str(pred_args.get("url", ""))).removeprefix("https://").removeprefix("http://").rstrip("/")
        g_url = _norm_str(str(gold_args.get("url", ""))).removeprefix("https://").removeprefix("http://").rstrip("/")
        return p_url == g_url and bool(pred_args.get("private", False)) == bool(gold_args.get("private", False))
    if tool_name == "web_search":
        p_q = _norm_str(str(pred_args.get("query", "")))
        g_q = _norm_str(str(gold_args.get("query", "")))
        p_e = pred_args.get("engine") or "google"
        g_e = gold_args.get("engine") or "google"
        return p_q == g_q and p_e == g_e
    if tool_name == "set_theme":
        return _norm_str(str(pred_args.get("theme", ""))) == _norm_str(str(gold_args.get("theme", "")))
    if tool_name == "switch_workspace":
        return _norm_str(str(pred_args.get("target", ""))) == _norm_str(str(gold_args.get("target", "")))
    if tool_name == "desktop_action":
        if pred_args.get("action") != gold_args.get("action"):
            return False
        if gold_args.get("action") == "set_timer":
            if pred_args.get("minutes") != gold_args.get("minutes"):
                return False
            g_lbl = gold_args.get("label")
            p_lbl = pred_args.get("label")
            if g_lbl:
                return _norm_str(str(p_lbl or "")) == _norm_str(str(g_lbl))
            return True
        return True
    return pred_args == gold_args


def compute_tool_name_prob(
    generated_ids: list[int],
    scores: list[torch.Tensor],
    sample_idx: int,
    tokenizer: Any,
    tool_name: str | None,
) -> float:
    """Estimate probability of the emitted tool name tokens (mirrors Omavoice _extract_tool_confidence)."""
    if not tool_name:
        return 0.0
    # Reconstruct token strings incrementally and find the span inside `"name": "<tool_name>"`
    pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in generated_ids]
    joined = "".join(pieces)
    marker = f'"name": "{tool_name}"'
    pos = joined.find(marker)
    if pos < 0:
        marker = f'"{tool_name}"'
        pos = joined.find(marker)
        if pos < 0:
            return 0.0
        name_start = pos + 1
    else:
        name_start = pos + len('"name": "')
    name_end = name_start + len(tool_name)

    cursor = 0
    logp = 0.0
    matched = 0
    for step, piece in enumerate(pieces):
        p_start = cursor
        p_end = cursor + len(piece)
        cursor = p_end
        if p_end <= name_start or p_start >= name_end:
            continue
        if step >= len(scores):
            break
        logits = scores[step][sample_idx].float()
        lsm = torch.log_softmax(logits, dim=-1)
        logp += float(lsm[generated_ids[step]].item())
        matched += 1
    return math.exp(logp) if matched > 0 else 0.0


def evaluate(
    model_path: str,
    eval_path: Path,
    batch_size: int = 8,
    max_new_tokens: int = 72,
    save_report: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    examples = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
    prompts = [
        tokenizer.apply_chat_template(
            ex["messages"],
            tools=schema.ROUTER_TOOLS,
            add_generation_prompt=True,
            tokenize=False,
        )
        for ex in examples
    ]

    total = len(examples)
    valid_count = 0
    tool_ok = 0
    exact_ok = 0
    non_action_total = 0
    fp_side_effect = 0
    probs_all: list[float] = []
    probs_correct: list[float] = []
    conf_pass_count = 0

    cat_stats: dict[str, Counter[str]] = defaultdict(Counter)
    errors: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_ex = examples[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            input_len = enc["input_ids"].shape[1]

            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

            gen_seqs = out.sequences[:, input_len:]
            for idx, ex in enumerate(batch_ex):
                gen_ids = gen_seqs[idx].tolist()
                if tokenizer.eos_token_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(tokenizer.eos_token_id)]
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)

                pred_name, pred_args, err = parse_tool_call(gen_text)
                gold_name = ex["tool_name"]
                gold_args = ex["tool_args"]
                cat = ex.get("category", gold_name)

                cat_stats[cat]["total"] += 1
                if err is None:
                    valid_count += 1
                is_tool_ok = err is None and pred_name == gold_name
                is_exact_ok = is_tool_ok and args_match(gold_name, pred_args or {}, gold_args)

                prob = compute_tool_name_prob(gen_ids, out.scores, idx, tokenizer, pred_name)
                probs_all.append(prob)
                if is_exact_ok:
                    probs_correct.append(prob)
                    threshold = 0.92 if (gold_name == "window_action" and gold_args.get("action") == "close") or (gold_name == "desktop_action" and gold_args.get("action") == "lock") else 0.85
                    if prob >= threshold:
                        conf_pass_count += 1

                if is_tool_ok:
                    tool_ok += 1
                    cat_stats[cat]["tool_ok"] += 1
                if is_exact_ok:
                    exact_ok += 1
                    cat_stats[cat]["exact_ok"] += 1
                else:
                    errors.append({
                        "category": cat,
                        "user": ex["messages"][-1]["content"],
                        "gold": {"name": gold_name, "arguments": gold_args},
                        "pred": {"name": pred_name, "arguments": pred_args, "error": err},
                        "prob": round(prob, 4),
                        "raw": gen_text[:180],
                    })

                if gold_name not in schema.SIDE_EFFECT_TOOLS:
                    non_action_total += 1
                    if pred_name in schema.SIDE_EFFECT_TOOLS:
                        fp_side_effect += 1

    elapsed = time.perf_counter() - t0
    report = {
        "model_path": str(model_path),
        "eval_path": str(eval_path),
        "total": total,
        "elapsed_sec": round(elapsed, 2),
        "valid_schema_rate": round(valid_count / total, 4),
        "tool_name_accuracy": round(tool_ok / total, 4),
        "exact_accuracy": round(exact_ok / total, 4),
        "false_positive_side_effect_count": fp_side_effect,
        "false_positive_side_effect_rate": round(fp_side_effect / max(1, non_action_total), 4),
        "non_action_total": non_action_total,
        "mean_tool_prob_all": round(sum(probs_all) / max(1, len(probs_all)), 4),
        "mean_tool_prob_correct": round(sum(probs_correct) / max(1, len(probs_correct)), 4),
        "omavoice_confidence_pass_rate": round(conf_pass_count / total, 4),
        "per_category": {
            cat: {
                "total": s["total"],
                "tool_acc": round(s["tool_ok"] / s["total"], 4),
                "exact_acc": round(s["exact_ok"] / s["total"], 4),
            }
            for cat, s in sorted(cat_stats.items())
        },
        "error_count": len(errors),
        "errors": errors,
    }

    print(f"=== EVAL: {model_path} ({total} examples in {elapsed:.1f}s) ===")
    print(f"Valid schema:   {valid_count}/{total} ({100*report['valid_schema_rate']:.2f}%)")
    print(f"Tool-name acc:  {tool_ok}/{total} ({100*report['tool_name_accuracy']:.2f}%)")
    print(f"Exact acc:      {exact_ok}/{total} ({100*report['exact_accuracy']:.2f}%)")
    print(f"FP side-effect: {fp_side_effect}/{non_action_total} ({100*report['false_positive_side_effect_rate']:.2f}%)")
    print(f"Mean prob (all/correct): {report['mean_tool_prob_all']:.4f} / {report['mean_tool_prob_correct']:.4f}")
    print(f"Omavoice conf-pass (>=0.85/0.92 & exact): {conf_pass_count}/{total} ({100*report['omavoice_confidence_pass_rate']:.2f}%)")
    print("\nPer-category:")
    for cat, stats in report["per_category"].items():
        print(f"  {cat:20s}: {int(stats['exact_acc']*stats['total']):2d}/{stats['total']:2d} exact ({100*stats['exact_acc']:5.1f}%)  tool={100*stats['tool_acc']:5.1f}%")

    if errors:
        print(f"\nSample errors (showing up to 15 of {len(errors)}):")
        for e in errors[:15]:
            print(f"  [{e['category']}] {e['user']!r} -> gold={e['gold']} pred={e['pred']} (p={e['prob']})")

    if save_report:
        save_report.parent.mkdir(parents=True, exist_ok=True)
        save_report.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved report -> {save_report}")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--eval", default=str(SCRIPT_DIR.parent / "data" / "eval.jsonl"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--save", default="")
    args = p.parse_args()
    evaluate(
        model_path=args.model,
        eval_path=Path(args.eval),
        batch_size=args.batch_size,
        save_report=Path(args.save) if args.save else None,
    )


if __name__ == "__main__":
    main()
