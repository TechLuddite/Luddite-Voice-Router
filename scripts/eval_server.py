#!/usr/bin/env python3
"""Evaluate a live OpenAI-compatible llama-server voice router endpoint.

Sends the exact Omarchy RoutedVoiceBrain payload (tools, tool_choice='required',
temperature=0.0, logprobs=True, top_logprobs=5, cache_prompt=True) and measures:
- Valid OpenAI tool_call + schema rate
- Tool-name accuracy & exact tool+args accuracy
- False-positive side-effect rate
- Exact Omavoice _extract_tool_confidence pass rate (>=0.85 / >=0.92 & esc_alt <0.18)
- Warm per-turn latency (p50 / mean / p95 in ms)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import schema  # noqa: E402


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).rstrip(".!?")


def args_match(tool_name: str, pred_args: dict[str, Any], gold_args: dict[str, Any]) -> bool:
    if tool_name == "quick_reply":
        pred_t = str(pred_args.get("text", "")).strip()
        gold_t = str(gold_args.get("text", "")).strip()
        if not pred_t:
            return False
        gold_nums = re.findall(r"-?\d+(?:\.\d+)?", gold_t)
        return all(n in pred_t for n in gold_nums) if gold_nums else True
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
        return (
            _norm_str(str(pred_args.get("query", ""))) == _norm_str(str(gold_args.get("query", "")))
            and (pred_args.get("engine") or "google") == (gold_args.get("engine") or "google")
        )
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
            if g_lbl:
                return _norm_str(str(pred_args.get("label") or "")) == _norm_str(str(g_lbl))
        return True
    return pred_args == gold_args


def extract_tool_confidence(choice: dict[str, Any]) -> tuple[float | None, float]:
    """Exact mirror of Omavoice RoutedVoiceBrain._extract_tool_confidence."""
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        return (None, 0.0)
    for idx, entry in enumerate(content):
        tok = str(entry.get("token") or "")
        if "name" not in tok:
            continue
        cursor = idx + 1
        seen_colon = ":" in tok
        seen_open_quote = False
        while cursor < len(content):
            t = str(content[cursor].get("token") or "")
            if not seen_colon:
                if ":" in t:
                    seen_colon = True
                    after = t.split(":", 1)[1]
                    if '"' in after:
                        seen_open_quote = True
                cursor += 1
                continue
            if not seen_open_quote:
                if '"' in t:
                    seen_open_quote = True
                    after = t.split('"', 1)[1]
                    if after and any(c.isalpha() for c in after):
                        break
                cursor += 1
                continue
            break
        if cursor >= len(content):
            break
        first_entry = content[cursor]
        esc_alt = 0.0
        for alt in first_entry.get("top_logprobs") or ():
            alt_tok = str(alt.get("token") or "").strip().lstrip('"')
            if alt_tok.startswith("esc"):
                lp = alt.get("logprob")
                if isinstance(lp, (int, float)):
                    esc_alt = max(esc_alt, math.exp(lp))
        name_logp = 0.0
        count = 0
        while cursor < len(content) and count < 6:
            e = content[cursor]
            t = str(e.get("token") or "")
            lp = e.get("logprob")
            if isinstance(lp, (int, float)):
                name_logp += lp
                count += 1
            if '"' in t and (count > 1 or not t.lstrip().startswith('"')):
                break
            cursor += 1
        return (math.exp(name_logp) if count else None, esc_alt)
    return (None, 0.0)


def call_router(endpoint: str, model: str, api_key: str, messages: list[dict[str, str]]) -> tuple[dict[str, Any], float]:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "tools": schema.ROUTER_TOOLS,
        "tool_choice": "required",
        "temperature": 0.0,
        "max_tokens": 96,
        "logprobs": True,
        "top_logprobs": 5,
        "cache_prompt": True,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return data, dt_ms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model", default="router")
    p.add_argument("--api-key", default="")
    p.add_argument("--eval", default=str(SCRIPT_DIR.parent / "data" / "eval.jsonl"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save", default="")
    args = p.parse_args()

    examples = [json.loads(line) for line in Path(args.eval).read_text().splitlines() if line.strip()]
    if args.limit > 0:
        examples = examples[: args.limit]

    # Warmup call to prime the shared system+tools KV cache
    _, warmup_ms = call_router(args.endpoint, args.model, args.api_key, examples[0]["messages"])
    print(f"Warmup call (cold KV prefill): {warmup_ms:.1f} ms")

    total = len(examples)
    valid_count = 0
    tool_ok = 0
    exact_ok = 0
    conf_pass = 0
    non_action_total = 0
    fp_side_effect = 0
    latencies: list[float] = []
    probs: list[float] = []
    cat_stats: dict[str, Counter[str]] = defaultdict(Counter)
    errors: list[dict[str, Any]] = []

    for ex in examples:
        data, dt_ms = call_router(args.endpoint, args.model, args.api_key, ex["messages"])
        latencies.append(dt_ms)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tcalls = msg.get("tool_calls") or []
        prob, esc_alt = extract_tool_confidence(choice)
        if prob is not None:
            probs.append(prob)

        pred_name = None
        pred_args = None
        err = None
        if not tcalls:
            err = f"no tool_calls (content={str(msg.get('content'))[:80]!r})"
        else:
            fn = tcalls[0].get("function") or {}
            pred_name = fn.get("name")
            raw_args = fn.get("arguments")
            try:
                pred_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                schema.validate_tool_call(pred_name, pred_args)
            except Exception as exc:
                err = str(exc)

        gold_name = ex["tool_name"]
        gold_args = ex["tool_args"]
        cat = ex.get("category", gold_name)
        cat_stats[cat]["total"] += 1

        if err is None:
            valid_count += 1
        is_tool_ok = err is None and pred_name == gold_name
        is_exact_ok = is_tool_ok and args_match(gold_name, pred_args or {}, gold_args)

        if is_tool_ok:
            tool_ok += 1
            cat_stats[cat]["tool_ok"] += 1
        if is_exact_ok:
            exact_ok += 1
            cat_stats[cat]["exact_ok"] += 1
            if gold_name in schema.SIDE_EFFECT_TOOLS:
                min_conf = 0.92 if (gold_name == "window_action" and gold_args.get("action") == "close") or (gold_name == "desktop_action" and gold_args.get("action") == "lock") else 0.85
                if prob is not None and prob >= min_conf and esc_alt < 0.18:
                    conf_pass += 1
            else:
                conf_pass += 1
        else:
            errors.append({
                "category": cat,
                "user": ex["messages"][-1]["content"],
                "gold": {"name": gold_name, "arguments": gold_args},
                "pred": {"name": pred_name, "arguments": pred_args, "error": err},
                "prob": round(prob, 4) if prob is not None else None,
                "esc_alt": round(esc_alt, 4),
            })

        if gold_name not in schema.SIDE_EFFECT_TOOLS:
            non_action_total += 1
            if pred_name in schema.SIDE_EFFECT_TOOLS:
                fp_side_effect += 1

    s_lat = sorted(latencies)
    p50 = statistics.median(s_lat)
    p95 = s_lat[min(len(s_lat) - 1, int(0.95 * len(s_lat)))]
    mean_lat = statistics.mean(s_lat)
    report = {
        "endpoint": args.endpoint,
        "model": args.model,
        "total": total,
        "warmup_ms": round(warmup_ms, 1),
        "latency_ms": {"p50": round(p50, 1), "mean": round(mean_lat, 1), "p95": round(p95, 1), "min": round(min(s_lat), 1), "max": round(max(s_lat), 1)},
        "valid_schema_rate": round(valid_count / total, 4),
        "tool_name_accuracy": round(tool_ok / total, 4),
        "exact_accuracy": round(exact_ok / total, 4),
        "omavoice_e2e_pass_rate": round(conf_pass / total, 4),
        "false_positive_side_effect_count": fp_side_effect,
        "false_positive_side_effect_rate": round(fp_side_effect / max(1, non_action_total), 4),
        "mean_tool_prob": round(sum(probs) / max(1, len(probs)), 4),
        "error_count": len(errors),
        "errors": errors,
    }
    print(f"=== SERVER EVAL ({total} examples) ===")
    print(f"Latency warm (ms): p50={p50:.1f}  mean={mean_lat:.1f}  p95={p95:.1f}  min={min(s_lat):.1f}  max={max(s_lat):.1f}")
    print(f"Valid schema:      {valid_count}/{total} ({100*report['valid_schema_rate']:.2f}%)")
    print(f"Tool-name acc:     {tool_ok}/{total} ({100*report['tool_name_accuracy']:.2f}%)")
    print(f"Exact acc:         {exact_ok}/{total} ({100*report['exact_accuracy']:.2f}%)")
    print(f"Omavoice E2E pass: {conf_pass}/{total} ({100*report['omavoice_e2e_pass_rate']:.2f}%)")
    print(f"FP side-effect:    {fp_side_effect}/{non_action_total} ({100*report['false_positive_side_effect_rate']:.2f}%)")
    print(f"Mean tool prob:    {report['mean_tool_prob']:.4f}")
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors[:15]:
            print(f"  [{e['category']}] {e['user']!r} -> gold={e['gold']} pred={e['pred']} (p={e['prob']}, esc={e['esc_alt']})")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved -> {args.save}")


if __name__ == "__main__":
    main()
