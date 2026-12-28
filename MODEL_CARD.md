---
license: apache-2.0
base_model: ibm-granite/granite-4.0-350m
language:
- en
pipeline_tag: text-generation
library_name: transformers
tags:
- granite
- lora
- tool-calling
- function-calling
- voice-assistant
- omarchy
- omavoice
- gguf
- llama-cpp
---

# Luddite-Voice-Router-Granite-350M

A compact, US-origin, Apache-2.0 fine-tuned **Omarchy Voice (`omavoice`) Tier-1 desktop action router** trained via LoRA on [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (352M parameters, 28 pure-attention layers, zero Mamba layers).

- **Source Code, Dataset Generator & Eval Harness:** [`TechLuddite/Luddite-Voice-Router`](https://github.com/TechLuddite/Luddite-Voice-Router) (**MIT License**)
- **Base Model:** [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (IBM Corp., **Apache 2.0**)
- **License:** **Apache 2.0** for merged model weights (`model.safetensors`, GGUFs — inherited from IBM Granite 4.0); **MIT** for original code, dataset, and evaluation harness

## Included Artifacts

| Path | Description | Size |
|---|---|---:|
| `/` (repo root) | Merged BF16 Hugging Face checkpoint (`model.safetensors`, tokenizer, Granite 4.0 `config.json`) | ~705 MB |
| `lora-adapter/` | PEFT LoRA adapter (`r=32`, `alpha=64`, all attention + MLP linears) | ~26 MB |
| `gguf/luddite-voice-router-granite-350m-Q8_0.gguf` | **Recommended GGUF** — zero accuracy loss vs BF16, 585 ms p50 & 228 MiB RSS on Snapdragon 8 Gen 2 Adreno 740 Vulkan | 361 MB |
| `gguf/luddite-voice-router-granite-350m-Q4_K_M.gguf` | Compact 4-bit K-quant GGUF | 227 MB |
| `gguf/luddite-voice-router-granite-350m-Q4_0.gguf` | Ultra-compact Q4_0 GGUF | 218 MB |
| `gguf/luddite-voice-router-granite-350m-f16.gguf` | Unquantized FP16 GGUF for custom requantization | 676 MB |
| `data/{train,eval,eval_hard}.jsonl` | Synthetic voice-routing dataset (`8,357` train [40.4% anti-sticky multi-turn] / `247` held-out standard eval / `72` hard real-world stress eval, `0` exact overlap) | ~8.8 MB |
| `eval/*.json` | Full per-example benchmark outputs across RTX 3090 and AYN Odin 2 Portal | — |

## Evaluation Results

### 1. Standard Held-Out Eval (247 Strictly Held-Out Unseen Prompts)

Evaluated with Omarchy's exact 15-tool `ROUTER_TOOLS` schema (`tool_choice="required"`, `temperature=0.0`, `logprobs=True`, `cache_prompt=True`), using disjoint phrasing templates and held-out apps, URLs, search queries, timer labels, dictation sentences, and escalation topics.

| Model / Runtime | Hardware | Valid Schema | Tool-Name Acc | Exact Tool+Args | Omavoice E2E Pass | FP Side-Effect | Warm Latency (p50 / mean / p95) | RSS |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Base `ibm-granite/granite-4.0-350m` (BF16) | RTX 3090 | 88.66% | 46.15% | 29.15% | 17.81% | 67.35% (33/49) | — | — |
| **Luddite-Voice-Router v3 (BF16 merged)** | RTX 3090 | **100.00%** | **97.57%** | **96.76%** | 95.14% | **0.00%** (0/49) | — | — |
| **Luddite-Voice-Router v3 (`Q8_0`, `llama-server`)** | RTX 3090 CUDA | **100.00%** | **97.17%** | **96.36%** | **95.55%** | **0.00%** (0/49) | 56 ms / 60 ms / 76 ms | — |
| **Luddite-Voice-Router (`Q8_0`, `llama-server`)** | **Odin 2 Portal (Adreno 740 Vulkan `-fa on`)** | **100.00%** | **97.17–97.98%** | **95.14–96.36%** | **94.33–95.55%** | **0.00%** (0/49) | **584.7 ms / 609.3 ms / 760.8 ms** | **228 MiB** |
| Luddite-Voice-Router v3 (`Q4_K_M`, `llama-server`) | RTX 3090 CUDA | **100.00%** | 95.95% | 91.90% | 91.09% | **0.00%** (0/49) | 55 ms / 60 ms / 75 ms | — |

### 2. Real-World Multi-Turn & Anti-Sticky Stress Suite (72 Cases, `data/eval_hard.jsonl`)

| Model / Runtime | Valid Schema | Tool-Name Acc | Exact Tool+Args | Omavoice E2E Pass | FP Side-Effect |
|---|---:|---:|---:|---:|---:|
| v2 (BF16, pre-dogfooding) | 90.28% | 29.17% | 22.22% | 22.22% | 86.54% (45/52) |
| **v3 (BF16 merged)** | **100.00%** | 94.44% | 94.44% | 90.28% | 5.77% (3/52) |
| **v3 (`Q8_0`, `llama-server`)** | **100.00%** | **95.83%** | **95.83%** | **95.83%** | **3.85%** (2/52) |
| v3 (`Q4_K_M`, `llama-server`) | **100.00%** | 91.67% | 91.67% | 90.28% | 7.69% (4/52) |

- **100.0% exact accuracy** on `desktop_action`, `dictate_text`, `web_search`, `window_action`, `set_theme`, `set_theme_bg`, `open_url`, `adjust_display`, `switch_workspace`, `see_screen`, `escalate(agent)`, `escalate(local)`, and `multiturn` (BF16 standard eval).
- **0.00% false-positive side-effect rate (0/49)** on standard eval, and **3.85% (2/52)** on the adversarial anti-sticky multi-turn stress suite (down from 86.54% in v2).

## Training Details (v3)

- **Base model:** `ibm-granite/granite-4.0-350m`
- **Method:** LoRA (`r=32`, `lora_alpha=64`, `lora_dropout=0.05`) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `input_linear`, `output_linear` (`13.3M` trainable params / `3.64%`)
- **Dataset:** 8,357 synthetic voice-realistic examples (**40.4% multi-turn** with unrelated prior turns to prevent history stickiness, plus realistic Parakeet STT Sentence-casing/punctuation and out-of-scope escalation coverage)
- **Loss masking:** Assistant-only cross-entropy over the exact `<tool_call>\n{...}\n</tool_call><|end_of_text|>` completion span (`logits / 4` matching Granite 4.0 `logits_scaling`)
- **Schedule:** 1.5 epochs (`393` optimizer steps, effective batch size 32, cosine LR `2e-4`, 30 warmup steps, BF16, 25 minutes on 1x RTX 3090)
- **Best held-out `eval_loss`:** `0.01502`

## Usage (`llama-server` + Omavoice)

```sh
llama-server \
  --host 127.0.0.1 --port 8575 \
  --jinja --no-webui \
  --api-key-file ~/.config/omarchy/agent-local/key \
  -m luddite-voice-router-granite-350m-Q8_0.gguf \
  -ngl 99 -fa on -c 2560 -np 1 -t 4
```

Point Omavoice at the server via `~/.local/state/omarchy/voice-router.json`:

```json
{
  "unit": "active",
  "endpoint": "http://127.0.0.1:8575/v1",
  "recipe": "luddite-voice-router-granite-350m"
}
```

## Limitations & Scope

- Trained specifically for English voice routing over Omarchy's 15-tool `RoutedVoiceBrain` schema; not intended as a general-purpose chat model.
- Non-desktop knowledge questions, writing, and coding/repo/shell tasks are intentionally routed to `escalate(target="local")` or `escalate(target="agent")`.
- Small 350M models can occasionally miscompute 2-digit mental arithmetic in `quick_reply`; for general math or reasoning, rely on the escalated model.

## Attribution

Derived from [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (Copyright IBM Corp., Apache License 2.0).
