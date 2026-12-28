# Luddite Voice Router (Granite-4.0-350M)

A compact, US-origin, Apache-2.0 fine-tuned **Omarchy Voice (`omavoice`) Tier-1 action router** built by LoRA fine-tuning [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (352M parameters, 28 pure-attention layers, zero Mamba layers).

Designed for sub-second, low-memory local desktop command routing on handhelds and laptops (verified on the **AYN Odin 2 Portal / Snapdragon 8 Gen 2 Adreno 740 Vulkan** at **585 ms p50** and **228 MiB RSS**), escalating complex reasoning and coding tasks cleanly to a full LLM or coding agent.

- **Hugging Face Weights (BF16, LoRA Adapter, GGUF `Q8_0`/`Q4_K_M`/`Q4_0`/`F16`):** [`TechLuddite/Luddite-Voice-Router-Granite-350M`](https://huggingface.co/TechLuddite/Luddite-Voice-Router-Granite-350M)
- **Base Model:** [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) (IBM, Apache 2.0)
- **License:** **MIT** (code, dataset generator, synthetic data & eval harness in this repo) · **Apache 2.0** (merged model weights on Hugging Face, inherited from IBM Granite 4.0)

## Why This Model?

Omarchy's `RoutedVoiceBrain` uses a lightweight local tool-calling router to handle natural, casual desktop voice commands (*"could you put on tokyo night"*, *"make it a bit quieter"*, *"let me pair my earbuds"*, *"set a ten minute timer for pasta"*) without waiting on a slow cloud agent or loading a multi-gigabyte local chat model into RAM.

Granite 4.0 350M is an ideal base:
- **US primary-provider origin & Apache 2.0 license** (`ibm-granite/granite-4.0-350m`, ungated).
- **Pure attention (28 layers, 0 Mamba layers)** — `llama-server` KV prefix caching (`cache_prompt=True`) reuses the shared ~1,480-token tool-schema prompt with zero recurrent-state overhead.
- **Native JSON `<tool_call>` format** — works out of the box with `llama-server --jinja` and Omavoice's `_extract_tool_confidence` logprob gating (`>=0.85` / `>=0.92`, `esc_alt < 0.18`) without modifying Omarchy.

Zero-shot `granite-4.0-350m` only scores **29.15%** exact accuracy with a **67.35%** false-positive desktop side-effect rate. After LoRA fine-tuning (v3) on **8,357** stratified voice-realistic examples (**40.4% anti-sticky multi-turn**), `Q8_0` reaches **96.36% exact accuracy** (`0.00%` FP side-effects) on 247 strictly held-out unseen phrasings and **95.83% exact accuracy** on a 72-case real-world multi-turn & out-of-scope stress suite.

## Benchmarks

### 1. Standard Held-Out Eval (247 Strictly Held-Out Unseen Prompts)

Every prompt in [`data/eval.jsonl`](data/eval.jsonl) uses disjoint phrasing templates and held-out apps, URLs, search queries, timer labels, dictation sentences, and escalation topics (verified `0` exact user-text overlaps with [`data/train.jsonl`](data/train.jsonl)).

| Model / Runtime | Hardware | Valid Schema | Tool-Name Acc | Exact Tool+Args | Omavoice E2E Pass | FP Side-Effect | Warm Latency (p50 / mean / p95) | RSS |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Base `ibm-granite/granite-4.0-350m` (BF16) | RTX 3090 | 88.66% | 46.15% | 29.15% | 17.81% | 67.35% (33/49) | — | — |
| **Luddite-Voice-Router v3 (BF16 merged)** | RTX 3090 | **100.00%** | **97.57%** | **96.76%** | 95.14% | **0.00%** (0/49) | — | — |
| **Luddite-Voice-Router v3 (`Q8_0`, `llama-server`)** | RTX 3090 CUDA | **100.00%** | **97.17%** | **96.36%** | **95.55%** | **0.00%** (0/49) | 56 ms / 60 ms / 76 ms | — |
| **Luddite-Voice-Router (`Q8_0`, `llama-server`)** | **Odin 2 Portal (Adreno 740 Vulkan `-fa on`)** | **100.00%** | **97.17–97.98%** | **95.14–96.36%** | **94.33–95.55%** | **0.00%** (0/49) | **584.7 ms / 609.3 ms / 760.8 ms** | **228 MiB** |
| Luddite-Voice-Router v3 (`Q4_K_M`, `llama-server`) | RTX 3090 CUDA | **100.00%** | 95.95% | 91.90% | 91.09% | **0.00%** (0/49) | 55 ms / 60 ms / 75 ms | — |

### 2. Real-World Multi-Turn & Anti-Sticky Stress Suite (72 Cases, `data/eval_hard.jsonl`)

Built directly from real failure modes observed during live handheld voice sessions: unrelated multi-turn history stickiness, active-window vs. named-app close, terminal command execution (*"type btop and execute it"*), in-app UI navigation/scrolling/undo, compound multi-step commands, unsupported status queries & custom plugins, ambient chatter / incomplete fragments, and Parakeet STT casing/pronunciation quirks.

| Model / Runtime | Valid Schema | Tool-Name Acc | Exact Tool+Args | Omavoice E2E Pass | FP Side-Effect |
|---|---:|---:|---:|---:|---:|
| v2 (BF16, pre-dogfooding) | 90.28% | 29.17% | 22.22% | 22.22% | 86.54% (45/52) |
| **v3 (BF16 merged)** | **100.00%** | 94.44% | 94.44% | 90.28% | 5.77% (3/52) |
| **v3 (`Q8_0`, `llama-server`)** | **100.00%** | **95.83%** | **95.83%** | **95.83%** | **3.85%** (2/52) |
| v3 (`Q4_K_M`, `llama-server`) | **100.00%** | 91.67% | 91.67% | 90.28% | 7.69% (4/52) |

Raw JSON reports live in [`eval/`](eval/).

### Supported Tools (All 15 Omarchy Voice Router Tools)

`open_app`, `open_panel` (all 14 panels), `open_url` (including private/incognito), `web_search` (`google`/`youtube`/`github`), `set_theme` (all 24 Omarchy themes + `next_background`), `adjust_audio`, `adjust_display`, `media_control`, `window_action` (all 12 actions), `switch_workspace`, `desktop_action` (all 18 actions including `set_timer` & `cancel_tasks`), `dictate_text`, `see_screen`, `quick_reply`, and `escalate` (`local` / `agent`).

## Quick Start with `llama-server` + Omarchy Voice

1. Download `luddite-voice-router-granite-350m-Q8_0.gguf` (361 MB, recommended — zero accuracy loss vs BF16) from Hugging Face.
2. Start `llama-server` with Jinja tool parsing and FlashAttention:

```sh
llama-server \
  --host 127.0.0.1 --port 8575 \
  --jinja --no-webui \
  --api-key-file ~/.config/omarchy/agent-local/key \
  -m /path/to/luddite-voice-router-granite-350m-Q8_0.gguf \
  -ngl 99 -fa on -c 2560 -np 1 -t 4
```

3. Register the router with Omavoice in `~/.local/state/omarchy/voice-router.json`:

```json
{
  "unit": "active",
  "endpoint": "http://127.0.0.1:8575/v1",
  "recipe": "luddite-voice-router-granite-350m"
}
```

4. Set `"brain": "local"` in `~/.config/omarchy/voice.json`. Omavoice's `resolve_brain()` will automatically instantiate `RoutedVoiceBrain` backed by this router and escalate non-desktop/coding turns to your default agent (e.g. Claude Code).

## Reproducing Training & Evaluation

```sh
# 1. Regenerate dataset (7,346 train / 247 strictly held-out eval)
python scripts/generate_dataset.py

# 2. Evaluate zero-shot base model
python scripts/eval_router.py --model ibm-granite/granite-4.0-350m --batch-size 16 --save eval/base.json

# 3. LoRA fine-tune on a single 24 GB GPU (~22 min on RTX 3090)
#    Assistant-only masked lm_head loss, r=32, alpha=64, 1.5 epochs, BF16
python scripts/train_lora.py --batch-size 4 --grad-accum 8 --epochs 1.5 --lr 2e-4 --lora-r 32 --lora-alpha 64

# 4. Evaluate merged BF16 checkpoint
python scripts/eval_router.py --model artifacts/merged-bf16 --batch-size 16 --save eval/merged_bf16.json

# 5. Export GGUF (requires llama.cpp convert_hf_to_gguf.py + llama-quantize)
python /path/to/llama.cpp/convert_hf_to_gguf.py artifacts/merged-bf16 --outfile artifacts/gguf/luddite-voice-router-granite-350m-f16.gguf --outtype f16
llama-quantize artifacts/gguf/luddite-voice-router-granite-350m-f16.gguf artifacts/gguf/luddite-voice-router-granite-350m-Q8_0.gguf Q8_0

# 6. Evaluate live llama-server endpoint with exact Omavoice payload + logprob confidence checks
python scripts/eval_server.py --endpoint http://127.0.0.1:8575/v1 --model luddite-voice-router-granite-350m
```

## Credits & Attribution

- Base model: [`ibm-granite/granite-4.0-350m`](https://huggingface.co/ibm-granite/granite-4.0-350m) by IBM Corp., licensed under Apache 2.0.
- Tool schema & router interface: [Omarchy](https://github.com/omacom/omarchy) `RoutedVoiceBrain`.
- GGUF conversion & Vulkan/CPU serving: [llama.cpp](https://github.com/ggml-org/llama.cpp).
