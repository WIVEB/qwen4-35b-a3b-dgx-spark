# Qwen4-35B-A3B on one DGX Spark / GB10 — tuned for agentic workloads

A measured vLLM recipe for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (NVFP4) on a single NVIDIA GB10
box (DGX Spark and its OEM versions), tuned for **agentic workloads**: several requests in flight, long contexts,
tool calls. Tested on an ASUS Ascent GX10.

It runs in production on our box for a multi-agent assistant (kanban workers, sub-agents, memory service).

## TL;DR

- **Pick the drafter by concurrency, not by number of users.** An agentic coding setup (sub-agents, parallel tool
  calls) keeps 4–8 requests in flight even for one person: use the **native MTP head (3 tokens) with a reduced draft
  vocabulary**. DFlash2 only pays off for strictly sequential use (plain chat, one-shot code generation).
- **A reduced draft vocabulary is the biggest single lever for MTP**: +32–35% single-stream, +13–17% under load, outputs
  unchanged. Build yours from your own traffic with `tools/make_draft_vocab.py`.
- **Put the n-gram (Engram) table on disk**: the KV cache goes from ~1.8M to ~4.5M tokens; the speed difference stayed within our measurement noise.
- **Run the memory watchdog.** The GB10 does not OOM-kill: it freezes.

## Results

One GB10 (ASUS Ascent GX10), `RadixArk/Qwen4-35B-A3B-NVFP4`, FP8 KV cache, 512k context, `tests/general_bench.py`
(English prompts, 600 output tokens). Tokens/s of decode. Single stream = greedy, no reasoning.

| | MTP3 | **MTP3 + reduced vocab** | DFlash2 | DFlash2 + reduced vocab |
|---|---|---|---|---|
| 1 stream — prose | 44 | **58** | 54 | 58 |
| 1 stream — chat | 36 | 49 | **57** | 52 |
| 1 stream — code | 54 | 73 | 100 | **109** |
| 4 streams (total) | 106 | **124** | 110 | 114 |
| 8 streams (total) | 154 | **174** | 158 | 157 |
| draft tokens accepted | 46% | 43% | 26% | 24% |
| KV cache (n-gram table on disk) | 4.45M tokens | 4.45M | 2.48M | 2.48M |

Replaying 8 of our real agent conversations at once (`tests/replay_load.py`): MTP3 + reduced vocab **130 tok/s**,
DFlash2 + reduced vocab 133 tok/s (a tie, with half the KV cache), n-gram prompt lookup 81 tok/s.

Prefill (cold, one request): ~3,100–3,200 tok/s at 438k tokens, flat with length. Needle retrieval at 200k: OK.

Raw numbers: `results/`.

### Why DFlash2 loses under load on this model

Qwen4-35B-A3B is a mixture of experts. Each drafted token that the target verifies routes to its **own** 8 experts, so
verifying a block of 8 drafted tokens reads far more weights than a normal step. On a dense model verification is
almost free, which is why DFlash2 shines on dense 27B models. Here, every rejected draft token costs its experts for
nothing: short, accurate drafts (MTP, ~45% accepted) beat long blocks (DFlash2, ~25% accepted) as soon as the GPU is
busy.

## Setup

```bash
# 1. image: vLLM day-0 Qwen4 image + the patches in patches/
docker build -t qwen4-vllm:recipe -f docker/Dockerfile .

# 2. weights (HF cache)
hf download RadixArk/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2        # only for DRAFTER=dflash

# 3. optional but recommended: a reduced draft vocabulary built from text that looks like YOUR traffic
python3 tools/make_draft_vocab.py --size 48000 --out draft_vocab.npy my_logs.jsonl my_code.txt

# 4. serve (port 8000, OpenAI-compatible)
DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh            # MTP3, recommended
DRAFTER=dflash DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh   # sequential use only

# 5. memory watchdog (restarts the container before the box freezes)
sudo cp tools/mem-watchdog.sh /usr/local/sbin/ && sudo cp tools/mem-watchdog.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now mem-watchdog
```

All settings are environment variables documented at the top of `launch/serve.sh`.

## What the patches do

| Patch | Purpose |
|---|---|
| `frspec/patch_mtp_draft_vocab.py` | The MTP draft step scores only the ids in `DRAFT_VOCAB` (970 → 188 MiB read per drafted token with 48k ids). The target still verifies on the full vocabulary: outputs are identical. Idea from FR-Spec (frequency-ranked speculative sampling). |
| `dflash/01_qwen4exp_allowlist_dflash.py` | Allows `dflash` for Qwen4Exp (upstream only allows MTP and n-gram). |
| `dflash/02b_…` | Verification only: an older None-dereference is fixed upstream. |
| `dflash/03b_qwen4exp_aux_hidden_states_capture.py` | Feeds the DFlash2 drafter the hidden states it was trained on. |
| `dflash/04_dflash2_draft_vocab.py` | Same reduced-vocabulary trick for the DFlash2 drafter's own head. |

**The capture point matters.** The RadixArk drafter was trained with SGLang, which taps, for each `target_layer_id`, the
HyperConnection-mixed **input of the attention of layer `id + 1`** (`sglang/srt/models/qwen3_vl.py`,
`set_dflash_layers_to_capture([val + 1 ...])`). Tapping layer `id` instead gave 10% acceptance; the SGLang convention
gives 24–26%, the same as SGLang itself. `QWEN4_DFLASH_TAP_SHIFT` (default 1) selects it.

## Pitfalls we hit on the GB10

- **Out of memory freezes the box** (no OOM killer): SSH dies, the Wi-Fi drops, power-cycle needed. Keep
  `--gpu-memory-utilization` ≤ 0.70 and run the watchdog. vLLM counts everything in that fraction; SGLang's
  `--mem-fraction-static` does not (our SGLang test used ~103 GB at 0.70).
- **`reasoning_effort`**: vLLM's Rust frontend accepts `none`, `low`, `high`, `xhigh` for Qwen4 and rejects `off`,
  `minimal`, `medium`, `max` (HTTP 400). Map `medium` → `high` in your clients.
- **`/v1/messages`** (Anthropic API) is not available with the Rust frontend (`VLLM_USE_RUST_FRONTEND=0` brings it back).
- **DFlash2 needs `--block-size 864`** (the automatic block size breaks the QSA ring: "capacity 12 must divide 2240").
- Adaptive verification does not work with the n-gram table's attention backend; `--async-scheduling-depth` must be ≥ 1;
  `suffix` decoding is refused for Qwen4Exp.
- Without reasoning (`none`), the model occasionally gets simple facts wrong; use `temperature: 0` for health checks.

## Benchmarks you can rerun

- `tests/general_bench.py <label> --url http://localhost:8000` — the table above.
- `tests/replay_load.py <label> --data your_conversations.jsonl` — replays your own agent conversations, N in parallel.

## Credits

RadixArk (NVFP4 checkpoint, DFlash2 drafter), the vLLM and SGLang teams, and the DGX Spark community recipes that
showed the way (rnijhara, tonyd2wild, LowKey88). FR-Spec for the reduced draft vocabulary idea.

AI assistance (Claude) was used to write the patches, run the measurements and draft this README; every number was
measured on our hardware and every change was reviewed by the author.

## License

Apache-2.0 (the patches modify vLLM, Apache-2.0).
