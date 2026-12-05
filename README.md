# Qwen4-35B-A3B on one DGX Spark / GB10 — tuned for agentic workloads

A measured vLLM recipe for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (NVFP4) on a single NVIDIA GB10
box (DGX Spark and its OEM versions), tuned for **agentic workloads**: several requests in flight, long contexts,
tool calls. Tested on an ASUS Ascent GX10.

It runs in production on our box for a multi-agent assistant (kanban workers, sub-agents, memory service).

## TL;DR

- **Pick the drafter by concurrency, not by number of users.** An agentic coding setup (sub-agents, parallel tool
  calls) keeps 4–8 requests in flight even for one person: use the **native MTP head (3 tokens) with a reduced draft
  vocabulary**. DFlash2 only pays off for strictly sequential use (plain chat, one-shot code generation).
- **A reduced draft vocabulary is the biggest single lever for MTP**: with the public English+code list shipped in
  `vocab/` (32k ids): **+31–50% single-stream, +20–25% under load**, outputs unchanged. For other languages or your own
  traffic, build one with `tools/make_draft_vocab.py`.
- **Put the n-gram (Engram) table on disk**: the KV cache goes from ~1.8M to ~4.5M tokens; the speed difference stayed within our measurement noise.
- **Store the GDN state in bf16** (`--mamba-ssm-cache-dtype bfloat16`; the checkpoint asks float32): +5–8%, quality
  within run-to-run noise in our token-level test. Default in `launch/serve.sh`.
- **Set `--max-num-batched-tokens 8192`.** vLLM deliberately puts the GB10 on its small tier (2048 tokens per prefill
  chunk); 8192 made prefill ~1.6x faster (6,200 tok/s on a 100k prompt) with no decode loss. Default in `launch/serve.sh`.
- **Run the memory watchdog.** The GB10 does not OOM-kill: it freezes.

## Results

One GB10 (ASUS Ascent GX10), `RadixArk/Qwen4-35B-A3B-NVFP4`, FP8 KV cache, 512k context, `tests/general_bench.py`
(English prompts, 600 output tokens). Tokens/s of decode. Single stream = greedy, no reasoning. Measured with the GDN
state in float32 (the current bf16 default is 5–8% faster) and a 48k reduced vocabulary built from our own traffic
(English, French, code; not published — see `vocab/` for the public list and its numbers).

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

Prefill (cold, one request) at 438k tokens: ~3,100–3,200 tok/s with vLLM's default chunk, **4,659 tok/s with
`--max-num-batched-tokens 8192`** (see below). Needle retrieval at 200k: OK.

Raw numbers: `results/`.

### Why DFlash2 loses under load on this model

Qwen4-35B-A3B is a mixture of experts. Each drafted token that the target verifies routes to its **own** 8 experts, so
verifying a block of 8 drafted tokens reads far more weights than a normal step. On a dense model verification is
almost free, which is why DFlash2 shines on dense 27B models. Here, every rejected draft token costs its experts for
nothing: short, accurate drafts (MTP, ~45% accepted) beat long blocks (DFlash2, ~25% accepted) as soon as the GPU is
busy.

### Further tuning (MTP3 + reduced vocab, GDN state in bf16)

| | RadixArk NVFP4 | `local-inference-lab` NVFP4 (MXFP8 attention) |
|---|---|---|
| 1 stream — prose / chat / code | 63 / 56 / 77 | **69 / 58 / 85** |
| 4 / 8 streams (total) | 136 / 186 | **145 / 200** |
| token-level drift vs RadixArk | — | top-1 agreement 2–3 points below run-to-run noise, mean log-prob −0.03 on long inputs |
| needle at 200k, health check | pass | pass |

`local-inference-lab/Qwen4-35B-A3B-NVFP4` is ~7% faster under load; its published accuracy recovery is 99–102% and our
measurement shows only a small drift. `--moe-backend`: `auto` (FlashInfer TRT-LLM) and `marlin` measured equal,
`flashinfer_cutlass` slightly slower, `b12x` refuses to start (the MTP head's experts are unquantized).

### Prefill chunk size (`--max-num-batched-tokens`)

`local-inference-lab` NVFP4, MTP3 + 32k-style vocab, GDN bf16. Prefill of a 100k-token prompt (`tests/needle_test.py`)
and decode totals (`tests/general_bench.py`):

| chunk | prefill 100k | 4 streams | 8 streams |
|---|---|---|---|
| 2048 (vLLM's GB10 default) | ~3,900 tok/s (one run, other requests in flight: indicative only) | — | — |
| **8192** | **6,217 tok/s** | **141** | **197** |
| 16384 | 5,786 tok/s | 134 | 182 |
| 32768 | 5,761 tok/s | 139 | 174 |

## Setup

```bash
# 1. image: vLLM day-0 Qwen4 image + the patches in patches/
docker build -t qwen4-vllm:recipe -f docker/Dockerfile .

# 2. weights (HF cache)
hf download RadixArk/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2        # only for DRAFTER=dflash

# 3. reduced draft vocabulary: the public English+code list ships in vocab/ ...
cp vocab/draft_vocab_en_code_32k.npy draft_vocab.npy
#    ... or build one from text that looks like YOUR traffic (other languages, your domain)
python3 tools/make_draft_vocab.py --size 32000 --out draft_vocab.npy my_logs.jsonl my_code.txt

# 4. serve (port 8000, OpenAI-compatible) -- or: docker compose up -d (docker-compose.yml, MTP3)
DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh            # MTP3, recommended
MODEL=local-inference-lab/Qwen4-35B-A3B-NVFP4 DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh   # ~7% faster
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
- Without reasoning (`none`), the model occasionally gets simple facts wrong; health checks use arithmetic.
- A literal `<tool_call>` quoted in prose stays text (no false tool call), but the parser **strips the tag** from the
  content. `tests/health_check.py` warns about it.

## Benchmarks you can rerun

- `tests/general_bench.py <label> --url http://localhost:8000` — the table above.
- `tests/replay_load.py <label> --data your_conversations.jsonl` — replays your own agent conversations, N in parallel.
- `tests/health_check.py` — reasoning efforts, tool call, literal tool tag, prefix-cache reuse (exit code 0 = OK).
- `tests/needle_test.py --tokens 200000` — prefill speed and needle retrieval with synthetic filler (no external data).

## Credits

RadixArk (NVFP4 checkpoint, DFlash2 drafter), the vLLM and SGLang teams, and the DGX Spark community recipes that
showed the way (rnijhara, tonyd2wild, LowKey88). FR-Spec for the reduced draft vocabulary idea.

AI assistance (Claude) was used to write the patches, run the measurements and draft this README; every number was
measured on our hardware and the results were reviewed by the author.

## License

Apache-2.0 (the patches modify vLLM, Apache-2.0).
