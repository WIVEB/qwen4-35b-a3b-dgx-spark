# Qwen4-35B-A3B on one DGX Spark / GB10 — tuned for agentic workloads

A measured vLLM recipe for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (NVFP4) on a single NVIDIA GB10
box (DGX Spark and its OEM versions), tuned for **agentic workloads**: several requests in flight, long contexts,
tool calls. Tested on an ASUS Ascent GX10.

It runs in production on our box for a multi-agent assistant (kanban workers, sub-agents, memory service).

## TL;DR

Headline decode and prefill throughput on one GB10 (ASUS Ascent GX10, 512k max context, FP8 KV cache; all numbers from `results/`):

| Stack (1× NVIDIA GB10, 512k ctx, FP8 KV) | 1 stream (prose / chat / code) | 4 streams | 8 streams | Prefill (100k) |
|---|---|---|---|---|
| Stock vLLM (`RadixArk`, MTP3, no patches) | 44 / 36 / 54 tok/s | 106 | 154 | ~3,900 tok/s |
| Recipe defaults (`local-inference-lab`, MTP2, 32k vocab, bf16 GDN, chunk 8192) | 71–75 / 71–75 / 90–93 tok/s | 157–165 | 194–211 | 6,217–6,380 tok/s |
| + opt-in INT8 Marlin (`LM_HEAD_INT8=1 DRAFT_LM_HEAD_INT8=1 MTP_INT8=1`, 48k) | **86 / 78–81 / 105 tok/s** | **177–178** | **254** | **6,380 tok/s** |

*(16 concurrent streams: **344 tok/s** total with MTP2 / **369 tok/s** with MTP1; KV cache: **56.9 GiB** / ~4.5M+ tokens with `MTP_INT8=1` and Engram on disk.)*

- **Pick the drafter by concurrency, not by number of users.** An agentic coding setup (sub-agents, parallel tool
  calls) keeps 4–8 requests in flight even for one person: use the **native MTP head (2 tokens) with a reduced draft
  vocabulary**. DFlash2 only pays off for strictly sequential use (plain chat, one-shot code generation).
- **A reduced draft vocabulary is the biggest single lever for MTP**: with the public English+code list shipped in
  `vocab/` (32k ids): **+31–50% single-stream, +20–25% under load**, outputs unchanged. For other languages or your own
  traffic, build one with `tools/make_draft_vocab.py`, **from what the model itself generates** (`--generated-only`:
  reasoning and tool calls included, since they are most of the drafted tokens on an agentic workload). On our French
  agentic traffic, rebuilding our list from 4 days of the model's own outputs took accepted tokens per step from 2.94
  to 3.26 (+11%; real traffic, 270k decode steps over the day before vs 1.65M overnight after, same model and settings).
- **Put the n-gram (Engram) table on disk**: the KV cache goes from ~1.8M to ~4.5M tokens, and it was also faster than keeping
  the table in memory at the same GPU clock (decode 80 vs 60 tok/s at 1k context, 82 vs 72 at 100k).
- **Store the GDN state in bf16** (`--mamba-ssm-cache-dtype bfloat16`; the checkpoint asks float32): +5–8%, quality
  within run-to-run noise in our token-level test. Default in `launch/serve.sh`.
- **Set `--max-num-batched-tokens 8192`.** vLLM deliberately puts the GB10 on its small tier (2048 tokens per prefill
  chunk); 8192 made prefill ~1.6x faster (6,200 tok/s on a 100k prompt) with no decode loss. Default in `launch/serve.sh`.
- **Draft 2 tokens with the original MTP head, 3 with Qwen's updated one.** The NVFP4 checkpoints ship Qwen4's
  original MTP head, trained for one step: on prose a second drafted token is kept ~47% of the time when the first
  was, a third only ~29%, and MTP2 beat MTP3 in every run (+3–5% single-stream, ~+10% at 4 streams, ~+7% at 8; the
  initial drafter-comparison table below was measured with MTP3). Qwen's 2026-12-07 update retrained the head for
  several steps; grafted onto the checkpoint (`tools/graft_mtp.py`), **MTP3** becomes worth it: code 107 → 126 tok/s
  single-stream, prose and multi-stream within noise, chat single-stream −1 to −13%. `launch/serve.sh` keeps MTP2, the right default for the original head.
- **The `local-inference-lab` repo now serves its QAD release** (revision `ec22828e`, 2026-12-07; MXFP8 `lm_head`).
  It needs `QUANT_LM_HEAD=1` with this recipe's image. Against the earlier revision: −7% to +3% under load, −4% on
  code and up to −15% on chat single-stream, and a clearly better score on our own conversations (mean token log-prob
  +0.20 to +0.38). The earlier revision
  `2dcbb0bf`, used for most measurements below, can no longer be downloaded.
- **Optional INT8 Marlin (`LM_HEAD_INT8=1`, `DRAFT_LM_HEAD_INT8=1`, `MTP_INT8=1`):** quantizes the target `lm_head`,
  the sliced MTP draft head, and the entire bf16 MTP draft layer (7 dense linears + 256 MoE experts) at load time
  through Marlin W8A16. `DRAFT_LM_HEAD_INT8` and `MTP_INT8` are mathematically lossless (target weights untouched) and
  push 8-stream decode to **254 tok/s** while freeing **+0.93 GiB** of KV cache.
- **Run the memory watchdog.** The GB10 does not OOM-kill: it freezes.
- **Expect thermal throttling on long prefills.** A 200k–400k prompt heats the box to ~83 C and the GPU clock drops from
  ~2,500 to as low as 1,400 MHz; benchmark with the clock guard (`--wait-clock`, see below) or numbers drift by 10–15%.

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

### Draft depth and other serving knobs

`local-inference-lab` NVFP4, public 32k draft vocabulary, GDN bf16, chunk 8192. `tests/general_bench.py` (tok/s), repeated
runs shown as ranges. Raw data: `results/gx10-mtp-depth-tuning-2026-12-05.jsonl`.

| | 1 stream prose / chat / code | 4 streams | 8 streams | accepted |
|---|---|---|---|---|
| MTP1 | 69 / 72 / 77 | 157 | 207 | 76% |
| **MTP2** (3 runs) | **71–75 / 71–75 / 90–93** | **157–165** | **194–211** | 56–59% |
| MTP3 (2 runs) | 68 / 69–71 / 85–88 | 145–147 | 192 | 42% |
| MTP4 | 62 / 62 / 82 | 130 | 167 | 32% |

Acceptance by draft position (`tests/accept_per_position.py`, MTP3). First number: share of all drafts whose
token at that position was kept (vLLM's per-position counters). In brackets: the same, given the previous position was
kept.

| request | position 1 | position 2 | position 3 |
|---|---|---|---|
| prose, no reasoning | 69% | 34% (49%) | 10% (29%) |
| chat, no reasoning | 72% | 30% (42%) | 9% (30%) |
| code, no reasoning | 86% | 57% (66%) | 26% (46%) |
| prose, reasoning `low` | 66% | 29% (44%) | 9% (31%) |

Each extra position is kept less often, and on this MoE every verified draft token reads its own experts: the third
position (kept in 9-10% of drafts outside code) costs more than it returns. A head fine-tuned for several steps is the lever left on this side.

Measured and not kept (MTP2 or MTP3, within noise or worse): `--async-scheduling-depth` 2 or 4 (3 kept),
`cudagraph_mode FULL_AND_PIECEWISE` (already vLLM's default here, so that run only measured run-to-run noise), `index_share_for_mtp_iteration:false`
(same acceptance, same speed), `--load-format instanttensor` (no faster start once the weights are in page cache).
`draft_lm_head_quantization: fp8` does not start together with the reduced draft vocabulary (the quantized head has a
different weight layout); `DRAFT_LM_HEAD_INT8=1` (below) solves that through Marlin W8A16. Even with the 2x smaller
INT8 draft head (94 MiB at 48k rows), MTP3 beat MTP2 only on pure code (107.7 tok/s greedy) while losing on prose,
chat, and 8 streams (197 vs 218 tok/s): MTP2 remains the right default. Also tested and rejected: forcing
`torch.compile` (`VLLM_USE_BREAKABLE_CUDAGRAPH=0` + `--compilation-config.mode 3`) — `Qwen4Exp` does not support
`torch.compile`, so vLLM drops piecewise prefill graphs (`FULL_DECODE_ONLY`) and falls back from `vllm_c` to native
`rms_norm`/`rotary_embedding`.

### INT8 Marlin heads and MTP layer (optional)

The target's output head (248,320 x 2,048) stays bf16 in both NVFP4 checkpoints: ~1 GB read on every decode step.
`patches/lmhead` quantizes it at load time to INT8, one scale per vocabulary row, and runs it through vLLM's GPTQ-Marlin
W8A16 kernel (activations stay bf16). Head GEMM alone: 4.4 → 2.2 ms. FP8 through Marlin was as fast but with ~3x the
logit error (2.5% vs 0.9%); `torch._scaled_mm` row-wise FP8 returned inf on this GB10.

MTP2, two alternating runs each (tok/s):

| | 1 stream prose / chat / code | 4 streams | 8 streams |
|---|---|---|---|
| bf16 head | 74, 72 / 76, 74 / 92, 85 | 164, 165 | 210, 215 |
| INT8 head | 79, 74 / 85, 74 / **98, 96** | 172, 162 | 243, 212 |

Code is faster in both runs (+9%); elsewhere the mean is +2–7%, within run-to-run noise. Token-level quality on held-out
conversations is unchanged: top-1 agreement with the bf16 head 83.3 / 74.3 / 72.4% (long after 4k / long before 4k /
short) vs 83.3 / 74.4 / 72.3% between two bf16 runs. Costs ~0.5 GB of memory (the bf16 head is kept for the reduced draft
vocabulary). Off by default until we have more runs.

`DRAFT_LM_HEAD_INT8=1` (`VLLM_MTP_DRAFT_INT8=1`, inside `patches/frspec/patch_mtp_draft_vocab.py`) applies the same
Marlin W8A16 quantization to the sliced MTP draft head (`188 -> 94 MiB` per draft step at 48k rows, `125 -> 62 MiB` at
32k) and frees the temporary bf16 slice right after repacking. Outputs remain identical because the target model still
verifies every drafted token. `MTP_INT8=1` (`VLLM_MTP_INT8=1`, `patches/mtp/patch_mtp_layer_int8.py`) goes one step further on the draft side:
in both NVFP4 checkpoints the entire MTP layer (7 dense projections + 256 routed MoE experts, ~1.7 GB) stays
unquantized bf16. Quantizing those 7 linears and 256 experts to INT8 Marlin W8A16 at load time frees the bf16 copies
(`1,536 -> 768 MiB` for the MTP MoE, `+0.93 GiB` KV cache: `56.00 -> 56.93 GiB`) with zero possible output drift
(target weights are untouched).

Back-to-back isolated runs on kernel `7.0.0-1027-nvidia`, performance cores (`5-9,15-19`), `MTP2`, 48k vocab,
`LM_HEAD_INT8=1`, `DRAFT_LM_HEAD_INT8=1`, GPU clock locked at 2,520–2,522 MHz (`results/gx10-mtp-int8-2026-12-06.jsonl`):

| | 1 stream prose / chat / code (greedy) | 4 streams | 8 streams | accepted | KV cache |
|---|---|---|---|---|---|
| `DRAFT_LM_HEAD_INT8=1` (bf16 MTP layer) | 84.6 / 80.7 / 101.4 | 178.3 | 234.9 | 2.15 tok/step | 56.00 GiB |
| + **`MTP_INT8=1`** (INT8 MTP layer) | **86.2** / 77.5 / **104.9** | 177.4 | **253.6 (+8.0%)** | 2.14 tok/step | **56.93 GiB** |

The biggest win is under concurrency (`+18.7 tok/s` at 8 streams, max temp `63.0 -> 60.6 °C`), where 8 active requests
previously read dozens of unquantized bf16 MTP experts twice per step. Both `DRAFT_LM_HEAD_INT8` and `MTP_INT8` are
opt-in (`0` by default).

### Qwen's updated MTP head and the QAD release (2026-12-08)

Every row but the last: MTP drafter with our **private** 48k draft vocabulary (French + code traffic, not shipped),
`LM_HEAD_INT8=1 DRAFT_LM_HEAD_INT8=1 MTP_INT8=1`, 1M context, FP8 KV, GDN bf16, chunk 8192, 16 sequences. Last row: this
recipe as shipped (`launch/serve.sh`, public 48k English+code list, 512k context, 16 sequences). GPU clock guard on all. `tests/general_bench.py`, greedy, single runs unless noted (run-to-run noise ~5%).
Raw data: `results/gx10-mtp-graft-qad-2026-12-08.jsonl`.

| checkpoint + MTP head | depth | 1 stream prose / chat / code | 4 / 8 / 16 streams | tokens per step |
|---|---|---|---|---|
| rev `2dcbb0bf`, original head | MTP2 | 83.8 / 78.3 / 106.8 | 182.5 / 232.5 / 388.8 | 2.17 |
| rev `2dcbb0bf` + Qwen head 2026-12-07 | MTP2 | 92.2 / 90.0 / 106.6 | 181.0 / 243.0 / 398.9 | 2.24 |
| rev `2dcbb0bf` + Qwen head 2026-12-07 (2 runs) | MTP3 | 83.4–92.6 / 78.0–88.9 / **126.3–127.0** | 185.3–188.2 / 236.0–239.3 / 385.4–398.4 | 2.55 |
| QAD `ec22828e` + Qwen head 2026-12-07 | MTP3 | 88.6 / 75.2 / 121.2 | 172.4 / 246.1 / 379.4 | 2.54 |
| same, full draft vocabulary, bf16 draft head | MTP3 | 72.3 / 81.5 / 106.4 | 167.5 / 228.2 / 352.5 | 2.64 |
| same, reduced vocabulary with a bf16 draft head | MTP3 | 76.4 / 71.2 / 120.5 | 173.3 / 234.3 / — | 2.54 |
| **QAD + Qwen head, `serve.sh`, public 48k list** | MTP3 | **91.4 / 94.2 / 116.6** | **180.9 / 258.7** / — | 2.56 |

With the updated head, the second draft position is kept far more often when the first was: on rev `2dcbb0bf`, 49 →
57% on prose and 66–67 → 86% on code. By position (`tests/accept_per_position.py`, QAD, MTP3, full draft vocabulary;
share of all drafts, in brackets given the previous position was kept):

| request | position 1 | position 2 | position 3 |
|---|---|---|---|
| prose, no reasoning | 71% | 43% (60%) | 25% (58%) |
| chat, no reasoning | 67% | 38% (57%) | 21% (56%) |
| code, no reasoning | 89% | 77% (86%) | 68% (88%) |

GSM8K (`tests/gsm8k_accept.py`, 50 questions, greedy, no reasoning): rev `2dcbb0bf` + updated head, MTP3: 3.23–3.26
tokens per step, 50/50; QAD, full draft vocabulary: 3.44, 50/50; QAD with the reduced vocabulary and INT8 draft head:
3.24, 49/50; the recipe as shipped (public 48k list): 3.37, 50/50.

On the QAD checkpoint our private (French-heavy) draft vocabulary costs acceptance on these English prompts, most on
chat (position 1: 67 → 55%; the INT8 draft head is not the cause, a bf16 one gives 57%), but each draft step reads far less: +23% prose and +14% code single-stream, +3/+8/+8% at 4/8/16 streams,
−8% on chat single-stream. Quality: on our own conversations (private data, teacher-forced), the QAD checkpoint's
mean token log-prob is +0.20 to +0.38 above rev `2dcbb0bf` depending on length, with 72–84% top-1 agreement between
the two. `LM_HEAD_INT8` is inert on it (its `lm_head` is already MXFP8).

### Long context, 16 streams and thermals

`local-inference-lab` NVFP4, MTP2, public 32k draft vocabulary, INT8 `lm_head`, GDN bf16, chunk 8192. Every section
waited for the GPU clock plateau (`--wait-clock 2350`, 180 s max) and records the mean/min clock
(`tests/gpu_clock.py`). Raw data: `results/gx10-long-context-thermal-2026-12-05.jsonl`.

| context | prefill tok/s | decode tok/s (1 stream) | GPU clock mean / min |
|---|---|---|---|
| 1k | — | 80 | 2,485 / 2,431 MHz |
| 50k | 6,481 | 77 | 2,476 / 2,457 MHz |
| 100k | 6,380 | 82 | 2,448 / 2,398 MHz |
| 200k | 5,858 | 72 | 2,195 / 1,761 MHz |
| 418k | 4,944 | 71 | 1,975 / 1,391 MHz |

Decode does not slow down with context up to 100k (the QSA sparse attention does its job); past 200k the long prefill
heats the box and the clock drops, which explains most of the remaining loss. Same settings, short prompts at full
clock: 79 / 89 / 93 tok/s single stream (prose / chat / code), 175 / 231 / **344** tok/s total at 4 / 8 / 16 streams.
MTP1 overtakes MTP2 only at 16 streams (369 vs 344 tok/s; 168 vs 175 at 4, 218 vs 231 at 8). Measured and not kept:
the n-gram table in memory (slower, see TL;DR) and `--kernel-config.sparse_indexer_topk_backend persistent` (same speed).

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
#    optional: QAD checkpoint + Qwen's updated MTP head (2026-12-07), for MTP=3
L=ec22828e5c35e505b43c195133deb49a97e1c851   # local-inference-lab QAD release (MXFP8 lm_head)
hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 --revision $L
Q=e45bb9529f2e6c3f4c2c91984926a3e1619f296d   # Qwen/Qwen4-35B-A3B revision with the updated MTP head
hf download Qwen/Qwen4-35B-A3B --revision $Q model.safetensors.index.json
hf download Qwen/Qwen4-35B-A3B --revision $Q $(python3 -c "import json,glob; wm=json.load(open(glob.glob('$HOME/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/$Q/model.safetensors.index.json')[0]))['weight_map']; print(*sorted({f for k,f in wm.items() if k.startswith('mtp.')}))")
docker run --rm --entrypoint python3 -v ~/.cache/huggingface:/hf -v $PWD/tools:/tools qwen4-vllm:recipe /tools/graft_mtp.py \
  /hf/hub/models--local-inference-lab--Qwen4-35B-A3B-NVFP4/snapshots/$L /hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/$Q /hf/local/qwen4-qad-mtp-graft

# 3. reduced draft vocabulary: the public English+code list ships in vocab/ ...
cp vocab/draft_vocab_en_code_32k.npy draft_vocab.npy
#    ... or build one from text that looks like YOUR traffic (other languages, your domain)
python3 tools/make_draft_vocab.py --size 32000 --out draft_vocab.npy my_logs.jsonl my_code.txt

# 4. serve (port 8000, OpenAI-compatible) -- or: docker compose up -d (docker-compose.yml, MTP2)
DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh            # MTP2, recommended
MODEL=local-inference-lab/Qwen4-35B-A3B-NVFP4 DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh   # ~7% faster
MODEL=local-inference-lab/Qwen4-35B-A3B-NVFP4 DRAFT_VOCAB=$PWD/draft_vocab.npy LM_HEAD_INT8=1 DRAFT_LM_HEAD_INT8=1 MTP_INT8=1 launch/serve.sh  # fastest (opt-in INT8 Marlin)
MODEL=/root/.cache/huggingface/local/qwen4-qad-mtp-graft QUANT_LM_HEAD=1 MTP=3 DRAFT_VOCAB=$PWD/draft_vocab.npy DRAFT_LM_HEAD_INT8=1 MTP_INT8=1 launch/serve.sh  # QAD + updated MTP head
DRAFTER=dflash DRAFT_VOCAB=$PWD/draft_vocab.npy launch/serve.sh   # sequential use only

# 5. memory watchdog (restarts the container before the box freezes)
sudo cp tools/mem-watchdog.sh /usr/local/sbin/ && sudo cp tools/mem-watchdog.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now mem-watchdog
```

All settings are environment variables documented at the top of `launch/serve.sh`.

## What the patches do

| Patch | Purpose |
|---|---|
| `frspec/patch_mtp_draft_vocab.py` | The MTP draft step scores only the ids in `DRAFT_VOCAB` (970 → 188 MiB read per drafted token with 48k ids, or → 94 MiB with `DRAFT_LM_HEAD_INT8=1` via Marlin W8A16). The target still verifies on the full vocabulary: outputs are identical. Idea from FR-Spec (frequency-ranked speculative sampling). With an MXFP8 head (QAD release), only the kept rows are dequantized. |
| `lmhead/patch_lm_head_int8.py` | INT8 weight-only target `lm_head` through Marlin, quantized after the weights load (`LM_HEAD_INT8=1`). Leaves a head the checkpoint already quantizes alone. |
| `qad/patch_lm_head_quant_config.py` | Lets the target and MTP `lm_head` load the checkpoint's own quantization (`QUANT_LM_HEAD=1`, required by the QAD release's MXFP8 head). Fixed upstream by vLLM #70214 / #71999; skipped on images that have it. |
| `mtp/patch_mtp_layer_int8.py` | INT8 weight-only MTP draft layer (7 dense linears + 256 MoE experts, 1,536 → 768 MiB) through Marlin W8A16 (`MTP_INT8=1`, lossless). |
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
- Adaptive verification does not work with the n-gram table's attention backend; `--async-scheduling-depth` must be ≥ 2 (its default);
  `suffix` decoding is refused for Qwen4Exp.
- Without reasoning (`none`), the model occasionally gets simple facts wrong; health checks use arithmetic.
- A literal `<tool_call>` quoted in prose stays text (no false tool call), but the parser **strips the tag** from the
  content. `tests/health_check.py` warns about it.
- **Kernel 7.0 (`DGX OS 7.6.0`) CPU placement:** pinning vLLM to the efficiency cores (`0-4,10-14`) loses ~20% on
  single-stream decode (63 vs 80 tok/s prose, 81 vs 99 code) while 8-stream throughput is unchanged. Keep
  `--cpuset-cpus 5-9,15-19` as in `launch/serve.sh`.
- **24/7 stability on GB10 (EC mailbox & watchdogs):** Linux's 11-minute NTP RTC sync writes through UEFI `rtc-efi` to
  the same EC mailbox (`FF-A 0x8003`) used by ACPI/fan traffic without serialization. Switch to `chrony` with `rtcsync`
  commented out, and arm the `sbsa-gwdt` hardware watchdog (`RuntimeWatchdogSec=30s`) plus `kernel.panic_on_rcu_stall=1`.
  Note also that kernel `7.0.0-1027-nvidia` builds `nvidia-ffa-ec` in-tree and binds `arm-ffa-17` (`dgx_ec_oem_uuid`),
  which conflicts with community fan drivers' stale-pending recovery path.

## Benchmarks you can rerun

- `tests/general_bench.py <label> --url http://localhost:8000 [--streams 4,8,16] [--wait-clock 2350]` — the tables above;
  run it on the server's host so `--wait-clock` can read the GPU clock.
- `tests/replay_load.py <label> --data your_conversations.jsonl` — replays your own agent conversations, N in parallel.
- `tests/health_check.py` — reasoning efforts, tool call, literal tool tag, prefix-cache reuse (exit code 0 = OK).
- `tests/accept_per_position.py <label>` — draft acceptance at each position, by request type (where the drafter falls off).
- `tests/long_context_bench.py <label> --lengths 1000,100000,200000 --wait-clock 2350` — prefill and decode vs context length.
- `tests/needle_test.py --tokens 200000` — prefill speed and needle retrieval with synthetic filler (no external data).

## Credits

RadixArk (NVFP4 checkpoint, DFlash2 drafter), the vLLM and SGLang teams, and the DGX Spark community recipes that
showed the way (rnijhara, tonyd2wild, LowKey88). FR-Spec for the reduced draft vocabulary idea.

AI assistance (Claude) was used to write the patches, run the measurements and draft this README; every number was
measured on our hardware and the results were reviewed by the author.

## License

Apache-2.0 (the patches modify vLLM, Apache-2.0).
