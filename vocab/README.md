# Public reduced draft vocabulary for Qwen4-35B-A3B

FR-Spec-style reduced vocabulary for a speculative-decoding draft/MTP head: restrict the
draft model's output to the ids that actually occur in a representative corpus, while the
target model still verifies against the full vocabulary. A near-miss in the draft head never
changes the exact output — it only changes how often the draft proposes a token at all.

Built on CPU only, inside the recipe's Docker image (`qwen4-vllm:recipe`).

## Files

| File | Description |
|---|---|
| `draft_vocab_en_code_48k.npy` | sorted `int64` array, 48,032 token ids (top 48,000 by frequency + 32 special/added tokens not already in the top 48,000) |
| `draft_vocab_en_code_32k.npy` | sorted `int64` array, 32,032 token ids (top 32,000 + the same 32 extra special/added tokens) |
| `coverage_report.json` | held-out coverage per domain, machine-readable |
| `build_vocab.py` | the script below, as run |
| `bench.jsonl` | speed measured with each list (`tests/general_bench.py`) |
| `bench.jsonl` | speed measured with each list (`tests/general_bench.py`) |

Full tokenizer vocabulary size: **248,320**. Special/added tokens: **33** (`<|im_start|>`,
`<|im_end|>`, `<|endoftext|>`, `<think>`/`</think>`, `<tool_call>`/`</tool_call>`, vision/audio
placeholders, etc.) — one of them already falls inside the natural top-48,000, hence 48,032
rather than 48,033.

## Tokenizer

The model's own tokenizer, loaded directly from the local Hugging Face cache with
`trust_remote_code=True` (custom `Qwen4Tokenizer`, tiktoken-based BPE, 248,320 ids):

```
local-inference-lab/Qwen4-35B-A3B-NVFP4
snapshot 2dcbb0bfb2aa3144d979d588ed01c97732aa5bee
~/.cache/huggingface/hub/models--local-inference-lab--Qwen4-35B-A3B-NVFP4/snapshots/2dcbb0bfb2aa3144d979d588ed01c97732aa5bee/
```

(The `RadixArk/Qwen4-35B-A3B-NVFP4` snapshot's `tokenizer-compat/` folder carries the identical
vocabulary as a plain HF tokenizer and works as a fallback if `trust_remote_code` is refused.)

## Method

1. Load the tokenizer above.
2. For four domains, stream public, non-gated Hugging Face Hub datasets **by HTTP range
   request** (`huggingface_hub.HfFileSystem` + `pyarrow.parquet.ParquetFile.read_row_group`,
   column-pruned) — this reads only the row groups actually tokenized, not whole dataset
   files, keeping total network/disk use far under the 3 GB budget. Tokenize each text with
   `add_special_tokens=False` and accumulate per-id counts with `numpy.bincount`, until each
   domain reaches ~25M counted tokens (100,106,829 tokens total across the four domains).
3. Sum the four domains' counts, take the top 48,000 (resp. 32,000) ids by frequency, and union
   with every special/added token id, regardless of its frequency.
4. Measure coverage (% of token *occurrences*, not types) of each reduced vocabulary on
   **held-out** text — a different split/shard than the one counted — per domain, plus a French
   Wikipedia sample that was **never counted**, to show what such a vocabulary built only from
   English + code + agentic data does *not* cover.

## Sources (exact repo ids, revisions, licenses)

| Domain | Dataset | Revision (`sha`) | License | File(s) used for counting | File(s) used for held-out |
|---|---|---|---|---|---|
| General English prose | `Salesforce/wikitext` (`wikitext-103-raw-v1`) | `b08601e04326c79dfdd32d625aee71d232d685c3` | CC-BY-SA-3.0 / GFDL | `train-00000-of-00002.parquet` (row groups 0..~250 of 901) | `validation-00000-of-00001.parquet` (whole file, small) |
| English chat/assistant | `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | MIT | `data/train_sft-00000-of-00003-*.parquet` | `data/test_sft-00000-of-00001-*.parquet` |
| Source code, multi-language | `codeparrot/github-code-clean` | `c48d40f9e70f0196f8236901ee35807f7d6c44c0` | Apache-2.0 (repo card); dataset is itself filtered to only include files whose source GitHub repo carries a permissive OSS license (field `license` per row: apache-2.0, mit, bsd-3-clause, …) | `data/train-00034-of-00880.parquet` (13 row groups; Java, C, PHP, JavaScript, HTML, Markdown, C++, Python, C#, Ruby, Go, TypeScript, CSS, Shell, Scala, Rust, SQL, … naturally mixed within the shard) | `data/train-00100-of-00880.parquet` (a different shard) |
| Agentic / tool-calling | `glaiveai/glaive-function-calling-v2` | `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac` | Apache-2.0 | `glaive-function-calling-v2.json`, records 0–49,999 | same file, records 50,000+ (disjoint range) |
| French (held-out only, **not** in the counted corpus) | `wikimedia/wikipedia` (`20231101.fr`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | CC-BY-SA-3.0 / GFDL | — | `20231101.fr/train-00000-of-00017.parquet` (first row groups only, via range reads) |

All five datasets are public and ungated on the Hub; no login/token was used or required.
Datasets considered and **skipped** because they require accepting gated terms (HTTP 401
without authentication): `bigcode/the-stack-smol` (would have been the code source) and
`Salesforce/xlam-function-calling-60k` (would have been an alternative agentic source).
`codeparrot/github-code-clean` and `glaiveai/glaive-function-calling-v2` were used instead —
both open, no login.

## Coverage on held-out text

Percent of token **occurrences** (not unique token types) in held-out text covered by each
reduced vocabulary:

| Domain | Held-out tokens | Coverage, 48k vocab | Coverage, 32k vocab |
|---|---|---|---|
| General English prose (wikitext-103 validation) | 257,604 | 98.54% | 96.49% |
| English chat/assistant (ultrachat test split) | 3,014,295 | 98.87% | 97.30% |
| Source code, multi-language (different shard) | 3,027,362 | 95.05% | 92.21% |
| Agentic / tool-calling (disjoint record range) | 3,011,810 | 99.46% | 98.74% |
| **French** (never in the counted corpus) | 3,045,118 | **74.87%** | **69.68%** |

As expected, a vocabulary built only from English prose, English chat, multi-language source
code and English-language agentic JSON covers English and code text at 92–99%, but misses
roughly a quarter (48k) to a third (32k) of French token occurrences — this reduced vocabulary
is not suitable as a draft vocabulary for French-heavy traffic.

## How it was built (commands)

Disk/memory guard, then the build itself — CPU only (no `--gpus`), so it can run next to a serving model:

```bash
# guard: stop if < 40 GB free; never use --gpus
df -h /
free -h

# runtime deps not in the base image (installed into a dir mounted at /work/lib,
# never touching the read-only model cache)
docker run --rm --entrypoint pip3 \
  -v $PWD/vocab:/work \
  qwen4-vllm:recipe install --no-cache-dir --target /work/lib pyarrow pandas

# the build itself (~100M tokens counted, ~12M held out, ~90 s wall clock,
# <300 MB downloaded — only the glaive-function-calling-v2.json file is fetched in full,
# everything else is read via HTTP range requests on parquet row groups)
docker run --rm --name vocab-build --entrypoint python3 --memory=6g --memory-swap=6g \
  -e PYTHONPATH=/work/lib \
  -v ~/.cache/huggingface:/hf:ro \
  -v $PWD/vocab:/work \
  qwen4-vllm:recipe /work/build_vocab.py
```

`--memory=6g --memory-swap=6g` caps the CPU job well below the memory left free next to a
running model, and disables extra swap for the container so
a runaway job fails fast inside the container rather than dragging the whole host into swap.

## Loading the vocabulary

```python
import numpy as np
vocab_ids = np.load("draft_vocab_en_code_48k.npy")   # or _32k.npy
# vocab_ids: sorted int64 array of token ids to keep in the draft/MTP head's output layer
```

## Measured speed

One GB10, `local-inference-lab/Qwen4-35B-A3B-NVFP4`, MTP3, GDN state bf16, `launch/serve.sh`, `tests/general_bench.py`
(English prompts). Tokens/s of decode.

| | no list | 48k list | **32k list** |
|---|---|---|---|
| 1 stream — prose / chat / code (greedy) | 48 / 50 / 61 | 67 / 68 / 85 | **67 / 66 / 91** |
| 4 streams (total) | 121 | 143 | **151** |
| 8 streams (total) | 174 | 194 | **208** |
| draft tokens accepted | 46% | 43% | 43% |

The 32k list is the better default for English and code: same acceptance, cheaper draft head. For other languages,
build your own with `tools/make_draft_vocab.py` (this list covers only ~70–75% of French tokens).
