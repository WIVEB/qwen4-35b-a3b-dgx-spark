#!/usr/bin/env python3
"""
Build a public, reduced draft vocabulary (FR-Spec style) for Qwen4-35B-A3B.

Runs entirely on CPU, inside the qwen4-vllm:recipe image, reading:
  - the model's own tokenizer from the local HF cache (trust_remote_code)
  - open, non-gated Hugging Face Hub datasets, read with range requests
    (HfFileSystem + pyarrow row groups) so only the bytes actually used
    are downloaded -- no full-repo clones.

Method: tokenize a roughly-balanced sample of English prose, English
chat/assistant dialogue, multi-language source code and agentic/tool-call
JSON with the target tokenizer, count token-id frequencies across that
corpus, and keep the N most frequent ids plus every special/added token.
This is the same idea as FR-Spec (Yuan et al., 2025): restrict the MTP/
draft model's output vocabulary to the ids that actually occur in a
representative corpus; the target model always verifies against the
full vocabulary, so a near-miss here never changes the exact output,
only how often the draft head proposes a token at all.

Output (all under /work, i.e. the vocab/ folder mounted there):
  draft_vocab_en_code_48k.npy   -- sorted int64 ids, ~48000 + specials
  draft_vocab_en_code_32k.npy   -- sorted int64 ids, ~32000 + specials
  coverage_report.json          -- per-domain coverage, held-out
"""
import collections
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from transformers import AutoTokenizer

MODEL_PATH = "/hf/hub/models--local-inference-lab--Qwen4-35B-A3B-NVFP4/snapshots/2dcbb0bfb2aa3144d979d588ed01c97732aa5bee/"
OUT_DIR = "/work"
CORPUS_DIR = "/work/corpus"
os.makedirs(CORPUS_DIR, exist_ok=True)

# Per-domain token budgets. Kept modest (CPU-only tokenization, shared
# GB10 memory with a serving model) while staying well inside the
# "100-200M tokens total is plenty" guidance.
COUNT_TARGET_PER_DOMAIN = 25_000_000   # English prose / chat / code / agentic
HELDOUT_TARGET_PER_DOMAIN = 3_000_000  # held-out coverage check, per domain
FRENCH_HELDOUT_TARGET = 3_000_000      # French: held-out only, never counted

TOP_K_LARGE = 48_000
TOP_K_SMALL = 32_000

fs = HfFileSystem()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
log(f"loading tokenizer from {MODEL_PATH}")
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
VOCAB_SIZE = len(tok)
SPECIAL_IDS = sorted(set(tok.all_special_ids) | set(tok.get_added_vocab().values()))
log(f"vocab_size={VOCAB_SIZE} num_special_or_added={len(SPECIAL_IDS)}")


# ---------------------------------------------------------------------------
# Corpus readers -- all via HTTP range requests (HfFileSystem), no full
# dataset downloads. Each yields plain-text strings.
# ---------------------------------------------------------------------------
def iter_parquet_rows(hf_path, columns, row_group_start=0, row_group_stop=None):
    with fs.open(hf_path, "rb") as f:
        pf = pq.ParquetFile(f)
        stop = pf.num_row_groups if row_group_stop is None else min(row_group_stop, pf.num_row_groups)
        for i in range(row_group_start, stop):
            tbl = pf.read_row_group(i, columns=columns)
            cols = {c: tbl.column(c).to_pylist() for c in columns}
            for row_vals in zip(*[cols[c] for c in columns]):
                yield dict(zip(columns, row_vals))


def wikitext_texts(row_group_start, row_group_stop, split="train-00000-of-00002"):
    path = f"datasets/Salesforce/wikitext/wikitext-103-raw-v1/{split}.parquet"
    for row in iter_parquet_rows(path, ["text"], row_group_start, row_group_stop):
        t = row["text"].strip()
        if len(t) > 20:
            yield t


def ultrachat_texts(row_group_start, row_group_stop, fname):
    path = f"datasets/HuggingFaceH4/ultrachat_200k/data/{fname}"
    for row in iter_parquet_rows(path, ["messages"], row_group_start, row_group_stop):
        parts = [f"{m['role']}: {m['content']}" for m in row["messages"]]
        text = "\n".join(parts)
        if len(text) > 20:
            yield text


def code_texts(row_group_start, row_group_stop, shard):
    path = f"datasets/codeparrot/github-code-clean/data/{shard}.parquet"
    for row in iter_parquet_rows(path, ["code", "language"], row_group_start, row_group_stop):
        t = row["code"]
        if t and len(t.strip()) > 10:
            yield t


def wikipedia_fr_texts(row_group_start, row_group_stop):
    path = "datasets/wikimedia/wikipedia/20231101.fr/train-00000-of-00017.parquet"
    for row in iter_parquet_rows(path, ["text"], row_group_start, row_group_stop):
        t = row["text"].strip()
        if len(t) > 20:
            yield t


def glaive_records():
    local_path = os.path.join(CORPUS_DIR, "glaive-function-calling-v2.json")
    if not os.path.exists(local_path):
        log("downloading glaive-function-calling-v2.json (single file, ~271MB)")
        hf_hub_download(
            "glaiveai/glaive-function-calling-v2",
            "glaive-function-calling-v2.json",
            repo_type="dataset",
            local_dir=CORPUS_DIR,
        )
    import ijson

    with open(local_path, "rb") as f:
        for rec in ijson.items(f, "item"):
            yield rec


def glaive_texts(start_idx, stop_idx):
    for i, rec in enumerate(glaive_records()):
        if i < start_idx:
            continue
        if stop_idx is not None and i >= stop_idx:
            break
        text = (rec.get("system") or "") + "\n" + (rec.get("chat") or "")
        if len(text.strip()) > 20:
            yield text


# ---------------------------------------------------------------------------
# Tokenize + count
# ---------------------------------------------------------------------------
def accumulate(text_iter, target_tokens, batch_size=32):
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    total = 0
    batch = []

    def flush(batch):
        nonlocal total
        if not batch:
            return
        enc = tok(batch, add_special_tokens=False)["input_ids"]
        for ids in enc:
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.int64)
            counts[:] += np.bincount(arr, minlength=VOCAB_SIZE)
            total += arr.shape[0]

    for text in text_iter:
        batch.append(text)
        if len(batch) >= batch_size:
            flush(batch)
            batch = []
            if total >= target_tokens:
                return counts, total
    flush(batch)
    return counts, total


def run_domain(name, count_iter_factory, heldout_iter_factory):
    log(f"=== domain: {name} === counting (target {COUNT_TARGET_PER_DOMAIN:,} tokens)")
    t0 = time.time()
    counts, total = accumulate(count_iter_factory(), COUNT_TARGET_PER_DOMAIN)
    log(f"{name}: counted {total:,} tokens in {time.time()-t0:.1f}s")

    log(f"=== domain: {name} === held-out (target {HELDOUT_TARGET_PER_DOMAIN:,} tokens)")
    t0 = time.time()
    ho_counts, ho_total = accumulate(heldout_iter_factory(), HELDOUT_TARGET_PER_DOMAIN)
    log(f"{name}: held-out {ho_total:,} tokens in {time.time()-t0:.1f}s")
    return counts, total, ho_counts, ho_total


# ---------------------------------------------------------------------------
# Run all domains
# ---------------------------------------------------------------------------
results = {}

results["general_en"] = run_domain(
    "general_en",
    lambda: wikitext_texts(0, None, split="train-00000-of-00002"),
    lambda: wikitext_texts(0, None, split="validation-00000-of-00001"),
)

results["chat_en"] = run_domain(
    "chat_en",
    lambda: ultrachat_texts(0, None, "train_sft-00000-of-00003-a3ecf92756993583.parquet"),
    lambda: ultrachat_texts(0, None, "test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"),
)

results["code"] = run_domain(
    "code",
    lambda: code_texts(0, None, "train-00034-of-00880"),
    lambda: code_texts(0, None, "train-00100-of-00880"),
)

results["agentic"] = run_domain(
    "agentic",
    lambda: glaive_texts(0, 50000),
    lambda: glaive_texts(50000, None),
)

# French: held-out ONLY, never counted into the vocabulary.
log("=== domain: french (held-out only, not counted) ===")
t0 = time.time()
fr_ho_counts, fr_ho_total = accumulate(wikipedia_fr_texts(0, None), FRENCH_HELDOUT_TARGET)
log(f"french: held-out {fr_ho_total:,} tokens in {time.time()-t0:.1f}s")

# ---------------------------------------------------------------------------
# Build combined counts (count corpora only: general_en, chat_en, code, agentic)
# ---------------------------------------------------------------------------
combined = np.zeros(VOCAB_SIZE, dtype=np.int64)
total_count_tokens = 0
for name in ("general_en", "chat_en", "code", "agentic"):
    counts, total, _, _ = results[name]
    combined += counts
    total_count_tokens += total
log(f"combined counting corpus: {total_count_tokens:,} tokens across 4 domains")


def build_vocab(top_k):
    order = np.argsort(-combined)
    top_ids = order[:top_k]
    final_ids = np.union1d(top_ids, np.array(SPECIAL_IDS, dtype=np.int64))
    return np.sort(final_ids).astype(np.int64)


vocab_48k = build_vocab(TOP_K_LARGE)
vocab_32k = build_vocab(TOP_K_SMALL)

np.save(os.path.join(OUT_DIR, "draft_vocab_en_code_48k.npy"), vocab_48k)
np.save(os.path.join(OUT_DIR, "draft_vocab_en_code_32k.npy"), vocab_32k)
log(f"saved draft_vocab_en_code_48k.npy: {vocab_48k.shape[0]} ids")
log(f"saved draft_vocab_en_code_32k.npy: {vocab_32k.shape[0]} ids")


# ---------------------------------------------------------------------------
# Coverage report on held-out text, per domain (+ french)
# ---------------------------------------------------------------------------
def coverage(vocab_ids, ho_counts, ho_total):
    if ho_total == 0:
        return None
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    mask[vocab_ids] = True
    covered = ho_counts[mask].sum()
    return covered / ho_total


report = {
    "vocab_size_full": VOCAB_SIZE,
    "num_special_or_added_tokens": len(SPECIAL_IDS),
    "draft_vocab_48k_size": int(vocab_48k.shape[0]),
    "draft_vocab_32k_size": int(vocab_32k.shape[0]),
    "counting_corpus_total_tokens": int(total_count_tokens),
    "coverage_pct_held_out": {},
}

for name in ("general_en", "chat_en", "code", "agentic"):
    _, total, ho_counts, ho_total = results[name]
    report["coverage_pct_held_out"][name] = {
        "held_out_tokens": int(ho_total),
        "counted_tokens": int(total),
        "coverage_48k": coverage(vocab_48k, ho_counts, ho_total),
        "coverage_32k": coverage(vocab_32k, ho_counts, ho_total),
    }

report["coverage_pct_held_out"]["french_not_in_training_corpus"] = {
    "held_out_tokens": int(fr_ho_total),
    "counted_tokens": 0,
    "coverage_48k": coverage(vocab_48k, fr_ho_counts, fr_ho_total),
    "coverage_32k": coverage(vocab_32k, fr_ho_counts, fr_ho_total),
}

with open(os.path.join(OUT_DIR, "coverage_report.json"), "w") as f:
    json.dump(report, f, indent=2)

log("=== coverage report ===")
print(json.dumps(report, indent=2))
log("done.")
