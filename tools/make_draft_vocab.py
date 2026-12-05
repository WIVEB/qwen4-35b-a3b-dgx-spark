"""Build a reduced draft vocabulary (FR-Spec style) from your own text.

The MTP / DFlash2 draft head then scores only these token ids instead of the full 248,320-row vocabulary, which makes
each drafted token much cheaper on a memory-bound GPU. The target model still verifies every token against the full
vocabulary, so outputs are unchanged; only the acceptance rate can drop when the target wants an id outside the set.

Pick text that looks like your real traffic (your own logs, your language, your code). Output: a sorted int64 .npy.

Usage:
  python3 make_draft_vocab.py --tokenizer Qwen/Qwen4-35B-A3B --size 48000 --out draft_vocab.npy corpus1.txt corpus2.jsonl
  (.jsonl lines are read as {"messages": [{"content": ...}]} or {"text": ...}; anything else is read as plain text)
"""
import argparse, collections, json

import numpy as np
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--tokenizer", default="Qwen/Qwen4-35B-A3B")
ap.add_argument("--size", type=int, default=48000)
ap.add_argument("--out", default="draft_vocab.npy")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
counts = collections.Counter()


def texts(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        if path.endswith(".jsonl"):
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "messages" in d:
                    for m in d["messages"]:
                        if isinstance(m.get("content"), str):
                            yield m["content"]
                elif isinstance(d.get("text"), str):
                    yield d["text"]
        else:
            yield f.read()


total = 0
for p in a.files:
    for t in texts(p):
        ids = tok.encode(t, add_special_tokens=False)
        counts.update(ids)
        total += len(ids)

# always keep the special tokens so chat/tool/reasoning markers stay draftable
special = set(tok.all_special_ids) | {i for i, _ in getattr(tok, "added_tokens_decoder", {}).items()}
keep = set(special)
for i, _ in counts.most_common():
    if len(keep) >= a.size:
        break
    keep.add(i)
ids = np.array(sorted(keep), dtype=np.int64)
np.save(a.out, ids)
covered = sum(c for i, c in counts.items() if i in keep)
print(f"{len(ids)} ids saved to {a.out}; they cover {covered / max(total, 1):.2%} of the {total} tokens in your text")
