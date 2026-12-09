"""Build a reduced draft vocabulary (FR-Spec style) from your own text.

The MTP / DFlash2 draft head then scores only these token ids instead of the full 248,320-row vocabulary, which makes
each drafted token much cheaper on a memory-bound GPU. The target model still verifies every token against the full
vocabulary, so outputs are unchanged; only the acceptance rate can drop when the target wants an id outside the set.

Pick text that looks like your real traffic (your own logs, your language, your code). Output: a sorted int64 .npy.

Best source: what the model itself generates for you, reasoning and tool calls included (--generated-only on
chat-log .jsonl). The draft head only ever proposes generated tokens, and on an agentic workload most of them are
reasoning: on our traffic, a list rebuilt from 4 days of the model's own outputs missed 0.05% of held-out generated
tokens, against 2.35% for a list built from the conversations and 4.15% for the public English+code list. When the
outputs use fewer distinct ids than --size, --fill completes the list from another one (e.g. the public list).

Usage:
  python3 make_draft_vocab.py --tokenizer Qwen/Qwen4-35B-A3B --size 48000 --out draft_vocab.npy corpus1.txt corpus2.jsonl
  python3 make_draft_vocab.py --generated-only --fill vocab/draft_vocab_en_code_48k.npy --out draft_vocab.npy chats.jsonl
  (.jsonl lines are read as {"messages": [{"role": ..., "content": ...}]} or {"text": ...}; anything else is read as
  plain text. With --generated-only, only assistant messages count, with their "reasoning_content" / "reasoning" and
  "tool_calls" fields.)
"""
import argparse, collections, json

import numpy as np
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--tokenizer", default="Qwen/Qwen4-35B-A3B")
ap.add_argument("--size", type=int, default=48000)
ap.add_argument("--out", default="draft_vocab.npy")
ap.add_argument("--generated-only", action="store_true", help="chat logs: count only what the model generated")
ap.add_argument("--fill", help=".npy list whose ids complete the list when the text has fewer distinct ids than --size")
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
                        if a.generated_only and m.get("role") != "assistant":
                            continue
                        if isinstance(m.get("content"), str):
                            yield m["content"]
                        if a.generated_only:
                            for k in ("reasoning_content", "reasoning"):
                                if isinstance(m.get(k), str):
                                    yield m[k]
                                    break
                            if m.get("tool_calls"):
                                yield json.dumps(m["tool_calls"], ensure_ascii=False)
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
if a.fill:
    for i in np.load(a.fill).tolist():
        if len(keep) >= a.size:
            break
        keep.add(int(i))
ids = np.array(sorted(keep), dtype=np.int64)
np.save(a.out, ids)
covered = sum(c for i, c in counts.items() if i in keep)
print(f"{len(ids)} ids saved to {a.out}; they cover {covered / max(total, 1):.2%} of the {total} tokens in your text")
