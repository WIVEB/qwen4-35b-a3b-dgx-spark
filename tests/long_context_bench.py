"""Prefill speed and single-stream decode speed as a function of context length (synthetic filler, no external data).

For each length: a cold prompt of about N tokens (a unique prefix defeats the prefix cache), then 256 generated tokens
(greedy, no reasoning, ignore_eos). Reports time to first token, prefill tok/s and decode tok/s after the first token,
with the GPU clock guard of gpu_clock.py (wait for the plateau, record mean/min clock and max temperature).

Usage: python3 long_context_bench.py <label> [--url http://localhost:8000] [--lengths 1000,50000,100000,200000]
                                     [--wait-clock 2400] [--wait-timeout 180] [--out results.jsonl]
"""
import argparse, json, os, random, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_clock import guarded  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--lengths", default="1000,50000,100000,200000")
ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--wait-clock", type=int, default=0)
ap.add_argument("--wait-timeout", type=int, default=180)
ap.add_argument("--out", default=None)
a = ap.parse_args()
rng = random.Random(11)
SUBJECTS = ["The build server", "A field technician", "The quarterly report", "The storage cluster", "An on-call engineer",
            "The billing service", "A delivery truck", "The weather station", "The support team", "A nightly job"]
VERBS = ["recorded", "postponed", "verified", "archived", "flagged", "measured", "replaced", "scheduled", "rejected", "approved"]
OBJECTS = ["the backup window", "a firmware update", "the invoice batch", "two sensor readings", "the incident ticket",
           "a cache rebuild", "the parts order", "a schema change", "the access review", "a latency spike"]


def sentence(i):
    return f"Entry {i}: {rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}."


def post(body, stream=False):
    r = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=3600) if stream else json.load(urllib.request.urlopen(r, timeout=3600))


probe = " ".join(sentence(i) for i in range(2000))
per_sentence = post({"model": a.model, "messages": [{"role": "user", "content": probe}], "max_tokens": 1,
                     "reasoning_effort": "none"})["usage"]["prompt_tokens"] / 2000


def one(n_tokens):
    n = max(1, int(n_tokens / per_sentence))
    doc = f"[run {time.time_ns()}]\n" + " ".join(sentence(i) for i in range(n))
    body = {"model": a.model, "messages": [{"role": "user", "content": doc + "\n\nWrite a long, detailed summary of these entries."}],
            "max_tokens": a.gen, "temperature": 0, "reasoning_effort": "none", "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); t1 = None; usage = None
    for line in post(body, stream=True):
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        for c in d.get("choices", []):
            if t1 is None and (c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning")):
                t1 = time.time()
    t2 = time.time()
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    return {"prompt_tokens": pt, "ttft_s": round(t1 - t0, 2), "prefill_tok_s": round(pt / (t1 - t0)),
            "decode_tok_s": round((ct - 1) / (t2 - t1), 1), "completion_tokens": ct}


for L in [int(x) for x in a.lengths.split(",") if x]:
    r, clk = guarded(f"context {L}", lambda: one(L), a.wait_clock, a.wait_timeout)
    r.update({"label": a.label, "target_tokens": L, "clock": clk})
    print(f"{a.label} ctx {r['prompt_tokens']}: prefill {r['prefill_tok_s']} tok/s (ttft {r['ttft_s']} s), "
          f"decode {r['decode_tok_s']} tok/s", flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
