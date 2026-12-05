"""Long-context check: prefill speed and needle retrieval at a given length, with synthetic filler (no external data).

The filler is generated, so the test is reproducible and carries no copyrighted or private text. A random reference
code is hidden in the middle; the model must return it.

Usage: python3 needle_test.py [--url http://localhost:8000] [--tokens 200000] [--model qwen4-35b-a3b]
"""
import argparse, json, random, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--tokens", type=int, default=200000)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
rng = random.Random(a.seed)

SUBJECTS = ["The build server", "A field technician", "The quarterly report", "The storage cluster", "An on-call engineer",
            "The billing service", "A delivery truck", "The weather station", "The support team", "A nightly job"]
VERBS = ["recorded", "postponed", "verified", "archived", "flagged", "measured", "replaced", "scheduled", "rejected", "approved"]
OBJECTS = ["the backup window", "a firmware update", "the invoice batch", "two sensor readings", "the incident ticket",
           "a cache rebuild", "the parts order", "a schema change", "the access review", "a latency spike"]


def sentence(i):
    return f"Entry {i}: {rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}."


def post(body):
    r = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))


# ~16 tokens per sentence for this tokenizer; calibrate on a probe, then size the document
probe = " ".join(sentence(i) for i in range(2000))
t = post({"model": a.model, "messages": [{"role": "user", "content": probe}], "max_tokens": 1, "reasoning_effort": "none"})
per_sentence = t["usage"]["prompt_tokens"] / 2000
n = int(a.tokens / per_sentence)
code = f"QX-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
lines = [sentence(i) for i in range(n)]
lines.insert(n // 2, f"Entry {n // 2}b: The internal reference code of project Heron is {code}.")
doc = f"[run {time.time_ns()}]\n" + " ".join(lines)

t0 = time.time()
r = post({"model": a.model, "messages": [{"role": "user", "content": doc}], "max_tokens": 1, "reasoning_effort": "none"})
dt = time.time() - t0
pt = r["usage"]["prompt_tokens"]
print(f"prefill: {pt} tokens in {dt:.1f} s = {pt / dt:.0f} tok/s")

q = doc + "\n\nQuestion: what is the internal reference code of project Heron? Answer with the code only."
r = post({"model": a.model, "messages": [{"role": "user", "content": q}], "max_tokens": 3000, "reasoning_effort": "low"})
answer = r["choices"][0]["message"].get("content") or ""
print(f"needle at {r['usage']['prompt_tokens']} tokens: {'FOUND' if code in answer else 'MISSED'} ({answer[:40]!r}, expected {code})")
