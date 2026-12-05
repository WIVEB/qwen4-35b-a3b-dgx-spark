"""Speculative-decoding acceptance per draft position, by request type.

Reads vLLM's per-position counters around a few requests of each type. vLLM counts every draft as verified at every
position, so accepted/verified at position k is the share of ALL drafts whose first k tokens were kept; the value in
brackets divides by position k-1 instead (kept at k given k-1 was kept). Shows where the drafter falls off.

Usage: python3 accept_per_position.py <label> [--url http://localhost:8000] [--model qwen4-35b-a3b] [--n 3]
"""
import argparse, json, re, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--n", type=int, default=3, help="requests per case")
a = ap.parse_args()

PROMPTS = {
    "prose": "Explain in three detailed paragraphs how a fixed-rate mortgage works, from the loan application to the final payment.",
    "chat": "Hi! Give me three quick dinner ideas for tonight, one sentence each.",
    "code": "Write a complete Python class LRUCache (get, put, fixed capacity) followed by pytest unit tests.",
}
CASES = [("prose", "none", True), ("chat", "none", True), ("code", "none", True), ("prose", "low", False), ("code", "low", False)]


def counters():
    t = urllib.request.urlopen(a.url + "/metrics", timeout=10).read().decode()

    def per(name):
        d = {}
        for pos, v in re.findall(r'^vllm:%s_total\{[^}]*position="(\d+)"[^}]*\} ([0-9.e+]+)' % name, t, re.M):
            d[int(pos)] = d.get(int(pos), 0) + float(v)
        return d
    return per("spec_decode_num_accepted_tokens_per_pos"), per("spec_decode_num_verified_tokens_per_pos")


def ask(kind, effort, greedy, i):
    body = {"model": a.model, "messages": [{"role": "user", "content": PROMPTS[kind] + f" (take {i})"}],
            "max_tokens": 600, "reasoning_effort": effort}
    if greedy:
        body["temperature"] = 0
    r = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    urllib.request.urlopen(r, timeout=900).read()


for kind, effort, greedy in CASES:
    a0, v0 = counters()
    for i in range(a.n):
        ask(kind, effort, greedy, i)
    a1, v1 = counters()
    acc = [a1[k] - a0.get(k, 0) for k in sorted(v1)]
    ver = [v1[k] - v0.get(k, 0) for k in sorted(v1)]
    rates = [f"p{k + 1}={acc[k] / max(ver[k], 1):.0%}" + (f"({acc[k] / max(acc[k - 1], 1):.0%})" if k else "")
             for k in range(len(acc))]
    print(a.label, f"{kind}/{effort}{'/greedy' if greedy else ''}", " ".join(rates), flush=True)
