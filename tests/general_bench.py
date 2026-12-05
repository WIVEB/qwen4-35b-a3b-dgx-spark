"""General decode benchmark for an OpenAI-compatible server (English prompts only, reproducible).

Measures, against one running server:
  1. single stream, greedy and without reasoning (pure decode) -- prose, chat, code;
  2. single stream with the model's own sampling defaults and reasoning_effort=low;
  3. 4 and 8 concurrent streams (mixed prose/chat/code, greedy, no reasoning);
and the speculative-decoding acceptance over the whole run (vLLM /metrics counters).

With --wait-clock MHZ (run on the server's host), each section first waits up to --wait-timeout seconds for the GPU
clock to be back on its plateau, and the mean/min clock and max temperature of each section are recorded (see
gpu_clock.py: the GB10 throttles after a start, a long prefill or heavy load, which otherwise reads as noise).

Usage: python3 general_bench.py <label> [--url http://localhost:8000] [--model qwen4-35b-a3b] [--out results.jsonl]
                                [--streams 4,8] [--wait-clock 2400] [--wait-timeout 180]
"""
import argparse, json, os, re, sys, threading, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_clock import guarded  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--out", default=None)
ap.add_argument("--max-tokens", type=int, default=600)
ap.add_argument("--streams", default="4,8", help="concurrent stream counts, comma-separated")
ap.add_argument("--wait-clock", type=int, default=0, help="wait for this GPU clock (MHz) before each section; 0 = off")
ap.add_argument("--wait-timeout", type=int, default=180)
a = ap.parse_args()

PROMPTS = {
    "prose": "Explain in three detailed paragraphs how a fixed-rate mortgage works, from the loan application to the final payment.",
    "chat": "Hi! Give me three quick dinner ideas for tonight, one sentence each.",
    "code": "Write a complete Python class LRUCache (get, put, fixed capacity) followed by pytest unit tests.",
}
NO_THINK = "none"  # vLLM's Rust frontend rejects "off"; "none" disables thinking for Qwen4


def metrics():
    try:
        t = urllib.request.urlopen(a.url + "/metrics", timeout=10).read().decode()
    except Exception:
        return 0.0, 0.0, 0.0
    def s(name):
        return sum(float(v) for v in re.findall(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)" % name, t, re.M))
    return s("spec_decode_num_drafts_total"), s("spec_decode_num_draft_tokens_total"), s("spec_decode_num_accepted_tokens_total")


def stream(prompt, effort, greedy):
    """Return (decode tokens/s after the first token, completion tokens)."""
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": effort}
    if greedy:
        body["temperature"] = 0
    r = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t1 = n = None
    for line in urllib.request.urlopen(r, timeout=1800):
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
        for c in d.get("choices", []):
            delta = c.get("delta", {})
            if t1 is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                t1 = time.time()
    t2 = time.time()
    return (round((n - 1) / (t2 - t1), 1) if n and n > 1 and t1 else None), n


res = {"label": a.label}
m0 = metrics()
res["clock"] = {}
for kind, p in PROMPTS.items():
    (g, l), res["clock"][f"single_{kind}"] = guarded(
        f"single {kind}", lambda: (stream(p, NO_THINK, True)[0], stream(p, "low", False)[0]), a.wait_clock, a.wait_timeout)
    res[f"single_{kind}_greedy"], res[f"single_{kind}_low"] = g, l
    print(a.label, kind, "greedy", g, "| low", l, flush=True)
for nf in [int(x) for x in a.streams.split(",") if x]:
    out = []
    kinds = list(PROMPTS)
    def w(i):
        out.append(stream(PROMPTS[kinds[i % 3]] + f" (variant {i})", NO_THINK, True))
    def run():
        t0 = time.time()
        th = [threading.Thread(target=w, args=(i,)) for i in range(nf)]
        [t.start() for t in th]
        [t.join() for t in th]
        return round(sum(o[1] or 0 for o in out) / (time.time() - t0), 1)
    res[f"concurrent_{nf}_total"], res["clock"][f"concurrent_{nf}"] = guarded(f"{nf} streams", run, a.wait_clock, a.wait_timeout)
    print(a.label, f"{nf} streams total", res[f"concurrent_{nf}_total"], flush=True)
m1 = metrics()
d, t, acc = m1[0] - m0[0], m1[1] - m0[1], m1[2] - m0[2]
res["acceptance_rate"] = round(acc / t, 3) if t else None
res["tokens_per_step"] = round(acc / d + 1, 2) if d else None
print(a.label, "acceptance", res["acceptance_rate"], "tokens/step", res["tokens_per_step"], flush=True)
if a.out:
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
