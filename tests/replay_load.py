"""Replay your own recorded agent conversations (JSONL, one {"messages": [...]} per line), N in parallel, for a fixed time.
Each worker walks its own recorded conversation turn by turn (history flattened like replay_prefix.py) and asks the
model for the next assistant turn. Reports aggregate generation speed, per-request speed and draft acceptance.
Usage: python3 replay_load.py <label> --data conversations.jsonl [--url http://localhost:8000] [--seconds 150] [--streams 8]"""
import argparse, json, os, re, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--data", required=True)
ap.add_argument("--seconds", type=int, default=150)
ap.add_argument("--streams", type=int, default=8)
a = ap.parse_args()
U = a.url


def metrics():
    t = urllib.request.urlopen(U + "/metrics", timeout=10).read().decode()
    def s(name):
        return sum(float(v) for v in re.findall(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)" % name, t, re.M))
    return s("spec_decode_num_drafts_total"), s("spec_decode_num_draft_tokens_total"), s("spec_decode_num_accepted_tokens_total")


convs = []
for line in open(os.path.expanduser(a.data)):
    m = json.loads(line)["messages"]
    if len(m) >= 24:
        convs.append(m)
    if len(convs) == a.streams:
        break


def flatten(conv, salt):
    out = [{"role": "system", "content": f"[{salt}] You are a software engineering agent."}]
    for m in conv:
        role = "user" if m["role"] in ("user", "tool", "system") else "assistant"
        content = m.get("content") or ""
        if m["role"] == "tool":
            content = "[tool result]\n" + content[:12000]
        if out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


salt = f"replay-{a.label}-{time.time_ns()}"
lock = threading.Lock()
stats = {"req": 0, "gen": 0, "prompt": 0, "busy_s": 0.0, "errors": 0}
deadline = time.time() + a.seconds


def worker(i):
    msgs = flatten(convs[i], f"{salt}-{i}")
    k = 2
    while time.time() < deadline and k < len(msgs):
        if msgs[k - 1]["role"] != "user":
            k += 1
            continue
        body = {"model": "qwen4-35b-a3b", "messages": msgs[:k], "max_tokens": 400, "reasoning_effort": "low"}
        r = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            d = json.load(urllib.request.urlopen(r, timeout=600))
            u = d["usage"]
            with lock:
                stats["req"] += 1
                stats["gen"] += u["completion_tokens"]
                stats["prompt"] += u["prompt_tokens"]
                stats["busy_s"] += time.time() - t0
        except Exception:
            with lock:
                stats["errors"] += 1
        k += 2


m0 = metrics()
t0 = time.time()
th = [threading.Thread(target=worker, args=(i,)) for i in range(len(convs))]
[t.start() for t in th]
[t.join() for t in th]
wall = time.time() - t0
m1 = metrics()
d, t, acc = (m1[0] - m0[0]), (m1[1] - m0[1]), (m1[2] - m0[2])
print(f"{a.label}: {stats['req']} requests, {stats['errors']} errors, {wall:.0f} s | total generation "
      f"{stats['gen'] / wall:.0f} j/s | {stats['gen']} tokens generated, {stats['prompt']} read | "
      f"acceptance {acc:.0f}/{t:.0f} = {acc / max(t, 1):.0%}, {(acc / max(d, 1)) + 1:.2f} tokens/step", flush=True)
