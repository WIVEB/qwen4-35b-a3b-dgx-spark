"""Health check for a Qwen4 vLLM server: every reasoning effort, a real tool call, a literal tool marker quoted in prose
(must stay text), and prefix-cache reuse on a second turn. Exit code 0 if everything passes.

Usage: python3 health_check.py [--url http://localhost:8000] [--model qwen4-35b-a3b]
"""
import argparse, json, re, sys, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="qwen4-35b-a3b")
a = ap.parse_args()
failures = 0


def post(path, body):
    r = urllib.request.Request(a.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(r, timeout=600))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200]


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(("OK    " if ok else "FAIL  ") + name, detail, flush=True)


def chat(messages, **kw):
    return post("/v1/chat/completions", {"model": a.model, "messages": messages, "max_tokens": kw.pop("max_tokens", 1500), **kw})


# Arithmetic, not trivia: without reasoning the model occasionally misses easy facts, which would make this flaky.
q = [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]
for effort in ("none", "low", "high", "xhigh", None):
    kw = {"temperature": 0} if effort is None else {"reasoning_effort": effort, "temperature": 0}
    st, r = chat(q, **kw)
    txt = r["choices"][0]["message"].get("content") if st == 200 else r
    check(f"reasoning_effort={effort}", st == 200 and txt and "42" in txt, f"[{st}] {str(txt)[:40]!r}")

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
st, r = chat([{"role": "user", "content": "What's the weather in Montreal? Use the tool."}], tools=tools, reasoning_effort="low")
tc = r["choices"][0]["message"].get("tool_calls") if st == 200 else None
check("tool call", bool(tc) and tc[0]["function"]["name"] == "get_weather", str(tc)[:100] if st == 200 else r)

st, r = chat([{"role": "user", "content": "In one sentence, explain what the literal tag <tool_call> is used for in a chat template, quoting it as is."}],
             tools=tools, reasoning_effort="low")
msg = r["choices"][0]["message"] if st == 200 else {}
check("<tool_call> quoted in prose stays text", st == 200 and not msg.get("tool_calls") and bool(msg.get("content")),
      str(msg.get("content"))[:80])
if st == 200 and msg.get("content") and "<tool_call>" not in msg["content"]:
    # Known with the day-0 image: the parser keeps the prose but strips the literal marker from it.
    print("WARN  the literal <tool_call> tag was stripped from the text (content kept, marker lost)", flush=True)


def metric(name):
    t = urllib.request.urlopen(a.url + "/metrics", timeout=10).read().decode()
    return sum(float(v) for v in re.findall(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)" % name, t, re.M))


ctx = "Here is a long reference document. " + "The server keeps a prefix cache for repeated conversations. " * 600
chat([{"role": "user", "content": ctx + "\nSummarize in five words."}], reasoning_effort="low", max_tokens=200)
h0, p0 = metric("prefix_cache_hits_total"), metric("prompt_tokens_total")
chat([{"role": "user", "content": ctx + "\nSummarize in five words."}, {"role": "assistant", "content": "A server caches prefixes."},
      {"role": "user", "content": "And in three words?"}], reasoning_effort="low", max_tokens=200)
h1, p1 = metric("prefix_cache_hits_total"), metric("prompt_tokens_total")
hit = (h1 - h0) / max(p1 - p0, 1)
check("prefix cache reused on turn 2", hit > 0.8, f"{hit:.0%}")

print("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
