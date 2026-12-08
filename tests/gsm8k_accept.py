"""MTP acceptance on GSM8K (public test set): mean accepted length per step and per-position shares. Greedy, no reasoning.

usage: python3 tests/gsm8k_accept.py <server url> <label> [n=50]
GSM8K test split as JSONL (fields "question" and "answer"), path in $GSM8K (default gsm8k_test.jsonl), e.g.:
  python3 -c "from datasets import load_dataset; load_dataset('openai/gsm8k', 'main', split='test').to_json('gsm8k_test.jsonl')"
Run it on an otherwise idle server: it reads the global speculative-decoding counters before and after.
"""
import json, os, re, sys, urllib.request
URL, LABEL, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50
rows = [json.loads(l) for l in open(os.environ.get("GSM8K", "gsm8k_test.jsonl"))][:N]
def m():
    t = urllib.request.urlopen(URL + "/metrics", timeout=10).read().decode()
    s = lambda n: sum(float(v) for v in re.findall(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)" % n, t, re.M))
    per = lambda n: {int(p): float(v) for p, v in re.findall(r'^vllm:%s_total\{[^}]*position="(\d+)"[^}]*\} ([0-9.e+]+)' % n, t, re.M)}
    return s("spec_decode_num_drafts_total"), s("spec_decode_num_accepted_tokens_total"), per("spec_decode_num_accepted_tokens_per_pos"), per("spec_decode_num_verified_tokens_per_pos")
d0, a0, pa0, pv0 = m(); ok = 0
for r in rows:
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": r["question"] + "\nSolve step by step, then give the final answer after '####'."}],
            "max_tokens": 512, "temperature": 0, "reasoning_effort": "none"}
    out = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"}), timeout=600))["choices"][0]["message"].get("content") or ""
    gold = r["answer"].split("####")[-1].strip().replace(",", "")
    ok += gold in out.replace(",", "")
d1, a1, pa1, pv1 = m()
dr, ac = d1 - d0, a1 - a0
pos = " ".join(f"p{k+1}={(pa1[k]-pa0.get(k,0))/max(pv1[k]-pv0.get(k,0),1):.0%}" for k in sorted(pv1))
print(f"{LABEL} gsm8k n={N} accept_length={1 + ac/max(dr,1):.2f} {pos} (shares of all drafts) correct={ok}/{N}", flush=True)
