#!/usr/bin/env python3
"""Graft Qwen's updated MTP weights (Qwen/Qwen4-35B-A3B, 2026-12-07 revision) onto an NVFP4 checkpoint.

The NVFP4 releases ship the MTP head of the original Qwen4 release, trained for one draft step. Qwen's 2026-12-07
update retrained it for several steps (acceptance at draft position 2 went from 49 to 57% on prose, 67 to 86% on
code in our runs, which makes MTP3 the best depth). This writes a local copy of the checkpoint:

  * every file is hard-linked except the shard(s) holding mtp.* tensors and the index;
  * those shards are rewritten without mtp.*; the new mtp.* tensors go to model-mtp-graft.safetensors in bf16;
  * mtp.* is removed from the quantized layers and added to the ignore list of config.json / hf_quant_config.json
    (the grafted head is unquantized; MTP_INT8=1 can still quantize it at load time).

usage (inside the vLLM image, which has torch and safetensors):
  python3 tools/graft_mtp.py <nvfp4 snapshot dir> <Qwen/Qwen4-35B-A3B snapshot dir> <output dir>
then serve with MODEL=<output dir>. Output and inputs must be on the same filesystem (hard links).
"""
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC, QWEN, OUT = sys.argv[1:4]
NEW_FILE = "model-mtp-graft.safetensors"
os.makedirs(OUT, exist_ok=True)

idx = json.load(open(f"{SRC}/model.safetensors.index.json"))
wm = idx["weight_map"]
old_keys = sorted(k for k in wm if k.startswith("mtp."))
qwm = json.load(open(f"{QWEN}/model.safetensors.index.json"))["weight_map"]
new_keys = sorted(k for k in qwm if k.startswith("mtp."))
assert old_keys and new_keys, "no mtp.* tensors found"
old_files = sorted({wm[k] for k in old_keys})
print("shards holding mtp.*:", old_files, flush=True)

# 1. hard-link everything except the shards to rewrite, the index and the configs edited below
edited = {"model.safetensors.index.json", "config.json", "hf_quant_config.json"}
for name in os.listdir(SRC):
    if name in old_files or name in edited:
        continue
    src, dst = os.path.realpath(f"{SRC}/{name}"), f"{OUT}/{name}"
    if os.path.lexists(dst):
        shutil.rmtree(dst) if os.path.isdir(dst) and not os.path.islink(dst) else os.remove(dst)
    shutil.copytree(src, dst) if os.path.isdir(src) else os.link(src, dst)

# 2. rewrite the shards without mtp.*, keeping their metadata
for f in old_files:
    with safe_open(f"{SRC}/{f}", "pt") as s:
        meta = s.metadata()
        keep = {k: s.get_tensor(k) for k in s.keys() if not k.startswith("mtp.")}
    save_file(keep, f"{OUT}/{f}", metadata=meta)
    print(f"rewrote {f}: kept {len(keep)} tensors", flush=True)
    del keep

# 3. the new mtp.* tensors, bf16
new = {}
for k in new_keys:
    with safe_open(f"{QWEN}/{qwm[k]}", "pt") as s:
        new[k] = s.get_tensor(k).to(torch.bfloat16).contiguous()
save_file(new, f"{OUT}/{NEW_FILE}", metadata={"format": "pt"})
print(f"grafted {len(new)} mtp.* tensors", flush=True)

# 4. index and quantization configs
for k in old_keys:
    wm.pop(k, None)
for k in new_keys:
    wm[k] = NEW_FILE
json.dump(idx, open(f"{OUT}/model.safetensors.index.json", "w"), indent=2)
for name in ("config.json", "hf_quant_config.json"):
    if not os.path.exists(f"{SRC}/{name}"):
        continue
    cfg = json.load(open(f"{SRC}/{name}"))
    q = cfg.get("quantization_config", cfg.get("quantization", cfg))
    ql = q.get("quantized_layers", {})
    dropped = [k for k in list(ql) if k.startswith("mtp.")]
    for k in dropped:
        ql.pop(k)
    ignore = q.setdefault("ignore", q.get("exclude_modules", []))
    for pat in ("mtp.layers.*.mlp.experts*", "mtp*"):
        if pat not in ignore:
            ignore.append(pat)
    json.dump(cfg, open(f"{OUT}/{name}", "w"), indent=2)
    print(f"{name}: {len(dropped)} mtp.* entries removed from quantized_layers, mtp* ignored", flush=True)
print("done:", OUT)
