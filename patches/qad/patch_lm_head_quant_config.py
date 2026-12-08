#!/usr/bin/env python3
"""Build-time patch (qwen4-gx10-recipe): load a quantized lm_head (local-inference-lab's QAD release, MXFP8 head).

The day-0 Qwen4Exp model builds its ParallelLMHead without quant_config, in both the target (model.py) and the MTP
drafter (mtp.py). A checkpoint that quantizes lm_head then fails to load (lm_head.weight_scale has nowhere to go).
Fixed upstream by vLLM #70214 (model.py) and #71999 (mtp.py); this patch is for the pinned day-0 image and skips a
file that already has the fix.
With VLLM_QUANTIZED_LM_HEAD=1 the head gets the model's quant_config and so the checkpoint's own method.

Opt-in on purpose: with quant_config, ModelOpt gives an unquantized head UnquantizedLinearMethod instead of the usual
embedding method, which would silently turn off LM_HEAD_INT8 on the bf16-head checkpoints.

usage: patch_lm_head_quant_config.py <site-packages dir>
Inert unless VLLM_QUANTIZED_LM_HEAD=1 at runtime.
"""
import ast
import sys

SITE = sys.argv[1].rstrip("/") + "/vllm/models/qwen4_exp/nvidia/"
MARK = "qwen4-gx10-recipe: quantized lm_head"
OLD = """            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )"""
NEW = """            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                # qwen4-gx10-recipe: quantized lm_head (VLLM_QUANTIZED_LM_HEAD=1, e.g. the MXFP8 head of the QAD release)
                quant_config=(self.quant_config
                              if __import__("os").environ.get("VLLM_QUANTIZED_LM_HEAD") == "1" else None),
                prefix=maybe_prefix(prefix, "lm_head"),
            )"""

for name in ("model.py", "mtp.py"):
    path = SITE + name
    src = open(path).read()
    if MARK in src:
        print("  quantized lm_head hook already installed in", path)
        continue
    if src.count(OLD) == 0 and "quant_config=self.quant_config" in src:
        print("  lm_head already gets quant_config upstream (vLLM #70214 / #71999) in", path)
        continue
    assert src.count(OLD) == 1, f"lm_head construction not found exactly once in {path}"
    assert "self.quant_config" in src, f"self.quant_config not defined in {path}"
    src = src.replace(OLD, NEW)
    ast.parse(src)
    open(path, "w").write(src)
    print("  quantized lm_head hook INSTALLED in", path, "(inert unless VLLM_QUANTIZED_LM_HEAD=1)")
