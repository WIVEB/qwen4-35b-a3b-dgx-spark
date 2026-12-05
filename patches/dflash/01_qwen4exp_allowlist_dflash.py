#!/usr/bin/env python3
"""Allow method=dflash/dflash2 for Qwen4Exp speculative decoding (vLLM v0.31).

vllm/model_executor/models/config.py::Qwen4ExpForConditionalGenerationConfig
.verify_and_update_config() rejects any speculative method other than
{mtp, ngram, ngram_gpu} BEFORE weights load. This is upstream vLLM issue
#56088, blocker 4/5 ("the Qwen4Exp spec-method allowlist omits dflash and
dspark"). Confirmed still present verbatim in v0.31.0 (checked 2026-10-19 in
file vllm/model_executor/models/config.py:907-916).

Only "dflash" and "dflash2" are added here (not "dspark"): the drafter we are
targeting (incoai/Qwen3.8-Flash-Next-DFlash2, architectures=["DFlash2DraftModel"])
loads through vLLM's NATIVE qwen3_dflash2.DFlash2Qwen3ForCausalLM, registered
in vllm/model_executor/models/registry.py:637 ("DFlash2DraftModel" ->
("qwen3_dflash2", "DFlash2Qwen3ForCausalLM")). No DSpark checkpoint is in scope.
"""
import ast
import sys

CONFIG_PY = f"{sys.argv[1]}/vllm/model_executor/models/config.py"
s = open(CONFIG_PY).read()

old = (
    '        spec_config = vllm_config.speculative_config\n'
    '        if spec_config is not None and spec_config.method not in {\n'
    '            "mtp",\n'
    '            "ngram",\n'
    '            "ngram_gpu",\n'
    '        }:\n'
    '            raise NotImplementedError(\n'
    '                "Qwen4Exp speculative decoding supports only its native MTP "\n'
    '                "checkpoint and linear n-gram proposers"\n'
    '            )\n'
)
assert s.count(old) == 1, (
    f"Qwen4ExpForConditionalGenerationConfig allowlist block: expected 1 match, "
    f"found {s.count(old)}. The target has moved since v0.31.0; re-anchor by hand."
)
new = (
    '        spec_config = vllm_config.speculative_config\n'
    '        if spec_config is not None and spec_config.method not in {\n'
    '            "mtp",\n'
    '            "dflash",  # qwen4-gx10-recipe: DFlash with contracted-HC aux hidden states.\n'
    '            "dflash2",  # qwen4-gx10-recipe: DFlash2 (selector+conv), e.g. incoai drafter.\n'
    '            "ngram",\n'
    '            "ngram_gpu",\n'
    '        }:\n'
    '            raise NotImplementedError(\n'
    '                "Qwen4Exp speculative decoding supports native MTP, "\n'
    '                "DFlash/DFlash2 with contracted HC auxiliaries, and linear "\n'
    '                "n-gram proposers"\n'
    '            )\n'
)
s = s.replace(old, new)
ast.parse(s)
open(CONFIG_PY, "w").write(s)
print("model_executor/models/config.py: dflash/dflash2 added to Qwen4Exp spec-method allowlist OK")
