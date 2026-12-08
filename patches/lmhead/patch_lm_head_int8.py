#!/usr/bin/env python3
"""Build-time patch (qwen4-gx10-recipe): INT8 weight-only target lm_head through the Marlin kernel.

The target's lm_head (248,320 x 2,048) stays in bf16 in the NVFP4 checkpoints: ~1 GB read on every decode step, a
large share of a memory-bound step on the GB10. With VLLM_LM_HEAD_INT8=1 the head is quantized at load time to INT8
with one scale per vocabulary row (symmetric, uint8b128) and computed by vLLM's GPTQ-Marlin W8A16 kernel: half the
bytes, activations stay bf16. The bf16 weight is kept (the MTP drafter's reduced vocabulary slices it), so this costs
~0.5 GB of memory. A drafter that shares the module (MTP without a reduced vocabulary) also uses the INT8 head.
A head the checkpoint already quantizes (MXFP8 in local-inference-lab's QAD release) is left as is.

usage: patch_lm_head_int8.py <path to vllm/models/qwen4_exp/nvidia/model.py>
Inert unless VLLM_LM_HEAD_INT8=1 at runtime.
"""
import ast, sys

TARGET = sys.argv[1]
MARK = "qwen4-gx10-recipe: INT8 lm_head"
HOOK = '''

# --- qwen4-gx10-recipe: INT8 lm_head (VLLM_LM_HEAD_INT8=1) ------------------------------------------------------
import os as _lh_os
from vllm.logger import init_logger as _lh_init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod as _LhBase

_lh_logger = _lh_init_logger(__name__)


class _LmHeadInt8Method(_LhBase):
    """Logits through the INT8 Marlin copy; embedding() (unused for an untied head) stays bf16."""

    def process_weights_after_loading(self, layer):
        # runs once every weight is loaded (the head may sit in the last checkpoint shard)
        super().process_weights_after_loading(layer)
        if not hasattr(layer, "_lh_int8"):
            _lh_quantize(layer)

    def apply(self, layer, x, bias=None):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
        from vllm.scalar_type import scalar_types

        if not hasattr(layer, "_lh_int8"):
            return super().apply(layer, x, bias)
        q, s, zp, ws, n, k = layer._lh_int8
        out = apply_gptq_marlin_linear(x, q, s, zp, ws, scalar_types.uint8b128, n, k)
        return out if bias is None else out + bias


def _lh_quantize(head):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new, marlin_permute_scales)

    w = head.weight.data
    n, k = w.shape
    dev = w.device
    scale = w.abs().amax(dim=1).float().clamp(min=1e-12) / 127.0
    packed = torch.empty(k // 4, n, dtype=torch.int32, device=dev)
    step = 16384
    for i in range(0, n, step):  # chunked: no full fp32 copy of the head
        q = (w[i:i + step].float() / scale[i:i + step, None]).round().clamp(-128, 127).add(128).to(torch.int32)
        q = q.t().reshape(k // 4, 4, -1)
        packed[:, i:i + step] = q[:, 0] | (q[:, 1] << 8) | (q[:, 2] << 16) | (q[:, 3] << 24)
    qw = ops.gptq_marlin_repack(b_q_weight=packed, size_k=k, size_n=n, num_bits=8)
    del packed
    s = marlin_permute_scales(scale.to(w.dtype).view(1, n), k, n, -1)
    zp = torch.empty(0, dtype=torch.int, device=dev)
    head._lh_int8 = (qw, s, zp, marlin_make_workspace_new(dev), n, k)
    _lh_logger.info("INT8 lm_head (Marlin W8A16): %d x %d, %.0f -> %.0f MiB per logits call",
                    n, k, w.numel() * w.element_size() / 2**20, qw.numel() * qw.element_size() / 2**20)


def _lh_wrap_init(cls):
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        head = getattr(self, "lm_head", None)
        # Only a bf16 head: a checkpoint that already quantizes it (e.g. MXFP8 in the QAD release) keeps its own method.
        if isinstance(head, ParallelLMHead) and type(head.quant_method) is _LhBase:
            head.quant_method = _LmHeadInt8Method()

    cls.__init__ = __init__


if _lh_os.environ.get("VLLM_LM_HEAD_INT8") == "1":
    _lh_wrap_init(Qwen4ExpForCausalLM)
    _lh_logger.info("INT8 lm_head enabled")
'''

src = open(TARGET).read()
if MARK in src:
    print("  INT8 lm_head hook already installed"); sys.exit(0)
for name in ("class Qwen4ExpForCausalLM(", "class Qwen4ExpForConditionalGeneration(", "ParallelLMHead"):
    assert name in src, f"{name} not found in {TARGET}"
open(TARGET, "w").write(src.rstrip("\n") + HOOK)
ast.parse(open(TARGET).read())
print("  INT8 lm_head hook INSTALLED in", TARGET, "(inert unless VLLM_LM_HEAD_INT8=1)")
