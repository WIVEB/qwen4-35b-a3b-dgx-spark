#!/usr/bin/env python3
"""Build-time patch (qwen4-gx10-recipe): reduced draft vocabulary for the MTP drafter.

vLLM shares the target model's lm_head with the MTP draft (llm_base_proposer._maybe_share_lm_head),
so every draft step scores all 248,320 vocabulary rows: a 1.27 GiB bf16 read per drafted token,
on a decode step that is memory-bandwidth bound. With VLLM_MTP_DRAFT_VOCAB=<ids.npy> the draft
scores only those rows (a private, sliced copy of the head; the target's lm_head is untouched)
and the logits of every other id are -inf, so the proposer's argmax/sampling code is unchanged.
The target still verifies every drafted token, so outputs are identical to full-vocabulary
drafting; only the acceptance rate can move (down, when the target wants an id outside the set).

With VLLM_MTP_DRAFT_INT8=1, the sliced draft head is also quantized to INT8 (one scale per row)
and run through vLLM's GPTQ-Marlin W8A16 kernel (188 -> 94 MiB at 48k rows, 125 -> 62 MiB at 32k),
freeing the temporary bf16 slice immediately after repacking.

A head the checkpoint quantizes to MXFP8 (local-inference-lab's QAD release) is sliced first, then only the kept rows
are dequantized to bf16 (the scales are un-swizzled from FlashInfer's F8_128x4 layout).

usage: patch_mtp_draft_vocab.py <path to vllm/models/qwen4_exp/nvidia/mtp.py>
Inert unless VLLM_MTP_DRAFT_VOCAB is set at runtime.
"""
import sys

TARGET = sys.argv[1]
MARK = "qwen4-gx10-recipe: reduced draft vocabulary"
HOOK = '''

# --- qwen4-gx10-recipe: reduced draft vocabulary (VLLM_MTP_DRAFT_VOCAB=<ids.npy>) -------------
import os as _dv_os
from vllm.logger import init_logger as _dv_init_logger

_dv_logger = _dv_init_logger(__name__)


def _dv_quantize_marlin_int8(wk: torch.Tensor):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new, marlin_permute_scales)

    n_valid, k = wk.shape
    dev = wk.device
    dtype = wk.dtype
    n_pad = ((n_valid + 63) // 64) * 64
    if n_pad != n_valid:
        w_pad = torch.zeros((n_pad, k), dtype=dtype, device=dev)
        w_pad[:n_valid] = wk
        wk = w_pad
    scale = wk.abs().amax(dim=1).float().clamp(min=1e-12) / 127.0
    packed = torch.empty(k // 4, n_pad, dtype=torch.int32, device=dev)
    step = 16384
    for i in range(0, n_pad, step):
        end = min(i + step, n_pad)
        q = (wk[i:end].float() / scale[i:end, None]).round().clamp(-128, 127).add(128).to(torch.int32)
        q = q.t().reshape(k // 4, 4, -1)
        packed[:, i:end] = q[:, 0] | (q[:, 1] << 8) | (q[:, 2] << 16) | (q[:, 3] << 24)
    qw = ops.gptq_marlin_repack(b_q_weight=packed, size_k=k, size_n=n_pad, num_bits=8)
    del packed
    s = marlin_permute_scales(scale.to(dtype).view(1, n_pad), k, n_pad, -1)
    zp = torch.empty(0, dtype=torch.int, device=dev)
    ws = marlin_make_workspace_new(dev)
    return qw, s, zp, ws, n_pad, k, n_valid, dtype


def _dv_dequant_mxfp8_rows(head, ids: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """bf16 copy of the kept rows of an MXFP8 head (checkpoints that quantize lm_head, e.g. the QAD release).

    After loading, FlashInfer's CUTLASS MXFP8 kernel keeps the weight as [N, K] but stores the E8M0 scales flat,
    in its F8_128x4 swizzled layout (swizzle_mxfp8_scale); undo that, then dequantize only the kept rows.
    """
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE, dequant_mxfp8_to_bf16)

    n_rows, k_in = head.weight.shape
    sc = head.weight_scale
    if sc.dim() == 1:
        mt, kt = (n_rows + 127) // 128, (k_in + 127) // 128
        sc = sc.view(mt, kt, 32, 4, 4).transpose(1, 3).reshape(mt * 128, kt * 4)
    sc = sc[:, : k_in // MXFP8_BLOCK_SIZE].index_select(0, ids).view(torch.uint8)
    return dequant_mxfp8_to_bf16(rows, sc).contiguous()


def _dv_compute_logits(self, hidden_states: torch.Tensor, spec_step_idx: int = 0):
    st = getattr(self, "_dv_state", None)
    if st is None:
        import numpy as _np

        head = self.lm_head  # the target's lm_head, shared in by the proposer
        w = head.weight
        ids = torch.from_numpy(_np.load(_dv_os.environ["VLLM_MTP_DRAFT_VOCAB"]).astype(_np.int64))
        ids = ids.to(w.device)
        vocab = int(getattr(self.logits_processor, "org_vocab_size", w.shape[0]))
        ids = ids[(ids >= 0) & (ids < vocab)]
        wk = w.index_select(0, ids).contiguous()
        if wk.dtype == torch.float8_e4m3fn:
            wk = _dv_dequant_mxfp8_rows(head, ids, wk)
        if _dv_os.environ.get("VLLM_MTP_DRAFT_INT8") == "1":
            from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
            from vllm.scalar_type import scalar_types
            qw, s, zp, ws, n_pad, k, n_valid, dtype = _dv_quantize_marlin_int8(wk)
            del wk
            st = self._dv_state = (
                "int8", ids,
                (qw, s, zp, ws, n_pad, k, n_valid, dtype, apply_gptq_marlin_linear, scalar_types.uint8b128),
                vocab,
            )
            _dv_logger.info(
                "MTP reduced draft vocabulary (INT8 Marlin W8A16): %d of %d rows (%.0f -> %.0f MiB per draft step)",
                ids.numel(), vocab,
                w.shape[0] * w.shape[1] * w.element_size() / 2**20,
                qw.numel() * qw.element_size() / 2**20,
            )
        else:
            st = self._dv_state = ("bf16", ids, wk, vocab)
            _dv_logger.info(
                "MTP reduced draft vocabulary: %d of %d rows (%.0f -> %.0f MiB per draft step)",
                ids.numel(), vocab,
                w.shape[0] * w.shape[1] * w.element_size() / 2**20,
                wk.numel() * wk.element_size() / 2**20,
            )
    mode, ids, payload, vocab = st
    if mode == "int8":
        qw, s, zp, ws, n_pad, k, n_valid, dtype, fn, stype = payload
        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, k).to(dtype)
        red = fn(x2d, qw, s, zp, ws, stype, n_pad, k)
        if n_pad != n_valid:
            red = red[:, :n_valid]
        full = red.new_full((x2d.shape[0], vocab), float("-inf"))
        full.index_copy_(1, ids, red)
        return full.view(*orig_shape[:-1], vocab)
    wk = payload
    red = torch.nn.functional.linear(hidden_states.to(wk.dtype), wk)
    full = red.new_full((red.shape[0], vocab), float("-inf"))
    full.index_copy_(1, ids, red)
    return full


if _dv_os.environ.get("VLLM_MTP_DRAFT_VOCAB"):
    Qwen3_8FlashNextMTP.compute_logits = _dv_compute_logits  # type: ignore[method-assign]
    _dv_logger.info("MTP reduced draft vocabulary enabled: %s", _dv_os.environ["VLLM_MTP_DRAFT_VOCAB"])
'''

src = open(TARGET).read()
if MARK in src:
    print("  draft-vocab hook already installed"); sys.exit(0)
import re
m = re.search(r"^class (\w+MTP)\(", src, re.M)
assert m, "MTP class not found (expected 'class <Name>MTP(')"
MTP_CLASS = m.group(1)   # Qwen4ExpMTP
open(TARGET, "w").write(src.rstrip("\n") + HOOK.replace("Qwen3_8FlashNextMTP", MTP_CLASS))
import ast; ast.parse(open(TARGET).read())
print("  draft-vocab hook INSTALLED in", TARGET, "(inert unless VLLM_MTP_DRAFT_VOCAB is set)")
