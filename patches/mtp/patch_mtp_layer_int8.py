#!/usr/bin/env python3
"""Build-time patch (qwen4-gx10-recipe): INT8 weight-only MTP draft layer through Marlin W8A16.

In both NVFP4 checkpoints, the entire MTP draft layer (7 dense projections + 256 routed MoE experts,
~1.7 GB total) stays unquantized bf16 and is read on every drafted token. With VLLM_MTP_INT8=1,
those 7 dense linears and all 256 MTP experts are quantized at load time to INT8 (one scale per row,
symmetric uint8b128) and executed via vLLM's GPTQ-Marlin W8A16 linear and MoE kernels, freeing the
bf16 weight copies right after repacking (+~0.9 GiB KV cache). Because the target model still
verifies every drafted token with its own untouched weights, output quality is mathematically
identical. Hyper-Connection linears are left untouched so vLLM's fused CuTeDSL/Triton HC kernels
continue to run.

usage: patch_mtp_layer_int8.py <path to vllm/models/qwen4_exp/nvidia/mtp.py>
Inert unless VLLM_MTP_INT8=1 is set at runtime.
"""
import ast
import sys

TARGET = sys.argv[1]
MARK = "qwen4-gx10-recipe: INT8 MTP layer"
HOOK = '''

# --- qwen4-gx10-recipe: INT8 MTP layer (VLLM_MTP_INT8=1) -------------------------------------
import os as _mi_os
from vllm.logger import init_logger as _mi_init_logger
from vllm.model_executor.layers.linear import (
    LinearBase as _MiLinearBase,
    UnquantizedLinearMethod as _MiUnquantLinear,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod as _MiUnquantMoE,
)

_mi_logger = _mi_init_logger(__name__)


def _mi_pack_int8_2d(w: torch.Tensor):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales

    n, k = w.shape
    dev, dtype = w.device, w.dtype
    scale = w.abs().amax(dim=1).float().clamp(min=1e-12) / 127.0
    packed = torch.empty(k // 4, n, dtype=torch.int32, device=dev)
    step = 16384
    for i in range(0, n, step):
        end = min(i + step, n)
        q = (w[i:end].float() / scale[i:end, None]).round().clamp(-128, 127).add(128).to(torch.int32)
        q = q.t().reshape(k // 4, 4, -1)
        packed[:, i:end] = q[:, 0] | (q[:, 1] << 8) | (q[:, 2] << 16) | (q[:, 3] << 24)
    qw = ops.gptq_marlin_repack(b_q_weight=packed, size_k=k, size_n=n, num_bits=8)
    del packed
    s = marlin_permute_scales(scale.to(dtype).view(1, n), k, n, -1)
    return qw, s


class _MtpLinearInt8Method(_MiUnquantLinear):
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        w = layer.weight.data
        if w.ndim != 2 or w.shape[0] % 64 != 0 or w.shape[1] % 64 != 0 or w.dtype != torch.bfloat16:
            return
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
        n, k = w.shape
        qw, s = _mi_pack_int8_2d(w)
        zp = torch.empty(0, dtype=torch.int, device=w.device)
        ws = marlin_make_workspace_new(w.device)
        layer._mtp_int8 = (qw, s, zp, ws, n, k, w.dtype)
        layer.weight.data = torch.empty(0, dtype=w.dtype, device=w.device)

    def apply(self, layer, x, bias=None):
        st = getattr(layer, "_mtp_int8", None)
        if st is None:
            return super().apply(layer, x, bias)
        from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
        from vllm.scalar_type import scalar_types
        qw, s, zp, ws, n, k, dtype = st
        orig_shape = x.shape
        x2d = x.reshape(-1, k).to(dtype)
        out = apply_gptq_marlin_linear(x2d, qw, s, zp, ws, scalar_types.uint8b128, n, k)
        out = out.view(*orig_shape[:-1], n)
        return out if bias is None else out + bias


class _MtpMoEInt8Method(_MiUnquantMoE):
    def __init__(self, moe_config):
        super().__init__(moe_config)

    def process_weights_after_loading(self, layer):
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        if (
            w13.ndim != 3 or w2.ndim != 3
            or w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16
            or w13.shape[1] % 64 != 0 or w13.shape[2] % 64 != 0
            or w2.shape[1] % 64 != 0 or w2.shape[2] % 64 != 0
        ):
            super().process_weights_after_loading(layer)
            return
        e = w13.shape[0]
        dev = w13.device
        bf16_mib = (w13.numel() * w13.element_size() + w2.numel() * w2.element_size()) / 2**20
        q13_list, s13_list = [], []
        for i in range(e):
            qw, s = _mi_pack_int8_2d(w13[i])
            q13_list.append(qw)
            s13_list.append(s)
        qw13 = torch.stack(q13_list, dim=0).contiguous()
        s13 = torch.stack(s13_list, dim=0).contiguous()
        del q13_list, s13_list
        layer.w13_weight.data = torch.empty(0, dtype=w13.dtype, device=dev)

        q2_list, s2_list = [], []
        for i in range(e):
            qw, s = _mi_pack_int8_2d(w2[i])
            q2_list.append(qw)
            s2_list.append(s)
        qw2 = torch.stack(q2_list, dim=0).contiguous()
        s2 = torch.stack(s2_list, dim=0).contiguous()
        del q2_list, s2_list
        layer.w2_weight.data = torch.empty(0, dtype=w2.dtype, device=dev)

        ws = torch.zeros(4096, dtype=torch.int32, device=dev)
        int8_mib = (qw13.numel() * qw13.element_size() + qw2.numel() * qw2.element_size()) / 2**20
        layer._mtp_moe_int8 = (qw13, qw2, s13, s2, ws)
        _mi_logger.info(
            "MTP MoE INT8 (Marlin W8A16): %d experts, %.0f -> %.0f MiB",
            e, bf16_mib, int8_mib,
        )

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        st = getattr(layer, "_mtp_moe_int8", None)
        if st is None or shared_experts is not None:
            return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
        from vllm.scalar_type import scalar_types
        qw13, qw2, s13, s2, ws = st
        return fused_marlin_moe(
            hidden_states=x.contiguous(),
            w1=qw13,
            w2=qw2,
            bias1=None,
            bias2=None,
            w1_scale=s13,
            w2_scale=s2,
            topk_weights=topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float(),
            topk_ids=topk_ids,
            quant_type_id=scalar_types.uint8b128.id,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.global_num_experts,
            activation=layer.activation,
            expert_map=layer.expert_map,
            workspace=ws,
        )


def _mi_wrap_predictor_init(cls):
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        n_lin, n_moe = 0, 0
        for name, mod in self.named_modules():
            if "hyper_connection" in name:
                continue
            if isinstance(mod, _MiLinearBase) and type(getattr(mod, "quant_method", None)) is _MiUnquantLinear:
                w = getattr(mod, "weight", None)
                if w is not None and w.ndim == 2 and w.shape[0] % 64 == 0 and w.shape[1] % 64 == 0:
                    mod.quant_method = _MtpLinearInt8Method()
                    n_lin += 1
            elif type(getattr(mod, "quant_method", None)) is _MiUnquantMoE:
                mod.quant_method = _MtpMoEInt8Method(mod.quant_method.moe)
                n_moe += 1
        _mi_logger.info("MTP INT8 armed on %d dense linears + %d MoE layer(s) (Marlin W8A16)", n_lin, n_moe)

    cls.__init__ = __init__


if _mi_os.environ.get("VLLM_MTP_INT8") == "1":
    _mi_wrap_predictor_init(Qwen4ExpMultiTokenPredictor)
    _mi_logger.info("MTP layer INT8 enabled (VLLM_MTP_INT8=1)")
'''

src = open(TARGET).read()
if MARK in src:
    print("  MTP layer INT8 hook already installed"); sys.exit(0)
assert "class Qwen4ExpMultiTokenPredictor(" in src, "Qwen4ExpMultiTokenPredictor not found"
open(TARGET, "w").write(src.rstrip("\n") + HOOK)
ast.parse(open(TARGET).read())
print("  MTP layer INT8 hook INSTALLED in", TARGET, "(inert unless VLLM_MTP_INT8=1)")
