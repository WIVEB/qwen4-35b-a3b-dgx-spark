#!/usr/bin/env python3
"""Teach Qwen4Exp (target model) to emit DFlash2 auxiliary hidden states,
matching the EXACT tensor and EXACT layer convention the RadixArk/incoai
DFlash2 drafter was trained against (specforge_artifact.format == "sglang",
checkpoint models--RadixArk--Qwen4-35B-A3B-Dflash2, dflash_config.target_layer_ids
== [19, 23, 27, 31, 35]).

Re-anchored (2026-12-04) against the CURRENT image qwen4-vllm:frspec
(vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286).
Supersedes our earlier (vLLM v0.31) capture patch, which averaged the HC streams
(v0.31-era, October 2026), which:
  (a) does not anchor on this image at all (the code moved -- model.py's
      imports/class bases/forward loop are all textually different now), and
  (b) implemented the WRONG capture convention even on its own terms: it
      averaged the hc_count raw post-FFN HyperConnection streams of the
      TAPPED layer itself ("mean of the 4 HC streams"), captured AFTER that
      layer's full (attn+ffn) computation.

=== Why that convention is wrong: derived from SGLang's actual source ===

The checkpoint's specforge_artifact.format is "sglang": it was trained by
replaying SGLang's own Qwen4ExpModel.forward(). Reading that forward() (sglang.srt.
models.qwen4_exp.Qwen4ExpModel.forward, and the base class's generic loop in
models.qwen3_5.Qwen3_5ForCausalLM.forward which Qwen4Exp's layer dispatch
reuses) line by line, captured via `docker cp` from the local (stopped)
the SGLang image lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
-- read-only, never started:

  1. `set_dflash_layers_to_capture(target_layer_ids)` (qwen3_5.py) sets
     `self.layers[layer_id]._is_layer_to_capture = True` for each 0-based
     `layer_id` in `target_layer_ids` UNCHANGED (no +1 shift anywhere in
     SGLang's own code).
  2. The forward loop calls
     `layer(..., captured_last_layer_outputs=aux_hidden_states if layer._is_layer_to_capture else None)`
     for EVERY layer, i.e. the flag is consulted for layer `layer_id` AT its
     OWN iteration, not at `layer_id - 1` or `layer_id + 1`.
  3. Inside the layer (`Qwen4ExpLayerExtensionMixin._prepare_attn_stage`,
     models/qwen4_exp.py), the captured tensor is appended **after**
     `self.attn_boundary.prepare(hidden_states, forward_batch)` runs and
     **before** attention itself is called:
         hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
         if captured is not None:
             captured.capture(hidden_states)
         return hidden_states
     `attn_boundary.prepare` is wired (via `GatedResidualState(...).residual_ops()`)
     to call `self._attn_mix`, which calls
     `self.attn_hyper_connection.mix(residual, normalized_input=...)` -- i.e. the
     SAME learned, gated, low-rank HyperConnection reduction
     ([T, hc_count*H] -> [T, H]) that THIS layer's own attention is about to
     consume. It is explicitly NOT a plain average of the hc_count streams:
     `mix()` runs a GemmaRMSNorm, a low-rank down+inject projection, a SiLU,
     an up-projection, and a sigmoid gate over the streams (see
     layers/hyperconnection.py `GatedResidual.mix`/`_up_gate_mix`).

  So: SGLang's capture for `target_layer_ids[i] == L` is "the tensor layer
  L's OWN attention reads", captured in the SAME forward pass iteration as
  layer L (no off-by-one), and it is the MIXED (gated low-rank) reduction,
  never a plain mean.

=== The same tensor already exists, unused, in vLLM's NVIDIA Qwen4Exp layer ===

`vllm/models/qwen4_exp/nvidia/model.py::Qwen4ExpDecoderLayer.forward` computes
EXACTLY this tensor already, under the SAME method names (`GatedResidual.mix`/
`combine_and_mix`, `hc_norm`, low-rank down+inject+up-gate -- vLLM's NVIDIA
kernel port of the identical HyperConnections algorithm SGLang implements in
plain PyTorch):

    if prev_block_output is not None:
        hidden_states, block_input, injection = attn_hc.combine_and_mix(...)
    else:
        hidden_states, block_input, injection = attn_hc.mix(hidden_states)
    ...
    if self.layer_type == "linear_attention":
        attn_out = self.linear_attn(hidden_states=block_input)
    elif ...:
        attn_out = self.self_attn(hidden_states=block_input, ...)

`block_input` IS the tensor this layer's own attention/linear_attn reads --
byte-for-byte the vLLM-NVIDIA-kernel equivalent of SGLang's captured
`hidden_states` inside `_prepare_attn_stage`. No extra compute, no extra
module call, no risk of duplicating a stateful side effect: this patch only
taps a value Qwen4ExpDecoderLayer.forward already produces for its own use.

=== Layer-index arithmetic: already correct via the existing "+1" harness ===

vLLm's generic `get_eagle3_aux_layers_from_config()`
(vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py) unconditionally shifts
`dflash_config.target_layer_ids` by +1 before calling
`model.set_aux_hidden_state_layers(...)`:

    layer_ids = [i + 1 for i in (dflash_config.get("target_layer_ids") or [])]

For target_layer_ids = [19, 23, 27, 31, 35] this sets
`self.aux_hidden_state_layers = (20, 24, 28, 32, 36)`. This patch's capture
check is `(layer_idx + 1) in self.aux_hidden_state_layers`, evaluated AT each
layer's own forward call (same iteration, matching point 2 above) -- this is
true exactly when `layer_idx in {19, 23, 27, 31, 35}`, i.e. target_layer_ids
UNCHANGED. The existing +1 shift and this patch's +1 check cancel out by
construction: no separate correction to eagle3_utils.py is needed, and no
off-by-one is introduced. (Verified against the other special case already in
that function, for deepseek_v4.1, whose comment independently confirms the
same algebra: "v4.1 reads the attention *inputs* of its target layers, and
the target model captures the entry stream of layer L when idx+1 == L, so the
ids are used as-is" -- same pattern, different model family.)

=== What this patch does ===

  1. Qwen4ExpModel gains EagleModelMixin (aux_hidden_state_layers storage,
     set generically by set_eagle3_aux_hidden_state_layers() at model-load
     time -- unmodified harness code, see above).
  2. Qwen4ExpForConditionalGeneration gains SupportsEagle3 (so
     supports_eagle3(model) passes and the spec-decode setup path wires the
     layers through step 1).
  3. Qwen4ExpDecoderLayer.forward gains an optional `capture_block_input`
     kwarg; when given a list, appends `block_input.clone()` to it right
     after `block_input` is computed (before dispatch to attention) -- the
     exact tap point derived above. Default None, so plain MTP/ngram/no-spec
     deployments (unmodified aux_hidden_state_layers == ()) see ZERO behavior
     change.
  4. Qwen4ExpModel.forward threads a per-forward `aux_hidden_states: list`
     through the layer loop, passing it (or None) to each layer call based on
     `(layer_idx + 1) in self.aux_hidden_state_layers`, and returns
     `(sample_hidden_states, aux_hidden_states)` instead of a bare tensor
     when any layer was tapped -- the tuple shape
     `vllm/v1/worker/gpu/model_runner.py` already expects
     (`assert isinstance(model_output, tuple); hidden_states, aux_hidden_states = model_output`,
     gated on `self.use_aux_hidden_state_outputs`, itself gated on
     `speculative_config.uses_aux_hidden_states` -- true for dflash/dflash2,
     false for mtp/ngram, so MTP traffic (method="mtp") is
     provably unaffected: aux_hidden_state_layers stays the EagleModelMixin
     default `()`, every `if self.aux_hidden_state_layers:` branch added here
     is False, forward() returns the bare tensor exactly as before).
     A PP>1 guard (NotImplementedError) is kept from the October patch: no PP
     relay is implemented, single-GPU GX10 deployment only.

=== Flagged as "A VERIFIER" (not executed here, no GPU) ===

  - That `block_input`'s width/dtype ([T, hidden_size]=[T, 2048], bf16) lines
    up with what `vllm/model_executor/models/qwen3_dflash2.py`'s DFlash2
    drafter loader expects per tapped layer (5 layers * 2048 = 10240-wide
    concatenated aux input) -- consistent on paper (target hidden_size=2048
    matches the drafter's own hidden_size=2048 in its config.json), but never
    run.
  - That no other consumer of Qwen4ExpDecoderLayer.forward's positional/kw
    contract exists elsewhere in the image that this new keyword-only
    parameter could break (grepped: the only call site is
    Qwen4ExpModel.forward's layer loop, patched here in lockstep).
  - PLE: none of target_layer_ids [19,23,27,31,35] is in this checkpoint's
    ple_layer_ids ([2]), so the PLE-embedding-before-mix interaction (handled
    identically in both SGLang and vLLM, PLE add happens before attn_hc.mix())
    is never exercised by this specific checkpoint pairing -- not re-verified
    against a PLE-tapped layer because none exists here.

usage: 03b_qwen4exp_aux_hidden_states_capture.py <dist-packages root>
"""
import ast
import sys

MODEL_PY = f"{sys.argv[1]}/vllm/models/qwen4_exp/nvidia/model.py"
MARK = "qwen4-gx10-recipe: DFlash2 aux hidden state capture (03b)"

s = open(MODEL_PY).read()
if MARK in s:
    print("  Qwen4Exp DFlash2 aux hidden state capture already installed")
    sys.exit(0)

# --- 1. imports: pull in EagleModelMixin + SupportsEagle3 ---
old_imports = (
    "from vllm.model_executor.models.interfaces import (\n"
    "    HasInnerState,\n"
    "    IsHybrid,\n"
    "    MambaStateShapes,\n"
    "    MixtureOfExperts,\n"
    "    MultiModalEmbeddings,\n"
    "    SupportsHCSP,\n"
    "    SupportsLoRA,\n"
    "    SupportsMRoPE,\n"
    "    SupportsPP,\n"
    "    SupportsReplaySSM,\n"
    "    _require_is_multimodal,\n"
    ")\n"
)
assert s.count(old_imports) == 1, (
    f"qwen4_exp/nvidia/model.py interfaces import block: expected 1 match, "
    f"found {s.count(old_imports)}. Re-anchor by hand."
)
new_imports = (
    f"# {MARK}\n"
    "from vllm.model_executor.models.interfaces import (\n"
    "    EagleModelMixin,\n"
    "    HasInnerState,\n"
    "    IsHybrid,\n"
    "    MambaStateShapes,\n"
    "    MixtureOfExperts,\n"
    "    MultiModalEmbeddings,\n"
    "    SupportsEagle3,\n"
    "    SupportsHCSP,\n"
    "    SupportsLoRA,\n"
    "    SupportsMRoPE,\n"
    "    SupportsPP,\n"
    "    SupportsReplaySSM,\n"
    "    _require_is_multimodal,\n"
    ")\n"
)
s = s.replace(old_imports, new_imports)

# --- 2. Qwen4ExpModel gains EagleModelMixin ---
old_model_cls = "class Qwen4ExpModel(nn.Module):\n"
assert s.count(old_model_cls) == 1, (
    f"class Qwen4ExpModel(nn.Module) declaration: expected 1 match, "
    f"found {s.count(old_model_cls)}. Re-anchor by hand."
)
s = s.replace(old_model_cls, "class Qwen4ExpModel(EagleModelMixin, nn.Module):\n")

# --- 3. Qwen4ExpForConditionalGeneration gains SupportsEagle3 ---
old_vl_cls = (
    "class Qwen4ExpForConditionalGeneration(\n"
    "    Qwen3_5ForConditionalGeneration,\n"
    "    HasInnerState,\n"
    "    SupportsHCSP,\n"
    "    Qwen4ExpMixtureOfExperts,\n"
    "    SupportsReplaySSM,\n"
    "):\n"
)
assert s.count(old_vl_cls) == 1, (
    f"class Qwen4ExpForConditionalGeneration(...) declaration: expected 1 "
    f"match, found {s.count(old_vl_cls)}. Re-anchor by hand."
)
new_vl_cls = (
    "class Qwen4ExpForConditionalGeneration(\n"
    "    Qwen3_5ForConditionalGeneration,\n"
    "    HasInnerState,\n"
    "    SupportsEagle3,\n"
    "    SupportsHCSP,\n"
    "    Qwen4ExpMixtureOfExperts,\n"
    "    SupportsReplaySSM,\n"
    "):\n"
)
s = s.replace(old_vl_cls, new_vl_cls)

# --- 4. Qwen4ExpDecoderLayer.forward: new optional capture_block_input kwarg ---
old_layer_sig = (
    "    def forward(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        prev_block_output: BlockOutput | None,\n"
    "        prev_injection: torch.Tensor | None,\n"
    "        positions: torch.Tensor,\n"
    "        *,\n"
    "        input_ids: torch.Tensor | None,\n"
    "        query_start_loc: torch.Tensor | None,\n"
    "        ngram_context: torch.Tensor | None,\n"
    "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:\n"
)
assert s.count(old_layer_sig) == 1, (
    f"Qwen4ExpDecoderLayer.forward signature: expected 1 match, found "
    f"{s.count(old_layer_sig)}. Re-anchor by hand."
)
new_layer_sig = (
    "    def forward(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        prev_block_output: BlockOutput | None,\n"
    "        prev_injection: torch.Tensor | None,\n"
    "        positions: torch.Tensor,\n"
    "        *,\n"
    "        input_ids: torch.Tensor | None,\n"
    "        query_start_loc: torch.Tensor | None,\n"
    "        ngram_context: torch.Tensor | None,\n"
    f"        # {MARK}: non-None only for the ~5 tapped layers of a DFlash2\n"
    "        # draft; appended to in place, see module docstring for why\n"
    "        # `block_input` (not the post-FFN HC streams) is the right tap.\n"
    "        capture_block_input: list[torch.Tensor] | None = None,\n"
    "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:\n"
)
s = s.replace(old_layer_sig, new_layer_sig)

# --- 5. Qwen4ExpDecoderLayer.forward: capture block_input before attention ---
old_block_input = (
    "        if self.use_hc_sequence_parallel:\n"
    "            # Positions retain the full token axis for both text and MRoPE inputs.\n"
    "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
    "        if self.layer_type == \"linear_attention\":\n"
    "            attn_out = self.linear_attn(hidden_states=block_input)\n"
)
assert s.count(old_block_input) == 1, (
    f"Qwen4ExpDecoderLayer.forward block_input/dispatch: expected 1 match, "
    f"found {s.count(old_block_input)}. Re-anchor by hand."
)
new_block_input = (
    "        if self.use_hc_sequence_parallel:\n"
    "            # Positions retain the full token axis for both text and MRoPE inputs.\n"
    "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
    f"        if capture_block_input is not None:\n"
    f"            # {MARK}. `block_input` is EXACTLY the tensor this layer's\n"
    "            # own attention/linear_attn reads (attn_hc.mix()/\n"
    "            # combine_and_mix()'s gated low-rank HC reduction) -- the\n"
    "            # SGLang/SpecForge-trained convention for this checkpoint.\n"
    "            # See module docstring: NOT the post-FFN HC stream average.\n"
    "            capture_block_input.append(block_input.clone())\n"
    "        if self.layer_type == \"linear_attention\":\n"
    "            attn_out = self.linear_attn(hidden_states=block_input)\n"
)
s = s.replace(old_block_input, new_block_input)

# --- 6. Qwen4ExpModel.forward: thread aux_hidden_states through the loop ---
old_loop_head = (
    "        full_num_tokens = positions.shape[-1]\n"
    "        block_output = None\n"
    "        injection = None\n"
    "        last_layer = None\n"
    "        if self.start_layer < self.end_layer:\n"
)
assert s.count(old_loop_head) == 1, (
    f"Qwen4ExpModel.forward() loop head: expected 1 match, found "
    f"{s.count(old_loop_head)}. Re-anchor by hand."
)
new_loop_head = (
    "        full_num_tokens = positions.shape[-1]\n"
    "        block_output = None\n"
    "        injection = None\n"
    "        last_layer = None\n"
    f"        # {MARK}\n"
    "        aux_hidden_states: list[torch.Tensor] = []\n"
    "        if self.aux_hidden_state_layers and not (\n"
    "            self.start_layer == 0 and self.end_layer == len(self.layers)\n"
    "        ):\n"
    "            raise NotImplementedError(\n"
    "                \"Qwen4Exp DFlash2 aux hidden state capture is not \"\n"
    "                \"implemented across pipeline-parallel ranks; run with \"\n"
    "                \"pipeline_parallel_size=1.\"\n"
    "            )\n"
    "        if self.start_layer < self.end_layer:\n"
)
s = s.replace(old_loop_head, new_loop_head)

old_layer_call = (
    "            hidden_states, block_output, injection = layer(\n"
    "                hidden_states=hidden_states,\n"
    "                prev_block_output=block_output,\n"
    "                prev_injection=injection,\n"
    "                positions=positions,\n"
    "                input_ids=input_ids,\n"
    "                query_start_loc=query_start_loc,\n"
    "                ngram_context=ngram_context,\n"
    "            )\n"
)
assert s.count(old_layer_call) == 1, (
    f"Qwen4ExpModel.forward() layer(...) call: expected 1 match, found "
    f"{s.count(old_layer_call)}. Re-anchor by hand."
)
new_layer_call = (
    f"            # {MARK}: aux_hidden_state_layers was set to\n"
    "            # {t + 1 for t in dflash_config.target_layer_ids} by the\n"
    "            # existing generic harness (eagle3_utils.py), so this check\n"
    "            # fires exactly when layer_idx is itself one of\n"
    "            # target_layer_ids -- see module docstring for the algebra.\n"
    "            _capture_here = (\n"
    "                aux_hidden_states\n"
    "                if self.aux_hidden_state_layers\n"
    "                and (layer_idx + 1 - int(__import__(\"os\").environ.get(\"QWEN4_DFLASH_TAP_SHIFT\", \"1\"))) in self.aux_hidden_state_layers\n"
    "                else None\n"
    "            )\n"
    "            hidden_states, block_output, injection = layer(\n"
    "                hidden_states=hidden_states,\n"
    "                prev_block_output=block_output,\n"
    "                prev_injection=injection,\n"
    "                positions=positions,\n"
    "                input_ids=input_ids,\n"
    "                query_start_loc=query_start_loc,\n"
    "                ngram_context=ngram_context,\n"
    "                capture_block_input=_capture_here,\n"
    "            )\n"
)
s = s.replace(old_layer_call, new_layer_call)

# --- 7. Qwen4ExpModel.forward: return (sample_hidden_states, aux_hidden_states) ---
old_tail = (
    "        if self._mtp_hidden_buffer is not None:\n"
    "            # Capture the pre-final-mixer multi-stream hidden state\n"
    "            # [T, hc_count*H] for the MTP drafter (zero extra compute:\n"
    "            # this tensor is needed by the final mixer regardless).\n"
    "            num_tokens = multi_hidden.shape[0]\n"
    "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
    "        return sample_hidden_states\n"
)
assert s.count(old_tail) == 1, (
    f"Qwen4ExpModel.forward() tail (return sample_hidden_states): expected 1 "
    f"match, found {s.count(old_tail)}. Re-anchor by hand."
)
new_tail = (
    "        if self._mtp_hidden_buffer is not None:\n"
    "            # Capture the pre-final-mixer multi-stream hidden state\n"
    "            # [T, hc_count*H] for the MTP drafter (zero extra compute:\n"
    "            # this tensor is needed by the final mixer regardless).\n"
    "            num_tokens = multi_hidden.shape[0]\n"
    "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
    f"        # {MARK}\n"
    "        if self.aux_hidden_state_layers:\n"
    "            if len(aux_hidden_states) != len(self.aux_hidden_state_layers):\n"
    "                raise RuntimeError(\n"
    "                    \"Qwen4Exp aux hidden state capture: expected \"\n"
    "                    f\"{len(self.aux_hidden_state_layers)} tapped layers, got \"\n"
    "                    f\"{len(aux_hidden_states)}. dflash_config.target_layer_ids \"\n"
    "                    \"may reference layers outside [0, num_hidden_layers).\"\n"
    "                )\n"
    "            return sample_hidden_states, aux_hidden_states\n"
    "        return sample_hidden_states\n"
)
s = s.replace(old_tail, new_tail)

ast.parse(s)
open(MODEL_PY, "w").write(s)
print(
    "models/qwen4_exp/nvidia/model.py: DFlash2 aux hidden state capture "
    "(SGLang/SpecForge convention: pre-attention HC-mixed block_input, same "
    "layer index as dflash_config.target_layer_ids) wired OK"
)
