#!/usr/bin/env python3
"""Verify (do NOT patch) that the None-guard for get_mtp_target_hidden_states()
is already present in the current vLLM (image qwen4-vllm:frspec, built from
vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286).

History: our October 2026 port for vLLM v0.31 (earlier local patch set, 
02_gpu_model_runner_none_guard.py) patched two call sites in the old monolithic
vllm/v1/worker/gpu_model_runner.py that subscripted
self.model.get_mtp_target_hidden_states() WITHOUT checking for None first:

    pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()
    spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # TypeError if None

Qwen4Exp (vllm/models/qwen4_exp/nvidia/model.py) always DEFINES
get_mtp_target_hidden_states() (it is unconditional on the class), but its
backing buffer (self.model._mtp_hidden_buffer) is only allocated when
speculative_config.method == "mtp" -- it stays None for method=dflash/dflash2.
Upstream vLLM issue #56088, blocker 2/5.

Re-anchoring for the current image (12/2026): the old gpu_model_runner.py was
split up; the runner-side consumer of this accessor now lives in
vllm/v1/worker/gpu/spec_decode/utils.py::get_drafter_hidden_states(), which
ALREADY guards the None case (verified by reading the current file, image
qwen4-vllm:frspec, 2026-12-04):

    def get_drafter_hidden_states(model, hidden_states):
        get_target_hidden_states = getattr(model, "get_mtp_target_hidden_states", None)
        if get_target_hidden_states is None:
            return hidden_states
        target_hidden_states = get_target_hidden_states()
        if target_hidden_states is None:
            return hidden_states
        return target_hidden_states[: hidden_states.shape[0]]

This is upstream's own fix for blocker 2/5 (unrelated to our October patch;
presumably landed independently between v0.31 and this image). No patch is
needed, and the old patch 02 does not even have an anchor to attach to on this
file anymore (grep confirms get_mtp_target_hidden_states has exactly one call
site here, already None-safe).

This script makes NO modification. It only asserts the guard is present, so
a future image bump that regresses this safety net fails the Docker build
loudly (ast.parse of an untouched file always succeeds, so the assertion is
the only thing that can catch a regression here).

usage: 02b_verify_mtp_target_hidden_states_none_guard.py <dist-packages root>
"""
import ast
import sys

UTILS_PY = f"{sys.argv[1]}/vllm/v1/worker/gpu/spec_decode/utils.py"
s = open(UTILS_PY).read()

NEEDLE = (
    "    get_target_hidden_states = getattr(model, \"get_mtp_target_hidden_states\", None)\n"
    "    if get_target_hidden_states is None:\n"
    "        return hidden_states\n"
    "    target_hidden_states = get_target_hidden_states()\n"
    "    if target_hidden_states is None:\n"
    "        return hidden_states\n"
    "    return target_hidden_states[: hidden_states.shape[0]]\n"
)
assert s.count(NEEDLE) == 1, (
    "vllm/v1/worker/gpu/spec_decode/utils.py::get_drafter_hidden_states() no "
    "longer contains the expected None-guard verbatim (expected 1 match, "
    f"found {s.count(NEEDLE)}). This means either the code moved again (go "
    "re-read it and write a REAL patch 02c if the None-dereference bug is "
    "back) or the guard's wording changed (update this verification script's "
    "NEEDLE). Refusing to build an image on an unverified assumption."
)
ast.parse(s)  # unchanged, but keep the same safety habit as the mutating patches
print(
    "v1/worker/gpu/spec_decode/utils.py: get_drafter_hidden_states() already "
    "None-safe for Qwen4Exp method=dflash/dflash2 -- no patch needed (verified, "
    "not modified) OK"
)
