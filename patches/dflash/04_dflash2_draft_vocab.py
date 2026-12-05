#!/usr/bin/env python3
"""Build-time patch (qwen4-gx10-recipe): reduced draft vocabulary for the DFlash2 drafter.

The DFlash2 drafter has its OWN output head (not shared with the target), with the full 248,320-row vocabulary, i.e.
the same id space as the target. compute_candidates() scores all drafted positions of all requests in one matmul
against that head, which is the expensive, memory-bound read.

With VLLM_DFLASH_DRAFT_VOCAB=<ids.npy>, compute_candidates() multiplies only by the listed rows (a private slice of
the drafter's own head; the target head is never touched) and scatters the result into a full-vocabulary tensor filled
with -inf before the top-k, so ids outside the set simply cannot win. The target still verifies against all 248,320
rows: outputs are unchanged, only the acceptance rate can move. The drafter's own top-16 candidate selection is
unaffected in structure (it just picks among the allowed ids).

usage: 04_dflash2_draft_vocab.py <site-packages root>   (inert unless VLLM_DFLASH_DRAFT_VOCAB is set at runtime)
"""
import ast
import sys

TARGET = f"{sys.argv[1]}/vllm/model_executor/models/qwen3_dflash2.py"
MARK = "qwen4-gx10-recipe: reduced draft vocabulary (DFlash2)"

ANCHOR = (
    '    def compute_candidates(\n'
    '        self, hidden_states: torch.Tensor\n'
    '    ) -> tuple[torch.Tensor, torch.Tensor]:\n'
    '        return self.candidate_logits_processor.get_top_k_tokens(\n'
    '            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n'
    '        )\n'
)

HOOK = '''

# --- qwen4-gx10-recipe: reduced draft vocabulary (DFlash2) (VLLM_DFLASH_DRAFT_VOCAB=<ids.npy>) ---
import os as _dv_os
from vllm.logger import init_logger as _dv_init_logger

_dv_logger = _dv_init_logger(__name__)


def _dv_compute_candidates(self, hidden_states: torch.Tensor):
    st = getattr(self, "_dv_state", None)
    if st is None:
        import numpy as _np

        assert getattr(self.lm_head, "tp_size", 1) == 1, (
            "DFlash2 reduced draft vocabulary patch assumes tp_size=1 "
            "(single-GPU GX10 deployment); multi-GPU TP sharding is not handled."
        )
        lp = self.candidate_logits_processor
        w = self.lm_head.weight  # the DFlash2 drafter's OWN head (tie_word_embeddings=false
        # in incoai's config.json: never shared with the target's lm_head, unlike MTP's
        # _maybe_share_lm_head). draft_vocab_size is unset in that config so it defaults to
        # vocab_size: this head already lives in the FULL target id space, no d2t remap needed.
        ids = torch.from_numpy(
            _np.load(_dv_os.environ["VLLM_DFLASH_DRAFT_VOCAB"]).astype(_np.int64)
        )
        ids = ids.to(w.device)
        vocab = int(lp.org_vocab_size)
        ids = ids[(ids >= 0) & (ids < vocab)]
        wk = w.index_select(0, ids).contiguous()
        st = self._dv_state = (ids, wk, vocab)
        _dv_logger.info(
            "DFlash2 reduced draft vocabulary: %d of %d rows (%.0f -> %.0f MiB per draft step)",
            ids.numel(), vocab,
            w.shape[0] * w.shape[1] * w.element_size() / 2**20,
            wk.numel() * wk.element_size() / 2**20,
        )
    ids, wk, vocab = st
    lp = self.candidate_logits_processor
    # Same matmul as LogitsProcessor._apply_head, against the sliced head only: one
    # read of `wk` (len(ids) rows) instead of the full head (vocab rows) per draft step.
    red = torch.nn.functional.linear(hidden_states.to(wk.dtype), wk)
    full = red.new_full((red.shape[0], vocab), float("-inf"))
    full.index_copy_(1, ids, red)
    k = self.model.candidate_selector.top_k
    values, top_ids = torch.topk(full, k, dim=-1)
    values = values.float()
    if lp.scale != 1.0:
        values = values * lp.scale
    if lp.soft_cap is not None:
        values = torch.tanh(values / lp.soft_cap) * lp.soft_cap
    # top_ids already index the FULL vocabulary (index_copy_ placed the reduced logits
    # at their true global columns): no local->global remap needed. Ids outside the
    # reduced set simply cannot win the topk (-inf), exactly as in patch_mtp_draft_vocab.py.
    # The target still verifies every drafted token over the full 248,320-row vocabulary:
    # only candidate SELECTION narrows, output distribution is unaffected.
    return top_ids, values


if _dv_os.environ.get("VLLM_DFLASH_DRAFT_VOCAB"):
    DFlash2Qwen3ForCausalLM.compute_candidates = _dv_compute_candidates  # type: ignore[method-assign]
    _dv_logger.info(
        "DFlash2 reduced draft vocabulary enabled: %s",
        _dv_os.environ["VLLM_DFLASH_DRAFT_VOCAB"],
    )
'''

src = open(TARGET).read()
if MARK in src:
    print("  DFlash2 draft-vocab hook already installed")
    sys.exit(0)

assert src.count(ANCHOR) == 1, (
    f"DFlash2Qwen3ForCausalLM.compute_candidates: expected 1 match, found "
    f"{src.count(ANCHOR)}. The target has moved since v0.31.0-dflash; re-anchor by hand."
)

open(TARGET, "w").write(src.rstrip("\n") + HOOK)
ast.parse(open(TARGET).read())
print("  DFlash2 draft-vocab hook INSTALLED in", TARGET, "(inert unless VLLM_DFLASH_DRAFT_VOCAB is set)")
