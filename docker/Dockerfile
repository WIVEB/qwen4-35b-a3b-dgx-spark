# vLLM day-0 Qwen4 image + the recipe's patches:
#   - patches/frspec: reduced draft vocabulary for the MTP head (inert unless VLLM_MTP_DRAFT_VOCAB is set)
#   - patches/lmhead: INT8 target lm_head through Marlin (inert unless VLLM_LM_HEAD_INT8=1)
#   - patches/mtp:    INT8 MTP draft layer (7 linears + 256 MoE experts) through Marlin (inert unless VLLM_MTP_INT8=1)
#   - patches/qad:    load a quantized lm_head, MXFP8 in the QAD release (inert unless VLLM_QUANTIZED_LM_HEAD=1)
#   - patches/dflash: DFlash2 drafter support for Qwen4Exp (allowlist, aux-hidden-state capture, draft vocabulary)
# Build: docker build -t qwen4-vllm:recipe -f docker/Dockerfile .
FROM vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
ARG SITE=/usr/local/lib/python3.14/dist-packages
COPY patches /tmp/patches
RUN python3 /tmp/patches/qad/patch_lm_head_quant_config.py $SITE \
 && python3 /tmp/patches/frspec/patch_mtp_draft_vocab.py $SITE/vllm/models/qwen4_exp/nvidia/mtp.py \
 && python3 /tmp/patches/lmhead/patch_lm_head_int8.py $SITE/vllm/models/qwen4_exp/nvidia/model.py \
 && python3 /tmp/patches/mtp/patch_mtp_layer_int8.py $SITE/vllm/models/qwen4_exp/nvidia/mtp.py \
 && python3 /tmp/patches/dflash/01_qwen4exp_allowlist_dflash.py $SITE \
 && python3 /tmp/patches/dflash/02b_verify_mtp_target_hidden_states_none_guard.py $SITE \
 && python3 /tmp/patches/dflash/03b_qwen4exp_aux_hidden_states_capture.py $SITE \
 && python3 /tmp/patches/dflash/04_dflash2_draft_vocab.py $SITE \
 && rm -rf /tmp/patches
