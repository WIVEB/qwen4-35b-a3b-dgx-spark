#!/bin/bash
# Serve Qwen4-35B-A3B (NVFP4) with vLLM on one NVIDIA GB10 box (DGX Spark / ASUS Ascent GX10).
#
#   DRAFTER=mtp     (default) native MTP head, best under concurrency (agents, sub-agents, several users)
#   DRAFTER=dflash  RadixArk DFlash2 drafter, best only for strictly sequential use (one request at a time)
#
# Every setting is an environment variable:
#   MTP=2              MTP draft tokens (DRAFTER=mtp). 2 measured best: the head is trained for one step and
#                      its acceptance falls fast after that (see README)
#   DRAFT_VOCAB=       path to a reduced draft vocabulary .npy (tools/make_draft_vocab.py); empty = full vocabulary
#   ENGRAM_DISK=1      read the 20.5 GB n-gram (Engram/PLE) table from disk instead of memory: ~2.5x KV cache
#   MEM=0.70           --gpu-memory-utilization (counts everything in vLLM; leave room, the GB10 freezes when full)
#   CTX=524288         max context per request
#   KV=fp8             KV cache dtype
#   ASYNC=3            --async-scheduling-depth (vLLM minimum and default: 2)
#   SSM=bfloat16       GDN (linear attention) state dtype; the checkpoint asks float32. bf16: +5-8% decode, quality
#                      within run-to-run noise in our token-level test (see README)
#   LM_HEAD_INT8=0     1 = INT8 weight-only target lm_head (patches/lmhead): half the head's bytes per step
#   DRAFT_LM_HEAD_INT8=0  1 = INT8 weight-only MTP draft head (requires DRAFT_VOCAB; 188->94 MiB at 48k, 125->62 at 32k)
#   MTP_INT8=0         1 = INT8 weight-only MTP draft layer (7 linears + 256 MoE experts, 1536->768 MiB, lossless)
#   QUANT_LM_HEAD=0    1 = load the checkpoint's own quantized lm_head (patches/qad); required for the QAD release
#                      (local-inference-lab rev ec22828e+, MXFP8 head). Leave 0 for bf16-head checkpoints.
#   SEQS=16            --max-num-seqs
#   EXTRA_ARGS=        extra vLLM arguments, split on spaces: no JSON, use dotted keys
#                      (e.g. --compilation-config.cudagraph_mode FULL_DECODE_ONLY)
#   SPEC_EXTRA=        extra speculative-config JSON fields, e.g. ',"draft_lm_head_quantization":"fp8"'
#   BATCH=8192         --max-num-batched-tokens. vLLM puts the GB10 on its small tier (2048); 8192 measured best:
#                      prefill ~1.6x faster, decode unchanged (16384/32768 were slower)
#   MOE=auto           --moe-backend (auto = FlashInfer TRT-LLM here; marlin measured equal; b12x is refused because
#                      the MTP head's experts are unquantized)
#   PORT=8000  NAME=qwen4  MODEL=RadixArk/Qwen4-35B-A3B-NVFP4 (or local-inference-lab/Qwen4-35B-A3B-NVFP4: MXFP8
#              attention, ~7% faster, small measured drift — see README)
#    DRAFT_MODEL=RadixArk/Qwen4-35B-A3B-Dflash2
#   IMG=qwen4-vllm:recipe (build with docker/Dockerfile)   HF_CACHE=~/.cache/huggingface   CACHE_DIR=~/.cache/qwen4-vllm (vLLM/FlashInfer/Triton compile caches)
set -euo pipefail
DRAFTER=${DRAFTER:-mtp}; MTP=${MTP:-2}; DRAFT_VOCAB=${DRAFT_VOCAB:-}; ENGRAM_DISK=${ENGRAM_DISK:-1}
MEM=${MEM:-0.70}; CTX=${CTX:-524288}; KV=${KV:-fp8}; ASYNC=${ASYNC:-3}; SSM=${SSM:-bfloat16}; MOE=${MOE:-auto}; BATCH=${BATCH:-8192}; SEQS=${SEQS:-16}; LM_HEAD_INT8=${LM_HEAD_INT8:-0}; DRAFT_LM_HEAD_INT8=${DRAFT_LM_HEAD_INT8:-0}; MTP_INT8=${MTP_INT8:-0}; QUANT_LM_HEAD=${QUANT_LM_HEAD:-0}; EXTRA_ARGS=${EXTRA_ARGS:-}; SPEC_EXTRA=${SPEC_EXTRA:-}
PORT=${PORT:-8000}; NAME=${NAME:-qwen4}; IMG=${IMG:-qwen4-vllm:recipe}
MODEL=${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}; DRAFT_MODEL=${DRAFT_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}; CACHE_DIR=${CACHE_DIR:-$HOME/.cache/qwen4-vllm}

ARGS=(); ENV=(); VOL=()
[ "$LM_HEAD_INT8" = 1 ] && ENV+=(-e VLLM_LM_HEAD_INT8=1)
[ "$QUANT_LM_HEAD" = 1 ] && ENV+=(-e VLLM_QUANTIZED_LM_HEAD=1)
[ "$ENGRAM_DISK" = 1 ] && ARGS+=(--engram-config '{"disk_offload":true}')
case "$DRAFTER" in
  mtp)
    SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true$SPEC_EXTRA}"
    if [ -n "$DRAFT_VOCAB" ]; then
      ENV+=(-e VLLM_MTP_DRAFT_VOCAB=/opt/draft_vocab.npy)
      [ "$DRAFT_LM_HEAD_INT8" = 1 ] && ENV+=(-e VLLM_MTP_DRAFT_INT8=1)
    fi
    [ "$MTP_INT8" = 1 ] && ENV+=(-e VLLM_MTP_INT8=1) ;;
  dflash)
    # 1 anchor + 7 drafted tokens (the drafter's block size). The QSA ring needs an explicit block size here.
    SPEC="{\"method\":\"dflash\",\"model\":\"$DRAFT_MODEL\",\"num_speculative_tokens\":7,\"enable_adaptive_verification\":false}"
    ARGS+=(--block-size 864)
    ENV+=(-e QWEN4_DFLASH_TAP_SHIFT=1)
    [ -n "$DRAFT_VOCAB" ] && ENV+=(-e VLLM_DFLASH_DRAFT_VOCAB=/opt/draft_vocab.npy) ;;
  *) echo "DRAFTER must be mtp or dflash" >&2; exit 1 ;;
esac
[ -n "$DRAFT_VOCAB" ] && VOL+=(-v "$(realpath "$DRAFT_VOCAB")":/opt/draft_vocab.npy:ro)

mkdir -p "$CACHE_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped --gpus all --ipc host \
  --cpuset-cpus 5-9,15-19 --ulimit memlock=-1 --ulimit stack=67108864 \
  --log-opt max-size=50m --log-opt max-file=3 -p "$PORT":8000 \
  -v "$CACHE_DIR":/root/.cache -v "$HF_CACHE":/root/.cache/huggingface "${VOL[@]}" \
  -e VLLM_USE_RUST_FRONTEND=1 "${ENV[@]}" \
  "$IMG" "$MODEL" --served-model-name qwen4-35b-a3b --host 0.0.0.0 --port 8000 --trust-remote-code \
  --enable-prefix-caching --enable-prompt-tokens-details --tensor-parallel-size 1 \
  --gpu-memory-utilization "$MEM" --max-model-len "$CTX" --max-num-seqs "$SEQS" --async-scheduling-depth "$ASYNC" \
  --kv-cache-dtype "$KV" --attention-config.indexer_kv_dtype fp8 --mamba-ssm-cache-dtype "$SSM" --moe-backend "$MOE" --max-num-batched-tokens "$BATCH" \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 "${ARGS[@]}" \
  --speculative-config "$SPEC" $EXTRA_ARGS >/dev/null
echo "$NAME started on :$PORT (DRAFTER=$DRAFTER DRAFT_VOCAB=${DRAFT_VOCAB:-none} ENGRAM_DISK=$ENGRAM_DISK SSM=$SSM MOE=$MOE MEM=$MEM CTX=$CTX)"
echo "follow: docker logs -f $NAME   (first start compiles kernels and can take several minutes)"
