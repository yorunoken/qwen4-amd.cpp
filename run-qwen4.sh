#!/usr/bin/env bash
# Qwen4-35B-A3B (unsloth UD-IQ3_S) on the RX 9060 XT (Vulkan): 196608-token context with the image projector on the GPU.
# Needs this branch's build: QSA query chunks (LLAMA_GRAPH_CHUNK), the range pool mask and GGML_VK_FA_SPARSE_DEQUANT_KV.
# The 10.7 GiB n-gram table (per-layer embeddings, per_layer_token_embd) stays on the NVMe: --lazy-mode on reads
# its rows on demand (also without mmap).
# The routed experts of layers 8-31 (EXPERT_LAYERS) stay in pinned system RAM (Vulkan0_System). Decode reads them
# through the hot expert cache: a pool (GGML_VK_EXPERT_CACHE_MB) plus idle compute buffer memory keeps the hot
# experts in VRAM. Prefill copies them to VRAM on the transfer queue (radv_enable_transfer_queue).
# Memory at 192k next to a ~1.8 GiB desktop: 1024-token batches in 256-token QSA chunks keep the compute buffer at
# ~335 MiB, sparse attention skips the 384 MiB K/V dequant scratch, and the 960 MiB pool leaves ~1.4 GiB of VRAM free
# at peak, image included. That margin also covers the compute buffer, which can grow at depth, being held twice for
# a moment while it grows. --cache-ram 0 and 8 checkpoints keep ~6 GiB MemAvailable (a saved 192k state is ~2.6 GiB).
# A bigger pool (faster decode) or bigger batches (faster prefill) eat that margin: check
# qwen4-bench/ctx256-sk86EF/project.py first. 262144 fits only with a 384 MiB pool and less margin.
# N-gram drafting speeds up edits that copy long spans of the prompt. Set SPEC=0 for plain decode.
# To turn thinking off per request: chat_template_kwargs {"enable_thinking": false}.
# MODEL=/path/to/other.gguf, CTX=N, UB=N or EXPERT_LAYERS=REGEX override the defaults. Extra args pass through; an extra -ot
# does not override the expert split (the first matching pattern wins), so change EXPERT_LAYERS instead.
cd "$(dirname "$0")"
MODEL="${MODEL:-/home/yorunoken/Models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf}"
MMPROJ="${MMPROJ:-/home/yorunoken/Models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf}"
EXPERT_LAYERS="${EXPERT_LAYERS:-[89]|1[0-9]|2[0-9]|3[01]}"
UB="${UB:-1024}"
export GGML_VK_EXPERT_CACHE_MB="${GGML_VK_EXPERT_CACHE_MB:-960}"
export LLAMA_GRAPH_CHUNK="${LLAMA_GRAPH_CHUNK:-256}"
export GGML_VK_FA_SPARSE_DEQUANT_KV="${GGML_VK_FA_SPARSE_DEQUANT_KV:-0}"
export radv_enable_transfer_queue="${radv_enable_transfer_queue:-true}"
case "${SPEC:-ngram}" in
    0) spec=() ;;
    ngram) spec=(--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 56) ;;
    *) echo "SPEC must be 0 or ngram" >&2; exit 1 ;;
esac
exec ./build-vulkan/bin/llama-server \
    -m "$MODEL" --mmproj "$MMPROJ" \
    --alias qwen4-35b-a3b \
    -dev Vulkan0 -fa on -c "${CTX:-196608}" -ctk q8_0 -ctv q8_0 -np 1 --jinja \
    -ub "$UB" -b "$UB" --load-mode none --lazy-mode on \
    --fit off -ngl 99 --moe-cache-mib 0 -ot "blk\.(${EXPERT_LAYERS})\.ffn_(gate|up|down)_exps\.weight=Vulkan0_System" \
    --cache-ram 0 --ctx-checkpoints 8 \
    --port "${PORT:-8080}" "${spec[@]}" "$@"
