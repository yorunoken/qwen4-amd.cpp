#!/usr/bin/env bash
# Qwen4-35B-A3B (unsloth UD-IQ3_S) on the RX 9060 XT (Vulkan).
# The 10.7 GiB n-gram table (per-layer embeddings, per_layer_token_embd) stays on the NVMe: --lazy-mode on reads
# its rows on demand (also without mmap).
# The routed experts of layers 8-31 (EXPERT_LAYERS) stay in pinned system RAM (Vulkan0_System). Decode reads them
# through the hot expert cache: a 2 GiB pool (GGML_VK_EXPERT_CACHE_MB) plus idle compute buffer memory keeps the hot
# experts in VRAM. Prefill copies them to VRAM on the transfer queue (radv_enable_transfer_queue), and 4096-token
# batches amortize the copies. This split fits 16 GB at 131k context: decode ~79 t/s, prefill ~2250 t/s at 16k.
# N-gram drafting speeds up edits that copy long spans of the prompt. Set SPEC=0 for plain decode.
# To turn thinking off per request: chat_template_kwargs {"enable_thinking": false}.
# MODEL=/path/to/other.gguf, CTX=N or EXPERT_LAYERS=REGEX override the defaults. Extra args pass through; an extra -ot
# does not override the expert split (the first matching pattern wins), so change EXPERT_LAYERS instead.
cd "$(dirname "$0")"
MODEL="${MODEL:-/home/yorunoken/Models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf}"
MMPROJ="${MMPROJ:-/home/yorunoken/Models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf}"
EXPERT_LAYERS="${EXPERT_LAYERS:-[89]|1[0-9]|2[0-9]|3[01]}"
export GGML_VK_EXPERT_CACHE_MB="${GGML_VK_EXPERT_CACHE_MB:-2048}"
export radv_enable_transfer_queue="${radv_enable_transfer_queue:-true}"
case "${SPEC:-ngram}" in
    0) spec=() ;;
    ngram) spec=(--spec-type ngram-mod --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 56) ;;
    *) echo "SPEC must be 0 or ngram" >&2; exit 1 ;;
esac
exec ./build-vulkan/bin/llama-server \
    -m "$MODEL" --mmproj "$MMPROJ" \
    --alias qwen4-35b-a3b \
    -dev Vulkan0 -fa on -c "${CTX:-131072}" -ctk q8_0 -ctv q8_0 -np 1 --jinja \
    -ub 4096 -b 4096 --load-mode none --lazy-mode on \
    --fit off -ngl 99 --moe-cache-mib 0 -ot "blk\.(${EXPERT_LAYERS})\.ffn_(gate|up|down)_exps\.weight=Vulkan0_System" \
    --port "${PORT:-8080}" "${spec[@]}" "$@"
