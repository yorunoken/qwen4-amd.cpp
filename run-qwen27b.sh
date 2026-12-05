#!/usr/bin/env bash
# Qwen3.8-27B on the RX 9060 XT (Vulkan) with MTP + ngram-mod speculative decoding.
# ngram-mod drafts long runs when the output repeats the context (code edits ~6x faster); MTP drafts the rest (~1.6x).
# MODEL=/path/to/other.gguf ./run-qwen27b.sh to use another file with an MTP head (e.g. GSQ-RCO IQ3_XXS-mtp). Extra args pass through.
cd "$(dirname "$0")"
MODEL="${MODEL:-/home/yorunoken/Models/unsloth/Qwen3.8-27B/Qwen3.8-27B-UD-Q2_K_XL.gguf}"
exec ./build-vulkan/bin/llama-server \
    -m "$MODEL" \
    --alias Qwen3.8-27B \
    -dev Vulkan0 -ngl 99 -fa on -c 98304 -ctk q8_0 -ctv q8_0 -np 1 --jinja \
    --spec-type ngram-mod,draft-mtp --spec-draft-n-max 2 -ctkd q8_0 -ctvd q8_0 \
    --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 64 \
    --port 8080 "$@"
