#!/bin/bash
# thor-fetch-gguf.sh — second serial queue: Dory2.0-4B BF16 GGUF.
#
# Why this exists: the NVFP4 safetensors (queued in thor-fetch.sh) are
# the archive copy, but the only runtime that can execute Dory2.0 today
# is llama.cpp built from PR ggml-org/llama.cpp#32766, and it eats
# GGUF. Same doctrine as the first queue: strictly serial (waits for
# the ollama pull AND for the NVFP4 queue to finish), smallest-first
# is already satisfied inside queue 1, hash-gated through the
# governor's own run_curl_job against the official HF LFS sha256.
set -u
DIR="$HOME/download-governor"
LOG="$DIR/dory-gguf-queue.log"
DEST="$HOME/models/Dory2.0-4B-GGUF"
F="NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
mkdir -p "$DEST"
exec >>"$LOG" 2>&1
echo "[$(date -Iseconds)] dory gguf queue: armed; waiting for NVFP4 queue + ollama pull"

while pgrep -f "ollama pull" >/dev/null 2>&1 || pgrep -f "queue-dory.sh" >/dev/null 2>&1; do
  sleep 60
done
echo "[$(date -Iseconds)] dory gguf queue: pipe clear; starting GGUF"

sed -n '1,/^main() {/p' "$DIR/governor.sh" | sed '$d' > "$DIR/.gov-fns2.sh"
# shellcheck disable=SC1091
source "$DIR/.gov-fns2.sh"

reg dory2-gguf-bf16 8243634912
run_curl_job dory2-gguf-bf16 \
  "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/$F" \
  "$DEST/$F" 8243634912 \
  9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17 || exit 2
echo "[$(date -Iseconds)] dory gguf queue: LANDED + HASH-VERIFIED in $DEST"
write_status "dory2-gguf DONE"
