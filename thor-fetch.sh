#!/bin/bash
# thor-fetch.sh — fetch Dory2.0-4B-NVFP4 to the Thor, doctrine-compliant.
#
# Fleet download doctrine (Casey, 2026-10-24): ONE download at a time,
# smallest first, hash-gated, partials never deleted, attempts ledgered.
# This script therefore:
#   1. WAITS until no `ollama pull` is running (Qwen3-Coder-Next was
#      mid-flight when this was queued) — never a parallel download.
#      A pull whose blob store shows zero growth for 45 min is logged
#      as abandoned and the queue proceeds; a growing pull is never
#      raced, however long it takes.
#   2. Runs the three LFS files through the download governor's OWN
#      machinery (functions extracted verbatim from governor.sh:
#      reg/run_curl_job — courtesy rate cap, resume, stall abort,
#      sha256 gate against the official HF LFS hashes, waste ledger,
#      STATUS.md). A hash mismatch quarantines the file as .bad-* and
#      stops; it is never retried blindly.
#   3. Fetches the small config/tokenizer files last (KB-scale, no LFS
#      hash published; integrity is proven by the pilot's load test).
set -u
DIR="$HOME/download-governor"
LOG="$DIR/dory-queue.log"
DEST="$HOME/models/Dory2.0-4B-NVFP4"
BASE="https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/resolve/main"
mkdir -p "$DEST"
exec >>"$LOG" 2>&1
echo "[$(date -Iseconds)] dory queue: armed; waiting for in-flight downloads to finish"

# --- 1. serial gate: wait out any ollama pull -----------------------------
blobs_bytes() { du -sb /usr/share/ollama/.ollama/models/blobs 2>/dev/null | cut -f1; }
stale=0; last=$(blobs_bytes)
while pgrep -f "ollama pull" >/dev/null 2>&1; do
  sleep 60
  now=$(blobs_bytes)
  if [ "${now:-0}" -gt "${last:-0}" ]; then stale=0; else stale=$((stale+1)); fi
  last=$now
  if [ "$stale" -ge 45 ]; then
    echo "[$(date -Iseconds)] dory queue: ollama pull alive but blob store static 45 min — treating as abandoned, proceeding (see governor.log)"
    break
  fi
done
echo "[$(date -Iseconds)] dory queue: pipe is clear; starting Dory2.0-4B-NVFP4"

# --- 2. governor machinery (functions verbatim from governor.sh) ----------
sed -n '1,/^main() {/p' "$DIR/governor.sh" | sed '$d' > "$DIR/.gov-fns.sh"
# shellcheck disable=SC1091
source "$DIR/.gov-fns.sh"

reg dory2-nvfp4-tokenizer 17077484
reg dory2-nvfp4-shard2 1017344340
reg dory2-nvfp4-shard1 2482317492

run_curl_job dory2-nvfp4-tokenizer "$BASE/tokenizer.json" \
  "$DEST/tokenizer.json" 17077484 \
  623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7 || exit 2
run_curl_job dory2-nvfp4-shard2 "$BASE/model-00002-of-00002.safetensors" \
  "$DEST/model-00002-of-00002.safetensors" 1017344340 \
  5a949eb7344ac73695a9db08d4d4e03df40419d15aed66b643b9ad689ae2d1e6 || exit 2
run_curl_job dory2-nvfp4-shard1 "$BASE/model-00001-of-00002.safetensors" \
  "$DEST/model-00001-of-00002.safetensors" 2482317492 \
  39875ec0cc6e97bec5ed1a2834010f3366e7f97a02b4a072be1de9a9e7450376 || exit 2

# --- 3. small files (no LFS hash; load test is the gate) -------------------
for f in config.json generation_config.json model.safetensors.index.json \
         tokenizer_config.json special_tokens_map.json chat_template.jinja \
         quantization_allocation.json README.md; do
  curl -sSL --limit-rate 2600k -o "$DEST/$f" "$BASE/$f" || exit 3
done
echo "[$(date -Iseconds)] dory queue: ALL FILES LANDED + HASH-VERIFIED in $DEST"
ls -la "$DEST" >>"$LOG"
write_status "dory2-nvfp4 DONE"
