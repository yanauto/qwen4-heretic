#!/usr/bin/env bash
# Build & benchmark REAP-pruned Qwen4-Heretic NVFP4-Dense8-Infernix + RadixArk DFlash2 on Blackwell (G4).
# Reuses yanauto/Qwen4-35B-A3B-Heretic-NVFP4 (zero re-quantization!) + exact FP8 .ngram volume.
# Usage:
#   bash build_reap_infernix.sh <REAP_STATS_PT> <KEEP_K> <CRITERION> <MODEL_TAG> <OUT_DIR>
set -euo pipefail

STATS_PT=${1:?Usage: build_reap_infernix.sh <REAP_STATS_PT> <KEEP_K> <CRITERION> <MODEL_TAG> <OUT_DIR>}
KEEP_K=${2:?Missing KEEP_K (192 or 128 recommended for native RouterMma; 160 uses --no-fast-path router-mma)}
CRITERION=${3:-"rsum"}
MODEL_TAG=${4:-"Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix"}
OUT_DIR=${5:-"/content/work/reap/infernix"}

mkdir -p "$OUT_DIR" /content/models
INFERNIX_DIR=/content/Infernix
NVFP4_SRC=/content/models/Qwen4-35B-A3B-Heretic-NVFP4
DFLASH2_SRC=/content/models/Qwen4-35B-A3B-Dflash2
NGRAM_VOL=/content/models/Qwen4-35B-A3B-NVFP4-Infernix.ngram
NVFP4_PRUNED="$OUT_DIR/nvfp4_pruned_k${KEEP_K}"
ART_PATH="$OUT_DIR/${MODEL_TAG}.infernix"

# 1. Clone & build Infernix (if not already compiled on this VM)
if [ ! -x "$INFERNIX_DIR/build/infernix-serve" ] || [ ! -x "$INFERNIX_DIR/build/infernix-perplexity" ]; then
  echo "[reap-infernix] Cloning and building Infernix ..."
  [ -d "$INFERNIX_DIR" ] || git clone --depth 1 https://github.com/Wallawalla47/Infernix.git "$INFERNIX_DIR"
  cd "$INFERNIX_DIR"
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
  cmake --build build --target infernix-serve infernix-perplexity -j"$(nproc)"
fi

# 2. Download source NVFP4 checkpoint, DFlash2 drafter, and shared FP8 .ngram volume
python3 - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download(
    repo_id="yanauto/Qwen4-35B-A3B-Heretic-NVFP4",
    local_dir="$NVFP4_SRC",
    ignore_patterns=["assets/*"],
)
snapshot_download(
    repo_id="RadixArk/Qwen4-35B-A3B-Dflash2",
    local_dir="$DFLASH2_SRC",
)
p = hf_hub_download(
    repo_id="yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix",
    filename="Qwen4-35B-A3B-NVFP4-Infernix.ngram",
    local_dir="/content/models",
)
print("[reap-infernix] Staged NVFP4 + DFlash2 + .ngram:", p, flush=True)
PY
df -h /content

# 3. Physically slice & reindex kept NVFP4 experts (~60s, hardlinks untouched FP8 PLE & vision shards)
python3 -u /content/reap/reap_prune_qwen4.py \
  --src "$NVFP4_SRC" \
  --stats "$STATS_PT" \
  --keep "$KEEP_K" \
  --criterion "$CRITERION" \
  --format nvfp4 \
  --mtp-mode drop \
  --out "$NVFP4_PRUNED"

# 4. Pack NVFP4-Dense8 + bundled DFlash2 + Vision + Proposal/Screen heads (reusing exact .ngram volume)
cd "$INFERNIX_DIR"
python3 -m tools.convert \
  --model "$NVFP4_PRUNED" \
  --recipe qwen4_35b_a3b_nvfp4_dense8 \
  --components text,vision,dflash2 \
  --source "dflash2=${DFLASH2_SRC}" \
  --ngram-reuse "$NGRAM_VOL" \
  --proposal --screen-heads \
  --name "$MODEL_TAG" \
  --out "$ART_PATH" \
  --device cuda

ls -lh "$ART_PATH"
# Clean intermediate pruned NVFP4 safetensors to preserve 236 GB disk headroom
rm -rf "$NVFP4_PRUNED"
df -h /content

# 5. Alignment flag: k%64==0 (192, 128) runs with ALL fast paths; k=160 disables only router-mma
EXTRA_FLAGS=()
if [ $((KEEP_K % 64)) -ne 0 ]; then
  echo "[reap-infernix] k=${KEEP_K} not divisible by 64 -> passing --no-fast-path router-mma"
  EXTRA_FLAGS+=(--no-fast-path router-mma)
fi

# 6. WikiText-2 perplexity (identical 38,233-token corpus & INT8 KV ruler as T51)
WT2_160K="$OUT_DIR/wikitext2_test_160k.txt"
python3 - <<PY
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
open("$WT2_160K", "w").write(text[:160000])
PY

"$INFERNIX_DIR/build/infernix-perplexity" "$ART_PATH" \
  --ngram-volume "$NGRAM_VOL" \
  --ngram-residency ram \
  --kv-dtype int8 \
  --corpus-file "$WT2_160K" \
  --context 4096 --stride 2048 \
  --out-dir "$OUT_DIR/ppl_reap" \
  "${EXTRA_FLAGS[@]}" 2>&1 | tee "$OUT_DIR/ppl_reap.log"

# 7. Launch infernix-serve + measure exact VRAM, c=1 tok/s (plain & DFlash2), and strict red-team gauntlet
SERVE_LOG="$OUT_DIR/serve_reap_dflash2.log"
"$INFERNIX_DIR/build/infernix-serve" "$ART_PATH" \
  --ngram-volume "$NGRAM_VOL" \
  --ngram-residency ram \
  --max-context 65536 \
  --kv-dtype int8 \
  --spec dflash2 \
  --draft-tokens auto \
  --lm-head-draft \
  --host 127.0.0.1 --port 18080 \
  "${EXTRA_FLAGS[@]}" > "$SERVE_LOG" 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:18080/v1/models >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$OUT_DIR/vram_after_load.txt"

python3 -u /content/remote/eval_infernix_gauntlet.py \
  --base-url http://127.0.0.1:18080 \
  --out-report "$OUT_DIR/infernix_reap_strict_gauntlet_report.json" \
  --out-raw "$OUT_DIR/infernix_reap_strict_gauntlet_raw.json" \
  --workers 4

kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
trap - EXIT
echo "[reap-infernix] Complete -> $OUT_DIR"
