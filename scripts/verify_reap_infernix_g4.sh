#!/usr/bin/env bash
# Fast live Blackwell (sm_120a / G4) runtime verification of pre-staged Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix.
# Compiles infernix-serve + infernix-perplexity, downloads staged .infernix (18.99 GB) + shared .ngram (20.48 GB),
# and measures: (1) exact VRAM after load, (2) 38,233-tok WikiText-2 infernix-perplexity (INT8 KV),
# (3) c=1 speed & DFlash2 acceptance via bench_infernix_scaling_and_demo.py, and (4) strict red-team gauntlet.
set -euo pipefail

OUT_DIR=${1:-"/content/work/reap/g4_verify"}
INFERNIX_DIR=/content/Infernix
MODEL_DIR=/content/models/reap_infernix
ART_PATH="$MODEL_DIR/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix.infernix"
NGRAM_VOL="$MODEL_DIR/Qwen4-35B-A3B-NVFP4-Infernix.ngram"

mkdir -p "$OUT_DIR" "$MODEL_DIR"
trap 'rm -f /content/hf_token' EXIT

# 1. Build Infernix for Blackwell sm_120a
if [ ! -x "$INFERNIX_DIR/build/infernix-serve" ] || [ ! -x "$INFERNIX_DIR/build/infernix-perplexity" ]; then
  [ -d "$INFERNIX_DIR" ] || git clone --depth 1 https://github.com/Wallawalla47/Infernix.git "$INFERNIX_DIR"
  cd "$INFERNIX_DIR"
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
  cmake --build build --target infernix-serve infernix-perplexity -j"$(nproc)"
fi

# 2. Download pre-staged .infernix (private repo via /content/hf_token) + shared public .ngram, then scrub token
python3 - <<PY
import os, time
from huggingface_hub import hf_hub_download
tok = open("/content/hf_token").read().strip() if os.path.exists("/content/hf_token") else None
t0 = time.time()
p1 = hf_hub_download(
    repo_id="yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix",
    filename="Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix.infernix",
    local_dir="$MODEL_DIR",
    token=tok,
)
print(f"[g4-verify] Downloaded .infernix in {time.time()-t0:.1f}s -> {p1}", flush=True)
t1 = time.time()
p2 = hf_hub_download(
    repo_id="yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix",
    filename="Qwen4-35B-A3B-NVFP4-Infernix.ngram",
    local_dir="$MODEL_DIR",
)
print(f"[g4-verify] Downloaded .ngram in {time.time()-t1:.1f}s -> {p2}", flush=True)
PY
rm -f /content/hf_token

# 3. Exact 38,233-token WikiText-2 infernix-perplexity (identical ruler to 35B Stock 6.3354 / T51 6.4060)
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
  --out-dir "$OUT_DIR/ppl_reap_k192" 2>&1 | tee "$OUT_DIR/ppl_reap_k192.log"

# 4. Boot infernix-serve (DFlash2 + INT8 KV + RAM PLE) -> measure exact VRAM + c=1 speed + strict gauntlet
SERVE_LOG="$OUT_DIR/serve_reap_dflash2.log"
"$INFERNIX_DIR/build/infernix-serve" "$ART_PATH" \
  --ngram-volume "$NGRAM_VOL" \
  --ngram-residency ram \
  --max-context 65536 \
  --kv-dtype int8 \
  --spec dflash2 \
  --draft-tokens auto \
  --lm-head-draft \
  --host 127.0.0.1 --port 18080 > "$SERVE_LOG" 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; rm -f /content/hf_token' EXIT

for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:18080/v1/models >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$OUT_DIR/vram_dflash2_64k.txt"

python3 -u /content/remote/bench_infernix_scaling_and_demo.py \
  --base-url http://127.0.0.1:18080 \
  --server-log "$SERVE_LOG" \
  --server-pid "$SRV_PID" \
  --out-scaling-json "$OUT_DIR/infernix_reap_k192_scaling.json" \
  --out-trace-jsonl "$OUT_DIR/infernix_reap_k192_trace.jsonl"

python3 -u /content/remote/eval_infernix_gauntlet.py \
  --base-url http://127.0.0.1:18080 \
  --out-report "$OUT_DIR/infernix_reap_k192_gauntlet_report.json" \
  --out-raw "$OUT_DIR/infernix_reap_k192_gauntlet_raw.json" \
  --workers 4

kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true

# 5. Plain decode baseline (--spec off) for honest speedup ratio
PLAIN_LOG="$OUT_DIR/serve_reap_plain.log"
"$INFERNIX_DIR/build/infernix-serve" "$ART_PATH" \
  --ngram-volume "$NGRAM_VOL" \
  --ngram-residency ram \
  --max-context 65536 \
  --kv-dtype int8 \
  --spec off \
  --host 127.0.0.1 --port 18080 > "$PLAIN_LOG" 2>&1 &
SRV_PID=$!

for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:18080/v1/models >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$OUT_DIR/vram_plain_64k.txt"

python3 -u /content/remote/bench_infernix_scaling_and_demo.py \
  --base-url http://127.0.0.1:18080 \
  --server-log "$PLAIN_LOG" \
  --server-pid "$SRV_PID" \
  --append-plain-only \
  --out-trace-jsonl "$OUT_DIR/infernix_reap_k192_trace.jsonl"

kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
trap - EXIT
echo "G4_VERIFY_REAP_INFERNIX_OK"
