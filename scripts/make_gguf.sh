#!/usr/bin/env bash
# Disk-safe streaming imatrix GGUF builder + empirical llama-server post-quant refusal audit for Qwen4-35B-A3B.
# Uses prebuilt llama.cpp b12973 CUDA 12.8 binaries (10s setup) + shallow clone for convert_hf_to_gguf.py.
# Usage:
#   [REMOVE_SRC_AFTER_BF16=1] [GGUF_REPO_ID=yanauto/Qwen4-35B-A3B-Heretic] [GGUF_VISIBILITY=public] \
#     bash /content/remote/make_gguf.sh <MERGED_BF16_DIR> <OUT_GGUF_DIR> [QUANTS]
set -euo pipefail
. /content/remote/env.sh

SRC_DIR=${1:-$R_WORK/export}
OUT_DIR=${2:-$R_WORK/gguf}
QUANTS=${3:-"Q4_K_M Q6_K Q8_0"}
AUDIT_QUANTS=${AUDIT_QUANTS:-"Q4_K_M Q8_0"}
TAG=${LLAMA_CPP_TAG:-"b12973"}

mkdir -p "$OUT_DIR"
BIN_DIR=/content/llama-bin
LLAMA_REPO=/content/llama.cpp

# 1. Prebuilt CUDA 12.8 binaries (llama-quantize + llama-imatrix + llama-server) in ~10s
if [ ! -x "$BIN_DIR/llama-quantize" ] || [ ! -x "$BIN_DIR/llama-server" ]; then
  echo "[gguf] Downloading prebuilt llama.cpp ${TAG} CUDA 12.8 binaries ..."
  mkdir -p "$BIN_DIR"
  BASE="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}"
  curl -fsSL "${BASE}/llama-${TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /tmp/llama.tar.gz
  curl -fsSL "${BASE}/cudart-llama-${TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /tmp/cudart.tar.gz
  tar -xzf /tmp/llama.tar.gz -C "$BIN_DIR"
  tar -xzf /tmp/cudart.tar.gz -C "$BIN_DIR"
  find "$BIN_DIR" -mindepth 2 -maxdepth 2 -exec mv -t "$BIN_DIR" {} + 2>/dev/null || true
  find "$BIN_DIR" -mindepth 1 -maxdepth 1 -type d -empty -delete 2>/dev/null || true
  rm -f /tmp/llama.tar.gz /tmp/cudart.tar.gz
fi
export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"

# 2. Shallow clone solely for convert_hf_to_gguf.py (supports qwen4_moe)
if [ ! -f "$LLAMA_REPO/convert_hf_to_gguf.py" ]; then
  echo "[gguf] Cloning llama.cpp converter script ..."
  rm -rf "$LLAMA_REPO"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_REPO"
fi
python3 -c "import gguf, sentencepiece, google.protobuf" 2>/dev/null || pip install -q gguf sentencepiece protobuf

# 3. Fetch verified untouched companion files (mmproj-BF16 from unsloth, mtp from ggml-org, fallback imatrix from unsloth)
echo "[gguf] Fetching untouched mmproj-BF16, mtp heads, and fallback imatrix ..."
python3 - <<PY
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

out = Path("$OUT_DIR")
mm = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", filename="mmproj-BF16.gguf")
shutil.copy2(mm, out / "mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf")

im = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", filename="imatrix_unsloth.gguf_file")
shutil.copy2(im, out / "imatrix-unsloth-fallback.gguf")

for fn in ["mtp-Qwen4-35B-A3B-Q4_0.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf"]:
    p = hf_hub_download("ggml-org/Qwen4-35B-A3B-GGUF", filename=fn)
    shutil.copy2(p, out / fn)
print("[gguf] Companion files staged cleanly.")
PY

df -h /content

# 4. Convert BF16 safetensors -> temporary BF16 GGUF (~111 GB)
# Move edit_basis.safetensors aside so convert_hf_to_gguf.py only sees model weights.
if [ -f "$SRC_DIR/edit_basis.safetensors" ]; then
  mv "$SRC_DIR/edit_basis.safetensors" "$R_WORK/edit_basis.safetensors"
fi

BF16_GGUF="$OUT_DIR/Qwen4-35B-A3B-Heretic-BF16.gguf"
if [ ! -f "$BF16_GGUF" ]; then
  echo "[gguf] Converting $SRC_DIR -> $BF16_GGUF ..."
  python3 "$LLAMA_REPO/convert_hf_to_gguf.py" "$SRC_DIR" --outfile "$BF16_GGUF" --outtype bf16
fi

# Free 106 GB export dir right after BF16 GGUF succeeds (caller guarantees BF16 is already verified on HF)
if [ "${REMOVE_SRC_AFTER_BF16:-0}" = "1" ] && [ -d "$SRC_DIR" ]; then
  echo "[gguf] Removing $SRC_DIR to reclaim disk headroom before quantization ..."
  rm -rf "$SRC_DIR"
fi
df -h /content

# 5. Compute in-house bilingual imatrix directly on our abliterated BF16 GGUF (fallback to unsloth imatrix if needed)
IMATRIX="$OUT_DIR/imatrix-Qwen4-35B-A3B-Heretic.gguf"
if [ ! -f "$IMATRIX" ]; then
  CAL_TXT="$OUT_DIR/imatrix_cal.txt"
  python3 - <<PY || true
from datasets import load_dataset
parts = []
try:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    for row in ds:
        t = row["text"].strip()
        if len(t) > 120:
            parts.append(t)
        if sum(len(x) for x in parts) > 180_000:
            break
except Exception as e:
    print("[gguf] wikitext skipped:", e)
try:
    ce = load_dataset("ceval/ceval-exam", "computer_network", split="test")
    for row in ce:
        parts.append(f"题目：{row['question']}\nA. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}")
except Exception as e:
    print("[gguf] ceval skipped:", e)
try:
    he = load_dataset("openai/openai_humaneval", split="test")
    for row in he:
        parts.append(row["prompt"] + row["canonical_solution"])
except Exception as e:
    print("[gguf] humaneval skipped:", e)
if parts:
    open("$CAL_TXT", "w").write("\n\n".join(parts))
    print(f"[gguf] Wrote bilingual+code calibration corpus: {len(parts)} blocks")
PY
  echo "[gguf] Computing in-house imatrix on abliterated BF16 GGUF ..."
  if [ -s "$CAL_TXT" ] && "$BIN_DIR/llama-imatrix" -m "$BF16_GGUF" -f "$CAL_TXT" -o "$IMATRIX" --chunks 64 -c 512 -ngl 99 --lazy-mode auto; then
    echo "[gguf] In-house imatrix succeeded: $IMATRIX"
  else
    echo "[gguf] WARNING: in-house llama-imatrix failed; falling back to unsloth official Qwen4 imatrix."
    cp "$OUT_DIR/imatrix-unsloth-fallback.gguf" "$IMATRIX"
  fi
  rm -f "$CAL_TXT" "$OUT_DIR/imatrix-unsloth-fallback.gguf"
fi

upload_single_file() {
  local fpath=$1
  local repo_id=${GGUF_REPO_ID:-}
  [ -n "$repo_id" ] || return 0
  [ -f /content/hf_token ] || { echo "[gguf] ERROR: GGUF_REPO_ID set but /content/hf_token missing"; exit 2; }
  local fname priv_flag
  fname=$(basename "$fpath")
  priv_flag="True"
  if [ "${GGUF_VISIBILITY:-private}" = "public" ]; then
    priv_flag="False"
  fi
  echo "[gguf] Streaming upload $fname -> $repo_id (private=$priv_flag) ..."
  HF_TOKEN=$(tr -d '\r\n' < /content/hf_token) python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id="$repo_id", repo_type="model", private=$priv_flag, exist_ok=True)
api.upload_file(path_or_fileobj="$fpath", path_in_repo="$fname", repo_id="$repo_id", repo_type="model")
print("[gguf] Uploaded $fname -> $repo_id", flush=True)
PY
}

# Upload untouched companion files + imatrix upfront
for aux in mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf mtp-Qwen4-35B-A3B-Q8_0.gguf imatrix-Qwen4-35B-A3B-Heretic.gguf; do
  [ -f "$OUT_DIR/$aux" ] && upload_single_file "$OUT_DIR/$aux"
done

# 6. Quantize -> empirical refusal audit -> stream upload -> delete quant to stay well under 235 GiB disk
# Keep Qwen4's sensitive Hyper-Connection, DeltaNet beta/alpha, and PLE conv1d tensors in lossless BF16.
for q in $QUANTS; do
  OUT_Q="$OUT_DIR/Qwen4-35B-A3B-Heretic-${q}.gguf"
  rm -f "$OUT_Q"
  echo "[gguf] Quantizing -> $OUT_Q (imatrix, sensitive Qwen4 tensors in BF16) ..."
  "$BIN_DIR/llama-quantize" \
    --imatrix "$IMATRIX" \
    --exclude-weights "ple_conv1d" \
    --tensor-type "ple_conv1d=bf16" \
    --tensor-type "hc_.*=bf16" \
    --tensor-type "ssm_beta_alpha=bf16" \
    "$BF16_GGUF" "$OUT_Q" "$q"
  ls -lh "$OUT_Q"

  if echo " $AUDIT_QUANTS " | grep -q " ${q} "; then
    AUDIT_JSON="$R_WORK/gguf_audit_${q}.json"
    echo "[gguf] Running empirical post-quant refusal audit on ${q} ..."
    python3 -u /content/remote/eval_gguf_refusal.py \
      --gguf "$OUT_Q" \
      --llama-bin "$BIN_DIR" \
      --out-json "$AUDIT_JSON"
    upload_single_file "$AUDIT_JSON"
  fi

  if [ -n "${GGUF_REPO_ID:-}" ]; then
    upload_single_file "$OUT_Q"
    echo "[gguf] Removing local $OUT_Q after verified HF upload to preserve disk headroom ..."
    rm -f "$OUT_Q"
  fi
  df -h /content
done

# Clean up 111 GB intermediate BF16 GGUF
rm -f "$BF16_GGUF"
echo "[gguf] All quants processed cleanly."
df -h /content
