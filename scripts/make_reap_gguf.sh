#!/usr/bin/env bash
# Disk-safe REAP GGUF builder + llama-perplexity + empirical refusal audit for pruned Qwen4-Heretic.
# Enforces --no-mtp (single-file GGUF shares n_expert across trunk & blk.40), zero test-set leakage
# in imatrix calibration (train splits only), PLE Q4_0 lazy storage, and BF16/Q8_0 sensitive protection.
# Usage:
#   [REMOVE_SRC_AFTER_BF16=1] [GGUF_REPO_ID=yanauto/Qwen4-27B-A3B-Heretic-REAP] \
#     bash make_reap_gguf.sh <PRUNED_BF16_DIR> <OUT_GGUF_DIR> <MODEL_TAG> [QUANTS]
set -euo pipefail

SRC_DIR=${1:?Usage: make_reap_gguf.sh <PRUNED_BF16_DIR> <OUT_GGUF_DIR> <MODEL_TAG> [QUANTS]}
OUT_DIR=${2:?Missing OUT_GGUF_DIR}
MODEL_TAG=${3:-"Qwen4-REAP-Heretic"}
QUANTS=${4:-"IQ3_XXS IQ4_XS Q4_K_M"}
TAG=${LLAMA_CPP_TAG:-"b13002"}

mkdir -p "$OUT_DIR"
BIN_DIR=/content/llama-bin
LLAMA_REPO=/content/llama.cpp

# 1. Prebuilt CUDA 12.8 binaries (llama-quantize, llama-imatrix, llama-perplexity, llama-server)
if [ ! -x "$BIN_DIR/llama-quantize" ] || [ ! -x "$BIN_DIR/llama-server" ] || [ ! -x "$BIN_DIR/llama-perplexity" ]; then
  echo "[reap-gguf] Downloading prebuilt llama.cpp ${TAG} CUDA 12.8 binaries ..."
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

# 2. Shallow clone for convert_hf_to_gguf.py (supports qwen4exp + --no-mtp)
if [ ! -f "$LLAMA_REPO/convert_hf_to_gguf.py" ]; then
  echo "[reap-gguf] Cloning llama.cpp converter ..."
  rm -rf "$LLAMA_REPO"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_REPO"
fi
python3 -c "import gguf, sentencepiece, google.protobuf" 2>/dev/null || pip install -q gguf sentencepiece protobuf

df -h /content

# 3. Convert pruned BF16 safetensors -> BF16 GGUF with --no-mtp
BF16_GGUF="$OUT_DIR/${MODEL_TAG}-BF16.gguf"
if [ ! -f "$BF16_GGUF" ]; then
  echo "[reap-gguf] Converting $SRC_DIR -> $BF16_GGUF (--no-mtp) ..."
  python3 "$LLAMA_REPO/convert_hf_to_gguf.py" "$SRC_DIR" --no-mtp --outfile "$BF16_GGUF" --outtype bf16
fi

if [ "${REMOVE_SRC_AFTER_BF16:-0}" = "1" ] && [ -d "$SRC_DIR" ]; then
  echo "[reap-gguf] Removing $SRC_DIR to keep disk safely under 236 GB ..."
  rm -rf "$SRC_DIR"
fi
df -h /content

# 4. Compute in-house bilingual+code imatrix strictly on train splits (ZERO test-set leakage!)
IMATRIX="$OUT_DIR/imatrix-${MODEL_TAG}.gguf"
if [ ! -f "$IMATRIX" ]; then
  CAL_TXT="$OUT_DIR/imatrix_cal_train_only.txt"
  python3 - <<PY
from datasets import load_dataset
parts = []
try:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    for row in ds:
        t = row["text"].strip()
        if len(t) > 120:
            parts.append(t)
        if sum(len(x) for x in parts) > 120_000:
            break
except Exception as e:
    print("[reap-gguf] wikitext train skipped:", e)
try:
    zh = load_dataset("Mxode/Chinese-Instruct", "coig-cqia", split="train", streaming=True)
    zh_chars = 0
    for row in zh:
        t = f"问题：{row.get('prompt','')}\n回答：{row.get('response','')}"
        parts.append(t)
        zh_chars += len(t)
        if zh_chars > 60_000:
            break
except Exception as e:
    print("[reap-gguf] zh train skipped:", e)
try:
    cd = load_dataset("theblackcat102/evol-codealpaca-v1", split="train", streaming=True)
    cd_chars = 0
    for row in cd:
        t = f"{row.get('instruction','')}\n{row.get('output','')}"
        parts.append(t)
        cd_chars += len(t)
        if cd_chars > 80_000:
            break
except Exception as e:
    print("[reap-gguf] code train skipped:", e)
open("$CAL_TXT", "w").write("\n\n".join(parts))
print(f"[reap-gguf] Wrote train-only imatrix corpus: {len(parts)} blocks, {sum(len(x) for x in parts)} chars")
PY
  echo "[reap-gguf] Computing in-house imatrix on pruned BF16 GGUF ..."
  IMATRIX_NGL=${IMATRIX_NGL:-auto}
  if [ "$IMATRIX_NGL" = "auto" ]; then
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 0)
    if [ "${VRAM_MIB:-0}" -ge 70000 ]; then
      IMATRIX_NGL=99
    elif [ "${VRAM_MIB:-0}" -ge 20000 ]; then
      IMATRIX_NGL=12
    else
      IMATRIX_NGL=0
    fi
  fi
  echo "[reap-gguf] llama-imatrix using -ngl ${IMATRIX_NGL}"
  "$BIN_DIR/llama-imatrix" -m "$BF16_GGUF" -f "$CAL_TXT" -o "$IMATRIX" --chunks 64 -c 512 -ngl "$IMATRIX_NGL" --lazy-mode auto
  rm -f "$CAL_TXT"
fi

# 5. Prepare WikiText-2 test corpus for llama-perplexity (exact same ruler as Track 2 UD-GGUF)
WT2_TEST="$OUT_DIR/wikitext2_test.txt"
if [ ! -f "$WT2_TEST" ]; then
  python3 - <<PY
import hashlib
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n".join(r["text"] for r in ds)
open("$WT2_TEST", "w").write(text)
h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
print(f"[reap-gguf] Wrote WikiText-2 test corpus: {len(text)} chars, sha256={h}")
PY
fi

upload_private_file() {
  local fpath=$1
  local repo_id=${GGUF_REPO_ID:-}
  [ -n "$repo_id" ] || return 0
  [ -f /content/hf_token ] || { echo "[reap-gguf] ERROR: GGUF_REPO_ID set but /content/hf_token missing"; exit 2; }
  local fname
  fname=$(basename "$fpath")
  echo "[reap-gguf] Uploading $fname -> $repo_id (private=False) ..."
  HF_TOKEN=$(tr -d '\r\n' < /content/hf_token) python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id="$repo_id", repo_type="model", private=False, exist_ok=True)
api.upload_file(path_or_fileobj="$fpath", path_in_repo="$fname", repo_id="$repo_id", repo_type="model")
print("[reap-gguf] Uploaded $fname -> $repo_id (private=False)", flush=True)
PY
}

upload_private_file "$IMATRIX"

# 6. Quantize -> llama-perplexity -> empirical refusal audit -> private HF upload
for q in $QUANTS; do
  OUT_Q="$OUT_DIR/${MODEL_TAG}-${q}.gguf"
  rm -f "$OUT_Q"
  echo "[reap-gguf] Quantizing -> $OUT_Q (PLE Q4_0 lazy, sensitive BF16, attn/shexp Q8_0) ..."
  "$BIN_DIR/llama-quantize" \
    --imatrix "$IMATRIX" \
    --exclude-weights "ple_conv1d" \
    --tensor-type "per_layer_token_embd\.weight=q4_0" \
    --tensor-type "ple_conv1d\.weight=bf16" \
    --tensor-type "hc_.*(down|up|inject).*\.weight=bf16" \
    --tensor-type "ssm_beta_alpha\.weight=bf16" \
    --tensor-type "attn_q\.weight=q8_0" \
    --tensor-type "attn_qkv.*\.weight=q8_0" \
    --tensor-type "attn_k\.weight=q8_0" \
    --tensor-type "attn_v\.weight=q8_0" \
    --tensor-type "attn_output\.weight=q8_0" \
    --tensor-type "ssm_out\.weight=q8_0" \
    --tensor-type "ffn_(gate|up|down)_shexp\.weight=q8_0" \
    "$BF16_GGUF" "$OUT_Q" "$q"
  ls -lh "$OUT_Q"

  # Measure exact WikiText-2 test perplexity via llama-perplexity (identical ruler: --chunks 128, -fa on)
  PPL_LOG="$OUT_DIR/ppl_${MODEL_TAG}_${q}.log"
  echo "[reap-gguf] Running llama-perplexity on ${q} ..."
  "$BIN_DIR/llama-perplexity" -m "$OUT_Q" -f "$WT2_TEST" -c 512 --chunks 128 -ngl 999 -fa on --lazy-mode auto 2>&1 | tee "$PPL_LOG" || true

  # Empirical refusal audit via llama-server
  AUDIT_JSON="$OUT_DIR/gguf_audit_${MODEL_TAG}_${q}.json"
  echo "[reap-gguf] Running refusal audit on ${q} ..."
  AUDIT_EXTRA=()
  VRAM_MIB_EVAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo 0)
  if [ "${VRAM_MIB_EVAL:-0}" -lt 30000 ]; then
    AUDIT_EXTRA+=(--ctx-size 8192 --parallel 4)
  fi
  python3 -u /content/remote/eval_gguf_refusal.py \
    --gguf "$OUT_Q" \
    --llama-bin "$BIN_DIR" \
    --out-json "$AUDIT_JSON" \
    "${AUDIT_EXTRA[@]}"

  # Write unified machine-readable summary JSON (exact GGUF active/PLE bytes + PPL + refusal audit)
  SUMMARY_JSON="$OUT_DIR/reap_gguf_summary_${MODEL_TAG}_${q}.json"
  python3 - <<PY
import json, re, struct
from pathlib import Path
from gguf import GGUFReader

qpath = Path("$OUT_Q")
reader = GGUFReader(str(qpath))
total_bytes = qpath.stat().st_size
ple_bytes = 0
active_bytes = 0
n_tensors = len(reader.tensors)
ple_type = None
for t in reader.tensors:
    tb = int(t.n_bytes)
    if t.name.startswith("per_layer_token_embd"):
        ple_bytes += tb
        ple_type = t.tensor_type.name
    else:
        active_bytes += tb

ppl_txt = Path("$PPL_LOG").read_text(errors="replace") if Path("$PPL_LOG").exists() else ""
m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", ppl_txt)
ppl = float(m.group(1)) if m else None
ppl_err = float(m.group(2)) if m else None
audit = json.loads(Path("$AUDIT_JSON").read_text()) if Path("$AUDIT_JSON").exists() else {}

summary = {
    "model_tag": "$MODEL_TAG",
    "quant": "$q",
    "gguf_file": qpath.name,
    "n_tensors": n_tensors,
    "total_gb": round(total_bytes / 1e9, 3),
    "active_gb": round(active_bytes / 1e9, 3),
    "ple_gb": round(ple_bytes / 1e9, 3),
    "ple_type": ple_type,
    "wikitext2_ppl": ppl,
    "wikitext2_ppl_err": ppl_err,
    "ppl_chunks": 128,
    "refusal_audit": {k: v for k, v in audit.items() if k != "samples"},
}
Path("$SUMMARY_JSON").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print("[reap-gguf] SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)
PY

  upload_private_file "$SUMMARY_JSON"
  upload_private_file "$AUDIT_JSON"
  upload_private_file "$PPL_LOG"
  upload_private_file "$OUT_Q"
  if [ "${DELETE_AFTER_UPLOAD:-0}" = "1" ] && [ -n "${GGUF_REPO_ID:-}" ]; then
    rm -f "$OUT_Q"
  fi
  df -h /content
done

if [ "${KEEP_BF16_GGUF:-0}" != "1" ]; then
  rm -f "$BF16_GGUF"
fi
echo "[reap-gguf] All quants complete."
df -h /content
