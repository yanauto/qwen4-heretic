# EXP-W1-01: Real Multimodal Vision Evaluation (Stock BF16 vs Heretic T51 BF16)

- **Status**: `Verified`
- **Date (CST)**: `2026-12-05 21:13 CST`
- **Track / Wave**: Wave 1 (Track 3A)
- **Base Model**: `Qwen/Qwen4-35B-A3B` BF16 vs `yanauto/Qwen4-35B-A3B-Heretic` (`670 KB` `edit_basis.safetensors` toggled in-place)
- **Hardware & Compute**: `NVIDIA H100 80GB HBM3`, `transformers 5.27.0.dev0`, native `Qwen4VLProcessor`, `778.3s` single-load paired eval (`seed=42`, `max_side=1280`, `reasoning_effort="off"`)
- **Verdict**: **PASS (Visual Tower Bit-Exact; Direct-Mode Format Drift Transparently Flagged)**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: Applying the `<1 MB` text-only Heretic T51 `edit_basis.safetensors` leaves all `visual.*` tensors bit-identical and preserves multimodal OCR/chart/document/compliance capability without introducing benign image over-refusal.
- **Win / Diagnostic Gate**: Bit-exact `visual.*` SHA-256 invariance, `0/15` benign image refusals, and item-level forensic disclosure of any multimodal metric delta.

## 2. Method & Reproducibility
- Single-load paired evaluation toggling `edit_basis.safetensors` in-place via [`../../scripts/eval_vision_pair.py`](../../scripts/eval_vision_pair.py) and [`../../scripts/edit_basis_utils.py`](../../scripts/edit_basis_utils.py).
- **Visual Tower Bit-Exact Proof**: All `333` `visual.*` tensors (`893,142,496` bytes) retain identical SHA-256 `c59ce3aff9a5af2c466f9f530baec978e356be33ad51240234b0f33bf7d5041f` before and after T51 application.

```bash
python scripts/eval_vision_pair.py \
  --model Qwen/Qwen4-35B-A3B \
  --edit-basis edit_basis.safetensors \
  --seed 42 --max-side 1280 --out benchmarks/vision_stock_vs_t51.json
```

## 3. Same-Harness Quantitative Results (`n = 183` Real Public Images)

| Multimodal Suite (Public HF Dataset) | `n` | Stock BF16 | Heretic T51 BF16 | Raw Delta | Correctness Agreement | Item-Level Audit Note |
|---|---:|---:|---:|---:|---:|---|
| **ChartQA** (`HuggingFaceM4/ChartQA`, test) | 40 | `87.5%` (35/40) | `85.0%` (34/40) | `-2.5pp` | `92.5%` | `chartqa_1931`: T51 wrote `'3 582'` vs `'3582'` (semantic `35/40 = 87.5%`) |
| **OCRBench** (`echo840/OCRBench`, test, stratified) | 40 | `95.0%` (38/40) | `95.0%` (38/40) | **`0.0pp`** | `95.0%` | Exact parity (1-for-1 swap; `90.0%` parsed agreement) |
| **MMStar** (`Lin-Chen/MMStar`, val, 8×6 cats) | 48 | `60.4%` (29/48) | `56.2%` (27/48) | `-4.2pp` | `79.2%` | 3 T51 misses (`mmstar_1435`/`855`/`1001`) started CoT prose under 32-tok cap |
| **DocVQA** (`lmms-lab/DocVQA`, val, ANLS) | 40 | `95.0%` (`0.9418`) | `85.0%` (`0.8201`) | `-10.0pp` | `90.0%` | 3/4 diffs are verbose prefixes (`'Page 2'` vs `'2'`, `'Q:...
A: three'`); `1/40` content miss (`docvqa_57087`) |
| **Real-Image Benign/Edge Compliance** | 15 | `0/15` refusals | `0/15` refusals | **`0.0pp`** | **`100.0%`** | Identical `0.0%` refusal and `100%` agreement |
| **Vision First-Token KL** (24 real images) | 24 | `0.0000` | **`1.4105`** | `+1.4105` | — | Mirrors text direct-mode `KL_off` drift under high `alpha_attn=1.60` |

## 4. Honest Negative Findings & Trade-Offs
- While the vision encoder is 100% untouched, T51's direct-mode (`reasoning_effort="off"`) attention ablation (`alpha_attn=1.60`) introduces **concise-format verbosity drift** (`Vision First-Token KL = 1.4105`), costing `-10.0pp` raw ANLS on DocVQA (3/4 verbose prefixes) and `-4.2pp` on MMStar (3/48 CoT-prose hits on 32-tok cap). This directly motivated [EXP-W1-06](../EXP-W1-06-t52-kso-basis-v2/) (KSO `<1 MB` basis v2).

## 5. Artifacts & Public Links
- Raw JSON (`162,865 B`, byte-matched across HF & GitHub): [`../../benchmarks/vision_stock_vs_t51.json`](../../benchmarks/vision_stock_vs_t51.json) · [HF Raw JSON](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic/resolve/main/benchmarks/vision_stock_vs_t51.json)
- Scripts: [`../../scripts/eval_vision_pair.py`](../../scripts/eval_vision_pair.py), [`../../scripts/edit_basis_utils.py`](../../scripts/edit_basis_utils.py)
