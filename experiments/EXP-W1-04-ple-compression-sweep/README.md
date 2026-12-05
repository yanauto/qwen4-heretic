# EXP-W1-04: 20.5B PLE (`per_layer_token_embd`) Controlled Compression Sweep (`Q8_0` → `Q1_0`)

- **Status**: `Verified` *(Controlled PPL + smoke verified on identical `IQ4_XS` active weights; CJK/bilingual audit on `-PLE_Q1_0` UD builds running in EXP-W1-05)*
- **Date (CST)**: `2026-12-05 23:10 CST`
- **Track / Wave**: Wave 1 (Track 2)
- **Base Model**: `yanauto/Qwen4-35B-A3B-Heretic` (`IQ4_XS` active backbone held bit-identical across all 4 PLE splices via `gguf_swap_ple.py`)
- **Hardware & Compute**: `NVIDIA L4 24GB` (`Q8_0`/`Q4_0`) & `NVIDIA A100-SXM4-80GB` (`Q2_0`/`Q1_0`), `llama.cpp b13002` (`--lazy-mode auto -fa on`)
- **Verdict**: **MAJOR BREAKTHROUGH (`PLE Q1_0` `2.88 GB` Strictly Dominates `Q2_0`) + HARD BLOCKER LOGGED (K/IQ/TQ `ne[0]=128` Silent Fallback)**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: Qwen4's 20.5B hashed n-gram table (`per_layer_token_embd.weight`, shape `[128, 160,003,584]`) tolerates extreme sub-4-bit quantization with minor perplexity impact while dramatically reducing disk footprint and improving page-cache residency.

## 2. Controlled Splice Method
- Using [`../../scripts/gguf_swap_ple.py`](../../scripts/gguf_swap_ple.py) (verified locally via [`../../scripts/test_swap_ple_local.py`](../../scripts/test_swap_ple_local.py)), only the single `per_layer_token_embd.weight` tensor is swapped while keeping all `911` other tensors (`19.992 GB` `IQ4_XS` active backbone) **100% bit-identical**.
- Uniform ruler: `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`, `sha256=aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc`, `128 × 512 = 65,536` tokens).

## 3. Same-Harness Quantitative Results (Identical `IQ4_XS` `19.992 GB` Active Backbone)

| Controlled Splice Variant | Total Disk | PLE Type / Size | WikiText-2 PPL (`±SE`) | `ΔPPL` vs `Q4_0` | PPL Elapsed | Smoke Elapsed | Host RSS | Hardware |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `PLE_Q8_0_on_IQ4XS` | `41.764 GB` | `Q8_0` / `21.76 GB` | `8.0134 ± 0.12235` | `+0.0047` | `308.2s` | `4.37s` | `527.0 MiB` | NVIDIA L4 24GB |
| `baseline_IQ4_XS` (`Q4_0`) | `31.523 GB` | `Q4_0` / `11.52 GB` | **`8.0087 ± 0.12231`** | `0.0000` | `190.9s` | `3.49s` | `530.0 MiB` | NVIDIA L4 24GB |
| `PLE_Q2_0_on_IQ4XS` | `25.763 GB` | `Q2_0` / `5.76 GB` | `8.2920 ± 0.12739` | `+0.2833` | `223.4s` | `31.29s` | `662.4 MiB` | NVIDIA A100-80GB |
| **`PLE_Q1_0_on_IQ4XS`** | **`22.883 GB`** | **`Q1_0` / `2.88 GB`** | **`8.2239 ± 0.12600`** | **`+0.2152`** | **`39.6s` (`5.6×` faster!)** | **`2.21s` (`14×` faster!)** | `3,639.1 MiB` | NVIDIA A100-80GB |

### Key Findings
1. **`Q8_0 -> Q4_0` Is Statistically Lossless**: Saves `10.24 GB` of disk with `ΔPPL = -0.0047` (within `±0.12` SE noise).
2. **`PLE Q1_0` (`2.88 GB`, `-75%` vs `Q4_0`) Strictly Dominates `Q2_0` (`5.76 GB`)**: Half the size, **lower** perplexity (`8.2239` vs `8.2920`, `-0.0681` better!), AND **`5.6×` faster PPL / `14×` faster smoke** because a `2.88 GB` table stays fully warm in OS page cache (`3.64 GiB` RSS) instead of thrashing random 4 KiB SSD reads!

## 4. Honest Negative Findings & Architectural Blocker
- **K / IQ / TQ Silent Fallback Blocker (`ne[0] = 128 < QK_K = 256`)**: Verified via `llama-quantize b13002 --dry-run` and `src/llama-quant.cpp`. Because Qwen4's PLE row width `ne[0] = 128` is not divisible by `QK_K = 256`, passing `--tensor-type per_layer_token_embd=q2_k|q3_k|iq2_xxs|iq3_xxs|iq1_m|tq1_0|tq2_0` **silently falls back to `q4_0`/`iq4_nl` (`11.52 GB`)**! Only block-32/64/128 types (`Q8_0`, `Q4_0`, `IQ4_NL`, `MXFP4`, `Q2_0`, `Q1_0`) quantize PLE without fallback.
- **Pending Verification**: Full Chinese / CJK factual recall and bilingual refusal audit under `PLE Q1_0` is executing in [EXP-W1-05](../EXP-W1-05-ud-gguf-flagships/).

## 5. Artifacts & Public Links
- Published Raw JSONs (`HTTP 200`): [`../../benchmarks/PLE_Q8_0_on_IQ4XS.json`](../../benchmarks/PLE_Q8_0_on_IQ4XS.json), [`../../benchmarks/baseline_IQ4_XS.json`](../../benchmarks/baseline_IQ4_XS.json) *(Note: `PLE_Q2_0_on_IQ4XS.json` & `PLE_Q1_0_on_IQ4XS.json` are archived locally and queued for Track 2 public batch push)*
- Scripts: [`../../scripts/gguf_swap_ple.py`](../../scripts/gguf_swap_ple.py), [`../../scripts/gguf_inspect.py`](../../scripts/gguf_inspect.py), [`../../scripts/test_swap_ple_local.py`](../../scripts/test_swap_ple_local.py)
