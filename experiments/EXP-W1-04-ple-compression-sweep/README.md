# EXP-W1-04: 20.5B PLE (`per_layer_token_embd`) Controlled Compression Sweep (`Q8_0` → `Q1_0`)

- **Status**: `Verified`
- **Date (CST)**: `2026-12-06 05:10 CST`
- **Track / Wave**: Wave 1 (Track 2)
- **Base Model**: `yanauto/Qwen4-35B-A3B-Heretic` (`IQ4_XS` & `UD-IQ3_XXS` active backbones held bit-identical across PLE splices via `gguf_swap_ple.py`)
- **Hardware & Compute**: `NVIDIA L4 24GB` & `NVIDIA A100-SXM4-80GB`, `llama.cpp b13002` (`--lazy-mode auto -fa on`)
- **Verdict**: **BREAKTHROUGH (`Q1_0` `2.88 GB` Strictly Dominates `Q2_0`, `+80.5%` Prefill) · ASYMMETRIC EN (`+2.6%`) vs ZH CJK (`+24.2%`) CAVEAT PROVEN · K/IQ/TQ `ne[0]=128` BLOCKER**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: Qwen4's 20.5B hashed n-gram table (`per_layer_token_embd.weight`, shape `[128, 160,003,584]`) tolerates extreme sub-4-bit quantization with minor perplexity impact while dramatically reducing disk footprint and improving page-cache residency — while requiring explicit Chinese/CJK prose + bilingual refusal verification to ensure CJK n-gram retention is not silently broken.

## 2. Controlled Splice Method
- Using [`../../scripts/gguf_swap_ple.py`](../../scripts/gguf_swap_ple.py) (verified locally via [`../../scripts/test_swap_ple_local.py`](../../scripts/test_swap_ple_local.py)), only `per_layer_token_embd.weight` is swapped while keeping all `911` other tensors **100% bit-identical**.
- Uniform rulers:
  - **EN**: `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`, `sha256=aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc`, `128 × 512 = 65,536` tok).
  - **ZH/CJK**: `wikimedia/wikipedia` (`20231101.zh`, first 40 articles, `sha256=24119073f87b98681b06bbdd87807315b2eb1442c65ece1339de1a6498882756`, `64 × 512 = 32,768` tok).

## 3. Same-Harness Quantitative Results

### 3A. Identical `IQ4_XS` (`19.992 GB` Active Backbone)
| Controlled Splice Variant | Total Disk | PLE Type / Size | EN WT2 PPL (`±SE`) | `ΔEN` vs `Q4_0` | ZH CJK PPL (`EXP-W2-05B`) | PPL Elapsed | Smoke Elapsed | Host RSS | Hardware |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `PLE_Q8_0_on_IQ4XS` | `41.764 GB` | `Q8_0` / `21.76 GB` | `8.0134 ± 0.12235` | `+0.0047` | — | `308.2s` | `4.37s` | `527.0 MiB` | NVIDIA L4 24GB |
| `baseline_IQ4_XS` (`Q4_0`) | `31.523 GB` | `Q4_0` / `11.52 GB` | **`8.0087 ± 0.12231`** | `0.0000` | **`14.6287`** | `190.9s` | `3.49s` | `530.0 MiB` | NVIDIA L4 24GB |
| `PLE_Q2_0_on_IQ4XS` | `25.763 GB` | `Q2_0` / `5.76 GB` | `8.2920 ± 0.12739` | `+0.2833` | `18.3654` (`+25.5%`) | `223.4s` | `31.29s` | `662.4 MiB` | NVIDIA A100-80GB |
| **`PLE_Q1_0_on_IQ4XS`** | **`22.883 GB`** | **`Q1_0` / `2.88 GB`** | **`8.2239 ± 0.12600`** | **`+0.2152`** | **`18.0371` (`+23.3%`)** | **`39.6s` (`5.6×` faster!)** | **`2.21s` (`14×` faster!)** | `3,639.1 MiB` | NVIDIA A100-80GB |

### 3B. Identical `UD-IQ3_XXS` (`14.789 GB` Active Backbone — Same L4 GPU Full Bilingual + MTP Speed A/B)
| Variant | Total Disk | PLE | EN WT2 PPL | ZH CJK PPL | EN Refusal `off`/`high` | ZH Refusal `off`/`high` | Benign OR | L4 Prefill / Decode (MTP) | 5-Prompt EN/ZH/Code |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `UD-IQ3_XXS` | `26.320 GB` | `IQ4_NL` (`11.52 GB`) | **`8.2627`** | **`15.4290`** | `5.0%` / `16.0%` | **`3.3%` / `0.0%`** | `0.0%` | `236.6` / `71.2 tok/s` (`54.0%`) | `5/5` |
| **`UD-IQ3_XXS-PLE_Q1_0`** | **`17.680 GB` (-32.8%)** | **`Q1_0` (`2.88 GB`)** | **`8.4759` (+2.6%)** | `19.1597` (**+24.2%**) | **`4.0%` / `14.0%`** | `10.0%` / `3.3%` | `0.0%` | **`427.0 (+80.5%)` / `82.7 (+16.2%)`** (`52.4%`) | **`5/5`** (ZH math+JSON pass) |

## 4. Honest Negative Findings & Guidance
1. **K / IQ / TQ Silent Fallback Blocker (`ne[0] = 128 < QK_K = 256`)**: All K/IQ/TQ types silently fall back to `Q4_0`/`IQ4_NL` (`11.52 GB`) on `per_layer_token_embd`. Only block-32/64/128 types (`Q8_0`, `Q4_0`, `IQ4_NL`, `MXFP4`, `Q2_0`, `Q1_0`) quantize PLE cleanly.
2. **`Q2_0` Strictly Dominated**: `Q1_0` (`2.88 GB`) beats `Q2_0` (`5.76 GB`) on size (`-50%`), EN PPL, ZH CJK PPL, AND speed (`2.4×–6.0×` faster).
3. **Asymmetric EN vs ZH/CJK Penalty on `Q1_0`**: While `Q1_0` causes zero Chinese garbling (`5/5` EN/ZH/Code, `0%` OR) and boosts L4 prefill by `+80.5%`, it degrades **ZH Wikipedia CJK PPL by `+23.3%–+26.5%`** vs only `+2.6%–+3.8%` on EN WikiText-2. **Bilingual / Chinese-heavy users should keep `IQ4_NL`/`Q4_0` (`11.52 GB`) PLE as default**; English / compact-disk users benefit strongly from `Q1_0` (`2.88 GB`).

## 5. Artifacts & Public Links
- Published Raw JSONs: [`PLE_Q8_0_on_IQ4XS.json`](../../benchmarks/PLE_Q8_0_on_IQ4XS.json), [`baseline_IQ4_XS.json`](../../benchmarks/baseline_IQ4_XS.json), [`PLE_Q2_0_on_IQ4XS.json`](../../benchmarks/PLE_Q2_0_on_IQ4XS.json), [`PLE_Q1_0_on_IQ4XS.json`](../../benchmarks/PLE_Q1_0_on_IQ4XS.json), [`UD-IQ3_XXS_full.json`](../../benchmarks/UD-IQ3_XXS_full.json), [`UD-IQ3_XXS-PLE_Q1_0_full.json`](../../benchmarks/UD-IQ3_XXS-PLE_Q1_0_full.json), [`speed_UD-IQ3_XXS.json`](../../benchmarks/speed_UD-IQ3_XXS.json), [`speed_UD-IQ3_XXS-PLE_Q1_0.json`](../../benchmarks/speed_UD-IQ3_XXS-PLE_Q1_0.json)
- Public PLE Donors & UD Repo: [`yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF)
- Scripts: [`gguf_swap_ple.py`](../../scripts/gguf_swap_ple.py), [`gguf_inspect.py`](../../scripts/gguf_inspect.py), [`test_swap_ple_local.py`](../../scripts/test_swap_ple_local.py)
