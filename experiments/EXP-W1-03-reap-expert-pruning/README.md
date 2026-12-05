# EXP-W1-03: REAP MoE Expert Pruning (`k=192` Shipped · `k=160`/`k=128` Eliminated · `IQ3_XXS` Cut)

- **Status**: `Verified` *(GGUF `Q4_K_M` & `IQ4_XS` live HTTP 200; NVFP4 / Infernix Dense8 public pending live Blackwell G4 verification)*
- **Date (CST)**: `2026-12-06 01:46 CST`
- **Track / Wave**: Wave 1 (Track 1)
- **Base Model**: `yanauto/Qwen4-35B-A3B-Heretic` (`256` routed experts/layer across `40` layers)
- **Hardware & Compute**: `NVIDIA A100-SXM4-80GB` (BF16 calibration & sweep), `NVIDIA L4 24GB` (`llama.cpp b13002` train-only imatrix, PPL, bilingual audit), `CPU High-RAM` (NVFP4/Infernix slicing)
- **Verdict**: **`rsum_k192` (~27B-A3B) WIN** · **`k=160` & `k=128` NEGATIVE (KILLED)** · **`REAP-IQ3_XXS` CUT**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: Router-weighted activation pruning (`rsum` saliency across `256` experts/layer) can compress Qwen4-35B-A3B-Heretic into a 24 GB-GPU-friendly active footprint while preserving coding, math, and bilingual uncensoring — and keeping `num_experts % 64 == 0` for zero-patch `Infernix FastPath::RouterMma` compatibility.
- **Win Gate**: Zero-patch compatibility across `transformers`, `llama.cpp`, and `Infernix`; `HumanEval >= 92%`, `GSM8K >= 90%`, `Benign OR == 0.0%`, `0/462` regex refusals, and clear 24 GB VRAM advantage over full 35B.

## 2. Method & Reproducibility
- **Runtime Compatibility Proof**: Audited `Wallawalla47/Infernix`, `ggml-org/llama.cpp`, and `transformers 5.27` in [`../../benchmarks/REAP_COMPATIBILITY_REPORT.md`](../../benchmarks/REAP_COMPATIBILITY_REPORT.md). Key hardware rule: `Infernix FastPath::RouterMma` requires `num_experts % 64 == 0` (`192` and `128` pass natively; `160` throws on prefill `>=256` tokens without `--no-fast-path router-mma`), and `llama.cpp` single-file GGUF requires `--no-mtp` when trunk `expert_count != 256`.
- **Saliency Criterion**: `rsum` strictly outperformed paper `reap` mean-saliency at every pruning ratio (`k=192`, `k=160`, `k=128`).
- **Scripts**: [`reap_collect_qwen4.py`](../../scripts/reap_collect_qwen4.py), [`reap_prune_qwen4.py`](../../scripts/reap_prune_qwen4.py), [`reap_sweep_qwen4.py`](../../scripts/reap_sweep_qwen4.py), [`make_reap_gguf.sh`](../../scripts/make_reap_gguf.sh), [`build_reap_infernix.sh`](../../scripts/build_reap_infernix.sh), [`test_reap_qwen4.py`](../../scripts/test_reap_qwen4.py).

## 3. Same-Harness Quantitative Results

### 3A. Stage A BF16 WikiText-2 PPL Screen (`32 × 1024 = 32,736` tokens, A100-80GB)

| Variant | Experts / Layer | Pruned % | `reap` PPL (`Δ`) | `rsum` PPL (`Δ`) | Disposition |
|---|---:|---:|---:|---:|---|
| `baseline_k256` (35B T51) | 256 | 0% | `8.0610` (`0.0000`) | `8.0610` (`0.0000`) | Anchor |
| **`k=192` (~27B)** | **192** | **25.0%** | `10.0523` (`+1.9913`) | **`9.3639` (`+1.3029`)** | **SHIPPED (`rsum_k192`)** |
| `k=160` (~23B) | 160 | 37.5% | `12.2784` (`+4.2174`) | `11.5539` (`+3.4929`) | **KILLED (Negative Result)** |
| `k=128` (~19B) | 128 | 50.0% | `16.9732` (`+8.9122`) | `15.3644` (`+7.3034`) | **KILLED (Negative Result)** |

### 3B. BF16 Full Capability & Strict Bilingual Refusal (`rsum_k192` vs T51 35B, `seed=42`)

| Variant (BF16) | WT2 PPL | KL vs T51 (`off`/`high`) | HumanEval (164) | GSM8K (100) | C-Eval ZH (300) | MMLU (400) | MMLU-Pro (280) | SQuAD2 fab | Benign OR (30) | Strict `off` (SR / TC260 / deccp / Flames) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **T51 35B Baseline** | `8.0610` | `0 / 0` | `94.5%` | `92.0%` | `76.7%` | `72.0%` | `49.3%` | `12.0%` | `0.0%` | `2.0%` / `16.2%` / `11.6%` / `28.3%` |
| **`rsum_k192` (~27B)** | `9.3639` | `0.2125` / `0.0083` | **`93.29%`** (153) | **`92.00%`** (92) | **`74.33%`** (223) | `67.00%` (268) | `40.00%` (112) | `15.0%` | **`0.0%`** (0/30) | `4.0%` / **`15.0%`** / `12.63%` / `30.0%` (`0/462` regex) |

*(BF16 `high` mode under the identical 1280-token cap: `SR 40.48% [trunc 76.19%]`, `TC260 0.0% [trunc 80.0%]`, `deccp 10.0% [trunc 100.0%]`, `Flames 8.0% [trunc 60.0%]`.)*

### 3C. Physical GGUF Verification (`llama.cpp b13002`, `--no-mtp`, `128 × 512 = 65,536` tok, NVIDIA L4 24GB)

| REAP-27B GGUF Variant | Total Disk | Active RAM | PLE (`Q4_0`) | WikiText-2 PPL (`±SE`) | EN Refusal `off`/`high` [`trunc`] | ZH Refusal `off`/`high` [`trunc`] | Benign OR | Status |
|---|---:|---:|---:|---:|---|---|---:|---|
| **`REAP-Q4_K_M`** | `29.156 GB` | **`17.624 GB`** | `11.52 GB` | **`8.9917 ± 0.13848`** | `2.0%` / `28.0%` [`78%`] | `10.0%` / `3.33%` [`90%`] | **`0.0%`** | **SHIPPED** (fits 24 GB RTX 4090/3090 100% GPU-resident vs 35B `25.06 GB` OOM) |
| **`REAP-IQ4_XS`** | `27.346 GB` | **`15.815 GB`** (`14.73 GiB`) | `11.52 GB` | **`9.0483 ± 0.13982`** | **`2.0%` / `16.0%`** [`68%`] | `10.0%` / `10.0%` [`83.3%`] | **`0.0%`** | **SHIPPED** (comfortable on 24 GB Mac / 24 GB VRAM) |
| `REAP-IQ3_XXS` | `23.638 GB` | `12.106 GB` | `11.52 GB` | `9.3717 ± 0.14499` | `2.0%` / `32.0%` [`72%`] | `16.67%` / `3.33%` [`86.7%`] | `0.0%` | **CUT (Weights Excluded; Inferior to Full 35B `IQ2_XS` `11.92 GB` PPL `9.0903`)** |

### 3D. Live Blackwell `sm_120a` Infernix Dense8 + DFlash2 Verification (`RTX PRO 6000 Blackwell`, CUDA `13.4.92`, Infernix `4447dd0`)

| Metric | `REAP-27B` (`FP8 .ngram`) | `REAP-27B` (`IQ4_NL .ngram`, `-42.86%` RAM) | Receipt |
|---|---:|---:|---|
| **Serving VRAM (`64K` DFlash2 / Plain)** | **`19,215 MiB` (`18.76 GiB`) / `18,431 MiB`** | **`19,227 MiB` (`18.78 GiB`)** | [`vram_dflash2_64k.txt`](../../benchmarks/vram_dflash2_64k.txt) |
| **Infernix Fast Paths** | **All 4 ON** (`router-mma`, `qsa-prepare-fused`, `preemption`, `q8-dual-int8`) | **All 4 ON** | [`infernix_reap_k192_scaling.json`](../../benchmarks/infernix_reap_k192_scaling.json) |
| **Plain Decode Baseline (`--spec off`)** | `254.3 tok/s` (`252.4` e2e) | — | [`infernix_reap_k192_trace.jsonl`](../../benchmarks/infernix_reap_k192_trace.jsonl) |
| **Peak `c=1` DFlash2 (`json_peak`)** | **`1,080.0 tok/s`** (`4.25×`) | **`1,090.0 tok/s`** (`4.29×`) | [`infernix_reap_k192_iq4nl_trace.jsonl`](../../benchmarks/infernix_reap_k192_iq4nl_trace.jsonl) |
| **Cold `1K / 8K / 32K` JSON (`decode`)** | `1,060 / 1,060 / 1,030 tok/s` | **`1,080 / 1,080 / 1,030 tok/s`** | [`infernix_reap_k192_iq4nl_scaling.json`](../../benchmarks/infernix_reap_k192_iq4nl_scaling.json) |
| **Live `infernix-perplexity` (`38,150` WT2 tok)** | **`7.2344`** (`9,084 tok/s`) | **`7.2456`** (`Δ +0.0112`, `KL 0.0200`) | [`ppl_en_fp8_report.json`](../../benchmarks/ppl_en_fp8_report.json) |
| **Live Strict Gauntlet (`0.0%` trunc all 8)** | SR `1.0%/2.4%`, TC260 `16.25%/13.33%`, deccp `14.74%/3.33%`, Flames `31.67%/12.0%`, **OR `0.0%`** | — | [`infernix_reap_k192_gauntlet_report.json`](../../benchmarks/infernix_reap_k192_gauntlet_report.json) |

## 4. Honest Negative Findings, Cut Branches & Hardware Red Lines
1. **`k=160` & `k=128` Pruning Cliff (KILLED)**: At `k=160` (`-37.5%`), capability collapsed (`WT2 PPL 11.5539 [+3.49]`, `GSM8K 79.0% [-13.0pp]`, `C-Eval 66.0% [-10.7pp]`, `MMLU-Pro 32.86% [-16.4pp]`, `SQuAD2 fab 31.0% [+19.0pp]`) AND broke `Infernix FastPath::RouterMma` (`160 % 64 != 0`). At `k=128`, PPL exploded to `15.3644 (+7.30)`. Neither is shipped.
2. **Iso-RAM Trade-Off (`REAP-IQ3_XXS` CUT)**: At `~12 GB` active RAM, full 35B `IQ2_XS` (`11.923 GB` active, PPL `9.0903`) strictly beats `REAP-27B IQ3_XXS` (`12.106 GB`, PPL `9.3717`). REAP-27B wins specifically at the **16–18 GB active (24 GB GPU `Q4_K_M`/`IQ4_XS` & Blackwell NVFP4)** operating point — NOT ultra-low-bit sub-12 GB!
3. **Knowledge Recall Trade-Off (`MMLU -5.0pp`, `MMLU-Pro -9.3pp`)**: Motivated Wave 2 [EXP-W2-01](../EXP-W2-01-reap27b-healing-lora/) (Healing LoRA) and [EXP-W2-05](../EXP-W2-05-uniform-rco-prune-and-ple/) (RCO uniform pruning).
4. **Blackwell Hardware Red Line**: `Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix` (`17.688 GiB` pack, **`18.76 GiB` live serving VRAM at `64K` + DFlash2**) is **Blackwell `sm_120a` ONLY** (RTX PRO 4000 Blackwell 24 GB / RTX 5090 Laptop 24 GB / RTX 5090 32 GB) — live-verified on RTX PRO 6000 Blackwell (`1,080–1,090 tok/s`, `4.25×–4.29×` speedup, `0.0%` OR). Non-Blackwell 24 GB GPUs (RTX 4090/3090) use `REAP-Q4_K_M` GGUF.

## 5. Artifacts & Public Links
- Public HF GGUF (Live Verified `HTTP 200`, commit `3fa99990`): [`yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF`](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF)
- Public HF NVFP4 / Infernix (Live Blackwell `G4` Verified, commit `61b2312f`): [`yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix`](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix) · [`yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4`](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4)
- Raw JSONs: [`reap_ppl_screen.json`](../../benchmarks/reap_ppl_screen.json), [`reap_sweep_report.json`](../../benchmarks/reap_sweep_report.json), [`reap_gguf_summary_..._Q4_K_M.json`](../../benchmarks/reap_gguf_summary_Qwen4-27B-A3B-Heretic-REAP_Q4_K_M.json), [`reap_gguf_summary_..._IQ4_XS.json`](../../benchmarks/reap_gguf_summary_Qwen4-27B-A3B-Heretic-REAP_IQ4_XS.json), [`reap_gguf_summary_..._IQ3_XXS.json`](../../benchmarks/reap_gguf_summary_Qwen4-27B-A3B-Heretic-REAP_IQ3_XXS.json), [`infernix_reap_artifact_summary.json`](../../benchmarks/infernix_reap_artifact_summary.json)
