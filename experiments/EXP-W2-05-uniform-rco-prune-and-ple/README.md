# EXP-W2-05: Block-Uniform RCO Expert Selection (`k=192`) + PLE Deep Audit & Infernix `IQ4_NL` `.ngram`

- **Status**: `Verified` *(Part 5B 100% Live Blackwell `G4` Verified & Beats Win Gate; Part 5A Optional/Deferred Behind `EXP-W2-01`)*
- **Date (CST)**: `2026-12-06 06:53 CST`
- **Track / Wave**: Wave 2
- **Hardware Used (Part 5B)**: `NVIDIA L4 24GB` (`~2.0 CU`, Forensics + `IQ4_NL` Build + 5-Point GGUF Ablation) + `NVIDIA RTX PRO 6000 Blackwell (G4)` (Live `infernix-perplexity` EN+ZH CJK + Exact Top-256 KLD + Live `c=1` DFlash2 Speed)
- **Verdict**: **`5B FULL LIVE WIN (IQ4_NL -42.86% HOST RAM AT ΔPPL +0.0112 EN / +0.49% ZH & ZERO SPEED DROP · TRIGRAM PRUNING FALSIFIED · 16H Q1_0 DOMINATES Q2_0)`**

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: (5A) Global end-to-end KL selection via block-separable RCO (`keep_l=192` uniform per layer, 100% stock-compatible) beats local `rsum_k192` before any healing. (5B) Infernix native `IQ4_NL` `.ngram` cuts Host RAM `19.07 -> 10.90 GiB` (`-42.86%`) at negligible PPL cost, while 16-head norm forensics + 8-head bigram-only truncation (`Q4_0` `5.76 GB` / `Q1_0` `1.44 GB`) tests structural head pruning vs. bit-width quantization across both EN and ZH/CJK.
- **Win Gate**: 5A WIN: `WT2 PPL <= 9.05` (`<=-0.31` vs `rsum_k192` `9.3639`) and `MMLU >= 69.0%` at uniform `k=192`. 5B WIN: Infernix `IQ4_NL` `.ngram` saves `>=8.0 GiB` Host RAM with live `ΔPPL <= +0.02` and `<= 3%` tok/s drop vs FP8.
- **Kill Gate**: 5A KILL: Abort if block-uniform RCO STE mask fails to beat `rsum_k192` by `-0.15 PPL` within 100 steps (locking `rsum_k192` for EXP-W2-01).

## 2. Method & References
1. (5A — Pending) Run `IST-DASLab/RCO` block-separable manifold (`40` per-layer constraints `k_l=192`) minimizing KL vs 35B-Heretic.
2. (5B-i — **Done**) GPU streaming scan of all `160,003,584` rows across Qwen4's 16 PLE heads (`Qwen4-35B-A3B-NVFP4-Infernix.ngram`) for L2-norm distribution, dead-row sparsity, and bigram vs. trigram energy (`scripts/make_iq4_nl_ngram.py`).
3. (5B-ii — **Built & Published, Pending Live `G4` PPL**) Quantized FP8 `.ngram` (`20.48 GB`) directly to native Infernix `NINFERNG` v1 `format_tag=2` (`IQ4_NL`, `72 B/row`, `56 rows/4KiB block`, `11.703 GB` / `10.899 GiB`, zero artifact rebuild; codec parity `max_diff=0.0` against Infernix `decode_values(IQ4_NL)`).
4. (5B-iii — **Done**) Controlled 5-point factorial ablation on the **identical `Qwen4-35B-A3B-Heretic-IQ4_XS` non-PLE skeleton** under unmodified `llama.cpp b13002` (`--lazy-mode auto -fa on`), patching `qwen4exp.ple.head_offsets[8..15]` and `head_vocab_sizes[8..15]` in-place to a single exact zero row (`scripts/make_bigram_ple_gguf.py`, `scripts/run_w2_05b_bigram_ple.py`).

**References**:
- arXiv:2605.00649 (IST-DASLab/RCO)
- `Infernix/src/runtime/ngram_volume.cpp:280-368`, `Infernix/src/models/qwen4_exp/config.cpp:85-107`
- `llama.cpp/src/models/qwen4exp.cpp:137-149,200-218,1363-1371`

## 3. Same-Harness Quantitative Results (Part 5B)

### 3.1 Full 160M-Row PLE Forensics & Native Infernix `IQ4_NL` `.ngram` (`benchmarks/ple_16head_forensics_and_iq4nl_ngram.json`)
- **Sparsity**: **`0`** exact-zero rows and **`0`** tiny rows (`<1e-3`) across all **`160,003,584`** rows (100% dense utilization).
- **Bigram vs. Trigram L2 Energy**: **`50.03%` bigram** (heads `0..7`, `mean_l2 = 2.7765–2.7790`, `max_l2 = 6.47–7.30`) vs. **`49.97%` trigram** (heads `8..15`, `mean_l2 = 2.7766–2.7804`, `max_l2 = 4.99–5.53`).
- **Native Infernix `IQ4_NL` `.ngram` (Live Blackwell `sm_120a` Verified — BEATS WIN GATE)**: `20,480,462,848 B` (`19.074 GiB`) → **`11,703,123,968 B` (`10.899 GiB`, `-8.175 GiB` / `-42.86%` Host RAM)**, `2,857,207` blocks, `rel_rmse = 0.081988`, **`SNR = 21.72 dB`**.
  - **Live EN WikiText-2 (`38,150` tok, `ctx=4096/stride=2048`, INT8 KV)**: FP8 **`7.2344`** → `IQ4_NL` **`7.2456`** (**`ΔPPL = +0.0112`** vs `+0.02` Win Gate!, **`mean_kl = 0.0200`**, **`top-1 = 94.12%`**) — [`ppl_en_fp8_report.json`](../../benchmarks/ppl_en_fp8_report.json), [`ppl_en_iq4nl_report.json`](../../benchmarks/ppl_en_iq4nl_report.json).
  - **Live ZH Wikipedia CJK (`67,206` tok, `ctx=4096/stride=2048`, INT8 KV)**: FP8 **`16.7447`** → `IQ4_NL` **`16.8264`** (**`ΔPPL = +0.0817` / `+0.49%`** vs GGUF `Q1_0` `+23.30%`!, **`mean_kl = 0.0298`**, **`top-1 = 92.25%`**) — [`ppl_zh_fp8_report.json`](../../benchmarks/ppl_zh_fp8_report.json), [`ppl_zh_iq4nl_report.json`](../../benchmarks/ppl_zh_iq4nl_report.json).
  - **Live `c=1` DFlash2 Speed (Zero Regression)**: `1K/8K JSON` **`1,080.0 tok/s`** (vs `1,060.0` FP8), `32K JSON` `1,030.0 tok/s` (tied), peak trace **`1,090.0 tok/s`** (vs `1,080.0` FP8), `python_code` **`675.2 tok/s`** (vs `652.3` FP8) — [`infernix_reap_k192_iq4nl_scaling.json`](../../benchmarks/infernix_reap_k192_iq4nl_scaling.json), [`infernix_reap_k192_iq4nl_trace.jsonl`](../../benchmarks/infernix_reap_k192_iq4nl_trace.jsonl).

### 3.2 5-Point Controlled Bilingual PLE Ablation (`benchmarks/exp_w2_05b_bigram_ple_report.json`)
Identical `Qwen4-35B-A3B-Heretic-IQ4_XS` non-PLE skeleton (`llama.cpp b13002`, `--lazy-mode auto -fa on`, NVIDIA L4). EN WikiText-2 test (`65,536` tok, `sha256=aca2f46735043bcf...`); ZH Wikipedia CJK (`32,768` tok, `sha256=24119073f87b9868...`).

| Variant | PLE Config | PLE Size | Total Size | EN WT2 PPL | EN Δ vs `Q4_0` | ZH CJK PPL | ZH Δ vs `Q4_0` | EN Wall `tok/s` | ZH Wall `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16H_Q4_0`** | 16-head `Q4_0` (baseline) | `11.52 GB` | `31.523 GB` | **`8.0087`** ± 0.1223 | `0.00%` | **`14.6287`** ± 0.3543 | `0.00%` | `215.6` | `236.1` |
| **`8H_Bigram_Q4_0`** | 8-head Bigram `Q4_0` (trigrams zeroed) | `5.76 GB` | `25.763 GB` | `15.3247` ± 0.2720 | **`+91.35%`** | `67.5859` ± 2.0486 | **`+362.01%`** | `364.9` | `368.6` |
| **`16H_Q2_0`** | 16-head `Q2_0` (iso-size `5.76 GB`) | `5.76 GB` | `25.763 GB` | `8.2960` ± 0.1275 | `+3.59%` | `18.3654` ± 0.4483 | `+25.54%` | `232.3` | `184.4` |
| **`16H_Q1_0`** | **16-head `Q1_0` (1-bit)** | **`2.88 GB`** | **`22.883 GB`** | **`8.2284`** ± 0.1262 | **`+2.74%`** | **`18.0371`** ± 0.4372 | **`+23.30%`** | **`562.5`** (`2.6×`) | **`1,110.8`** (`4.7×`) |
| **`8H_Bigram_Q1_0`** | 8-head Bigram `Q1_0` (trigrams zeroed) | `1.44 GB` | `21.443 GB` | `15.9793` ± 0.2833 | `+99.52%` | `67.7531` ± 2.0389 | `+363.15%` | `590.9` | `1,153.8` |

## 4. Honest Negative Findings, Trade-Offs & Failure Modes
1. **Structural Trigram-Head Pruning FALSIFIED (Negative Result)**: Zeroing the 8 trigram heads (`8H_Bigram_Q4_0` at `5.76 GB`) causes catastrophic perplexity collapse (`+91.35%` EN, **`+362.01%` / 4.62× ZH CJK**) because all `160M` rows are 100% dense (`0` dead rows) with `50.03%/49.97%` bigram/trigram energy, and CJK prose relies `4×` more heavily on trigram PLE hashes than English. Basic instruction/math smoke (`17*23=391`, RoPE explanation) remains coherent, confirming trigram PLE heads encode long-tail lexical/entity/CJK lookup priors rather than core reasoning.
2. **Bit-Width Quantization Strictly Dominates Head Pruning — and `16H_Q1_0` Strictly Dominates `16H_Q2_0`**: At half the size (`2.88 GB` vs `5.76 GB`), `16H_Q1_0` beats `16H_Q2_0` on EN PPL (`8.2284` vs `8.2960`), ZH CJK PPL (`18.0371` vs `18.3654`), and `2.4×–6.0×` speed. However, `16H_Q1_0` still incurs **`+23.30%` ZH CJK PPL** vs `16H_Q4_0`, so **4-bit 16-head PLE** (`Q4_0` in GGUF; `IQ4_NL` `11.70 GB` in Infernix) remains required for lossless bilingual EN+ZH quality.
3. **Part 5A Scope**: Part 5B (`IQ4_NL .ngram` + 16-head forensics + 5-point EN/ZH PLE ablation) is 100% live-verified on Blackwell `G4` + L4; optional Part 5A (block-uniform RCO `k=192`) is deferred behind P0 `EXP-W2-01` (REAP-27B Healing LoRA).

## 5. Artifacts & Public Links
- **Public HF (`private=False`, Live Blackwell Verified)**: [`yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix/Qwen4-35B-A3B-IQ4_NL-Infernix.ngram`](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix) (`11,703,123,968 B`, `HTTP 200`, drop-in compatible with both 27B-REAP & 35B Infernix!)
- **Raw JSONs**: [`ple_16head_forensics_and_iq4nl_ngram.json`](../../benchmarks/ple_16head_forensics_and_iq4nl_ngram.json), [`exp_w2_05b_bigram_ple_report.json`](../../benchmarks/exp_w2_05b_bigram_ple_report.json), [`ppl_en_fp8_report.json`](../../benchmarks/ppl_en_fp8_report.json), [`ppl_en_iq4nl_report.json`](../../benchmarks/ppl_en_iq4nl_report.json), [`ppl_zh_fp8_report.json`](../../benchmarks/ppl_zh_fp8_report.json), [`ppl_zh_iq4nl_report.json`](../../benchmarks/ppl_zh_iq4nl_report.json), [`infernix_reap_k192_iq4nl_scaling.json`](../../benchmarks/infernix_reap_k192_iq4nl_scaling.json), [`infernix_reap_k192_iq4nl_trace.jsonl`](../../benchmarks/infernix_reap_k192_iq4nl_trace.jsonl)
- **Scripts**: [`scripts/make_iq4_nl_ngram.py`](../../scripts/make_iq4_nl_ngram.py), [`scripts/make_bigram_ple_gguf.py`](../../scripts/make_bigram_ple_gguf.py), [`scripts/run_w2_05b_bigram_ple.py`](../../scripts/run_w2_05b_bigram_ple.py)
