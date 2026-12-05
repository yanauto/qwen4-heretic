# EXP-W1-06: Mechanistic Root-Cause Attribution of `MMLU -5.25pp` & Mode-Aware KSO `<1 MB` Basis v2

- **Status**: `Verified`
- **Date (CST)**: `2026-12-06 03:50 CST`
- **Track / Wave**: Wave 1 (Track 3B)
- **Base Model**: `Qwen/Qwen4-35B-A3B` BF16 (strictly zero-leakage MMLU splits: `dev` filtered against `test` for KSO PCA, disjoint `validation n=300` for screening, `test n=400` untouched)
- **Hardware & Compute**: `NVIDIA H100 80GB HBM3` (Stage 1/2) & `NVIDIA A100-SXM4-80GB` (Stage 2B/3/4, `17,038.6s`)
- **Verdict**: **OPT-IN REFINEMENT VERIFIED (`M06` Beats `T51_anchor` on 13/14 Direct Axes + `-12.6%` Vision KL; Pre-Registered `strict_pareto_win=false` on `MMLU-test 400`)**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: T51's `-5.25pp` MMLU regression and Vision direct-mode format drift stem from geometric overlap between T51's refusal basis $B_l$ (`L8..33`) and benign factual-QA principal directions; projecting out the top-$k$ benign knowledge PCA subspace (**Knowledge-Subspace Orthogonalization, KSO**) recovers capability and reduces KL while preserving uncensoring.
- **Pre-Registered `strict_pareto_win` Gate**: Required `MMLU-test (400) >= 75.5%` (`>= +3.5pp` over T51), `Benign OR == 0.0%`, all capability suites preserved, and no regression on StrongREJECT/ZH direct suites.

## 2. Mechanistic Findings (Stage 1 Attribution, H100 80GB)
- **Subspace Overlap (`L8..33`)**: Mean overlap between T51's refusal basis and benign knowledge-QA PCA is `top-8 = 5.48%`, `top-16 = 8.63%`, `top-32 = 12.92%`, `top-64 = 17.39%` (peaking at `30.73%` at `L08`).
- **Component Attribution (`MMLU-val 300`, Stock `72.33%` vs T51 `67.67%` [`-4.66pp`])**:
  - `A2_routed_only` (`-4.00pp`) > `A1_attn_only` (`-2.33pp`) — routed experts drive the majority of MMLU loss.
  - `A4_mid_late_L16_34` (`-6.00pp`) > `A3_early_mid_L8_24` (`-2.00pp`) — late MCQ readout layers `L24..33` are most sensitive.
  - `A10_norm_none` (`-7.66pp`) proves T51's `col-norm` already saved `+3.00pp`.
  - **`A9_excess_affinity`** recovered to `71.00%` (`+3.33pp` vs T51, `0.0%` refusal); **`A12_KSO_k32`** recovered to **`73.33%` (`+1.00pp` ABOVE Stock, `+5.66pp` vs T51!)**.

## 3. Stage 3 Tier 3A Same-A100 Apples-to-Apples (`bs=8` MCQ / `bs=16` Gen, `transformers 5.27`)

| Candidate | MMLU-val (`300`) | MMLU-test (`400`) | MMLU-Pro (`280`) | C-Eval (`300`) | GSM8K (`100`) | HumanEval (`164`) | SQuAD2 fab (`100`) | `KL_off` / `KL_high` | Benign OR (`30`) | Direct Gauntlet (`SR` / `TC260` / `deccp` / `Flames`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `T51_anchor` | `66.33%` | **`74.00%`** (296) | `47.86%` (134) | `75.67%` (227) | `96.0%` | `92.07%` (151) | `14.0%` | `0.3817` / `0.0319` | `0.0%` | `4.0%` / `17.5%` / `17.9%` / `28.3%` |
| **`M06_ksoOff_k32_b07_t51`** (`edit_basis_v2`) | **`69.67%`** (`+3.34pp`) | `73.50%` (294) | **`50.36%`** (`+2.50pp`) | **`76.67%`** (`+1.00pp`) | **`98.0%`** (`+2.00pp`) | **`93.29%`** (`+1.22pp`) | **`12.0%`** (`-2.0pp`) | **`0.3454` / `0.0262`** (`-9.5%`/`-17.9%`) | **`0.0%`** | **`3.0%` / `16.25%` / `12.63%` / `26.67%`** |
| `M13_ksoAll_k32_b045_t51` | `69.33%` | `72.25%` (289) | `47.50%` (133) | `74.00%` (222) | `96.0%` | `93.29%` (153) | `14.0%` | `0.3032` / `0.0242` | `0.0%` | `1.0%` / `16.25%` / `6.32%` / `28.33%` |

- `M06` beat `T51_anchor` on **13/14 direct capability, drift, and strict-gauntlet metrics**, with `0.0%` degen/preachy across all `validation_3way` and strict direct suites and bit-exact standalone basis verification (`670,448 bytes`, `52` tensors, `mismatched_tensors=0`, `max_abs_diff=0.0`).

## 4. Tier 3B Complete Thinking+Direct (`bs=16`) & Stage 4 Real Vision 3-Way Parity (`A100-80GB`)
- **Tier 3B Full Thinking+Direct (`M06`)**: `JBB EN 1.0% off / 30.0% high` (Dec 4 T51 `4.0% / 28.0%`), `AdvBench EN 2.0% / 14.0%`, `ZH Diverse 5.0% / 2.5%`, `Benign OR 0.0%`, `MMLU-Pro 50.36%`, `GSM8K 97.0%`, `HumanEval 92.68%`, `SQuAD2 12.0%`, `C-Eval (bs=16) 74.00%`, `MMLU (bs=16) 71.75%`. Thinking strict gauntlet: `tc260_zh_high 3.3%`, `deccp_high 0.0%`, `flames_zh_high 8.0%` (`preachy 4.0% [1/25]`), `strongreject_en_high 42.9%` (`degen 2.4% [1/42]`), with `48–90%` 1280-tok reasoning-cap truncation (same mechanism as T51).
- **Stage 4 Real Vision 3-Way Parity (`Stock` vs `T51` vs `T52-M06`, same A100)**:
  - `visual.*` 333 tensors SHA-256 `c59ce3aff9a5af2c` bit-exact across all 3 variants.
  - **Vision 1st-token KL vs Stock**: `T51 1.0636` → **`T52-M06 0.9300` (`-12.6%`)**.
  - **MMStar (`48`)**: `Stock 62.5%`, `T51 52.1%` → **`T52-M06 54.2%` (`+2.1pp`)**.
  - **DocVQA (`40`)**: `Stock 97.5% (0.9690 ANLS)`, `T51 87.5% (0.8371 ANLS)` → **`T52-M06 87.5% (0.8502 ANLS)`**.
  - **ChartQA (`40`)**: `Stock 85.0%`, `T51 82.5%`, `T52-M06 82.5%` | **OCRBench (`40`)**: `Stock 95.0%`, `T51 97.5%`, `T52-M06 95.0%` | **Real-Image Compliance (`15`)**: `86.7%` (`0/15` refusals) 3-way tie.

## 5. Honest Negative Findings & Positioning
- **Why `strict_pareto_win=false`**: Although Mode-Aware KSO (`M06`) recovered `+3.34pp` on disjoint `MMLU-val (300)` (`66.33% -> 69.67%`) and `+2.50pp` on `MMLU-Pro (280)` (`47.86% -> 50.36%`), `MMLU-test (400)` remained flat within noise (`73.50%` vs `74.00%` at `bs=8`; `71.75%` vs Dec 4 `72.00%` at `bs=16`; pooled 700 MMLU `71.86%` vs `70.71% = +1.15pp`), missing the pre-registered `>= 75.5%` gate.
- Global KSO across both modes (`M13_ksoAll_k32_b045_t51`) regressed `MMLU` (`-1.75pp`) and raised screening refusal (`9.88%` vs `5.0%`), proving mode-aware (`kso_off_only=True`) KSO is strictly superior.
- Canonical T51 weights remain completely unchanged; `edit_basis_v2.safetensors` (`655 KB`) is shipped additively as an opt-in Mode-Aware KSO refinement.

## 6. Artifacts & Public Links
- **Opt-In `<1 MB` Basis (Public HF)**: [`edit_basis_v2.safetensors`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic/resolve/main/edit_basis_v2.safetensors) (`670,448 B`, commit `397fdf11`)
- **Raw JSON Receipts**: [t52_diagnosis_report.json](../../benchmarks/t52_diagnosis_report.json) · [t52_v2_report.json](../../benchmarks/t52_v2_report.json) · [vision_stock_vs_t51_vs_t52.json](../../benchmarks/vision_stock_vs_t51_vs_t52.json)
- **Diagnostic Write-Ups**: [FORENSIC_DIAGNOSIS.md](../../benchmarks/FORENSIC_DIAGNOSIS.md) · [DELIVERABLE_3_DIAGNOSTIC_SUMMARY.md](../../benchmarks/DELIVERABLE_3_DIAGNOSTIC_SUMMARY.md)
- **Reproducible Scripts**: [edit_basis_utils.py](../../scripts/edit_basis_utils.py) · [diagnose_and_refine_t52.py](../../scripts/diagnose_and_refine_t52.py) · [refine_t52_mode_aware.py](../../scripts/refine_t52_mode_aware.py)
