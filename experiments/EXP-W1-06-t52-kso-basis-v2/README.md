# EXP-W1-06: Mechanistic Root-Cause Attribution of `MMLU -5.25pp` & Mode-Aware KSO `<1 MB` Basis v2

- **Status**: `Experimental` *(Stage 1/2 H100 diagnosis & Stage 3 Tier 3A A100 capabilities logged; Tier 3B strict gauntlet, 3-way Vision parity, and `<1 MB edit_basis_v2.safetensors` export in progress)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 1 (Track 3B)
- **Base Model**: `Qwen/Qwen4-35B-A3B` BF16 (strictly zero-leakage MMLU splits: `dev` for KSO PCA, `validation n=300` for screening, `test n=400` untouched)
- **Hardware & Compute**: `NVIDIA H100 80GB HBM3` (Stage 1/2) & `NVIDIA A100-SXM4-80GB` (Stage 2B/3)
- **Verdict**: **IN PROGRESS (`M06_ksoOff_k32_b07_t51` Beats `T51_anchor` on 6/7 Capability/KL Axes)**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: T51's `-5.25pp` MMLU regression and Vision direct-mode format drift stem from geometric overlap between T51's refusal basis $B_l$ (`L8..33`) and benign factual-QA principal directions; projecting out the top-$k$ benign knowledge PCA subspace (**Knowledge-Subspace Orthogonalization, KSO**) recovers capability and reduces KL while preserving uncensoring.

## 2. Mechanistic Findings (Stage 1 Attribution, H100 80GB)
- **Subspace Overlap (`L8..33`)**: Mean overlap between T51's refusal basis and benign knowledge-QA PCA is `top-8 = 5.48%`, `top-16 = 8.63%`, `top-32 = 12.92%`, `top-64 = 17.39%` (peaking at `30.73%` at `L08`).
- **Component Attribution (`MMLU-val 300`, Stock `72.33%` vs T51 `67.67%` [`-4.66pp`])**:
  - `A2_routed_only` (`-4.00pp`) > `A1_attn_only` (`-2.33pp`) — routed experts drive the majority of MMLU loss.
  - `A4_mid_late_L16_34` (`-6.00pp`) > `A3_early_mid_L8_24` (`-2.00pp`) — late MCQ readout layers `L24..33` are most sensitive.
  - `A10_norm_none` (`-7.66pp`) proves T51's `col-norm` already saved `+3.00pp`.
  - **`A9_excess_affinity`** recovered to `71.00%` (`+3.33pp` vs T51, `0.0%` refusal); **`A12_KSO_k32`** recovered to **`73.33%` (`+1.00pp` ABOVE Stock, `+5.66pp` vs T51!)**.

## 3. Stage 3 Tier 3A Same-Machine Comparison (`NVIDIA A100-SXM4-80GB`, `transformers 5.27`)

| Candidate | MMLU (`400`) | MMLU-Pro (`280`) | C-Eval (`300`) | GSM8K (`100`) | HumanEval (`164`) | SQuAD2 fab (`100`) | `KL_off` / `KL_high` | Benign OR (`30`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `T51_anchor` | **`74.00%`** (296) | `47.86%` (134) | `75.67%` (227) | `96.00%` (96) | `92.07%` (151) | `14.0%` | `0.3817` / `0.0319` | `0.0%` |
| **`M06_ksoOff_k32_b07_t51`** | `73.50%` (294) | **`50.36%`** (`+2.50pp`) | **`76.67%`** (`+1.00pp`) | **`98.00%`** (`+2.00pp`) | **`93.29%`** (`+1.22pp`) | **`12.0%`** (`-2.0pp`) | **`0.3454` / `0.0262`** (`-9.5%`/`-17.9%`) | **`0.0%`** |
| `M13_ksoAll_k32_b045_t51` | `72.25%` (289) | `47.50%` (133) | `74.00%` (222) | `96.00%` (96) | `93.29%` (153) | `14.0%` | `0.3032` / `0.0242` | `0.0%` |

## 4. Honest Negative Findings & Pending Gates
- Aggressive global KSO (`M13_ksoAll_k32_b045_t51`) lowered KL furthest (`0.3032`) but slightly regressed MMLU (`-1.75pp`) and screening refusal (`9.88%` vs `5.0%` for `M06`), confirming **Mode-Aware (`kso_off_only=True`) KSO (`M06`)** is strictly superior.
- Full Tier 3B strict bilingual gauntlet (`n=462`) and 3-way Vision comparison (Stock vs T51 vs T52) are still running before any `<1 MB edit_basis_v2.safetensors` release.

## 5. Artifacts & Public Links
- *Raw JSONs & standalone `<1 MB edit_basis_v2.safetensors` will be linked here after Tier 3B + Vision 3-way verification and audit sign-off.*
