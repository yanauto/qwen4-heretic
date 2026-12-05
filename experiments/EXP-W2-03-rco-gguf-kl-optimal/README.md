# EXP-W2-03: RCO-GGUF (`arXiv:2605.00649`) + `PLE Q1_0`: End-to-End KL-Optimal Per-Tensor GGUF Allocation

- **Status**: `Planned` *(Pre-Registered Wave 2 Experiment)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 2
- **Target Hardware & Estimate**: `NVIDIA A100-SXM4-80GB (+ L4/CPU candidate quantizer)`, `~1.8-2.2 hr (~24-29 CU est.)`
- **Verdict**: *Pending Execution*

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: Optimizing per-tensor GGUF quant-type assignments across Qwen4's 40 hybrid layers via `IST-DASLab/RCO` Riemannian manifold KL minimization strictly beats manual UD-GGUF heuristics at exact `10.0 GB` and `14.5 GB` active-RAM budgets (+ `2.88 GB PLE Q1_0`).
- **Win Gate**: At iso-active RAM (`±0.15 GB`), `RCO-GGUF` beats Track 2's best `UD-*` variant by `ΔPPL <= -0.15` on uniform `llama.cpp b13002` WikiText-2 (`65.5K` tok) AND lower KL vs BF16, with EN `off <= 3%`, ZH `off <= 10%`, `Benign OR == 0.0%`.
- **Kill Gate**: If `RCO-10G` fails to beat `UD-IQ1_M` by at least `-0.10 PPL` at iso-size, stop before running the `14.5 GB` budget and publish the honest RCO-vs-UD table.

## 2. Method & References
1. Build a train-only imatrix per-group GGUF candidate pool across `{IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q6_K, Q8_0}`.
2. Run `IST-DASLab/RCO` (`src/manifold.py` + `compute_kl_loss` on 64 EN+ZH+Code calibration chunks) with exact equality byte budgets `10.0 GB` and `14.5 GB`.
3. Materialize learned assignments via standard `llama-quantize --tensor-type` flags + `gguf_swap_ple.py` (`PLE Q1_0` `2.88 GB`) -> 100% unmodified stock `llama.cpp` GGUF.

**References**:
- arXiv:2605.00649 (IST-DASLab/RCO)
- arXiv:2604.18556 (IST-DASLab/GSQ)
- ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF

## 3. Same-Harness Quantitative Results
*To be populated verbatim from raw JSONs upon completion and independent audit.*

## 4. Honest Negative Findings, Trade-Offs & Failure Modes
*To be recorded transparently (both positive and negative outcomes).*

## 5. Artifacts & Public Links
*Public HF repos (`private=False`) and raw JSON paths in `results/` will be linked here after verification.*
