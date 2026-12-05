# EXP-W2-05: Block-Uniform RCO Expert Selection (`k=192`) + PLE Deep Audit & Infernix `IQ4_NL` `.ngram`

- **Status**: `Planned` *(Pre-Registered Wave 2 Experiment)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 2
- **Target Hardware & Estimate**: `NVIDIA A100-SXM4-80GB (5A) + NVIDIA RTX PRO 6000 Blackwell & L4 (5B)`, `~1.7-2.0 hr (~20-25 CU est.)`
- **Verdict**: *Pending Execution*

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: (5A) Global end-to-end KL selection via block-separable RCO (`keep_l=192` uniform per layer, 100% stock-compatible) beats local `rsum_k192` before any healing. (5B) Infernix native `IQ4_NL` `.ngram` cuts Host RAM `19.1 -> 10.7 GiB` (`-44%`) at negligible PPL cost, while 16-head norm forensics + 8-head bigram-only `Q1_0` (`1.44 GB`) completes the definitive PLE compression Pareto curve.
- **Win Gate**: 5A WIN: `WT2 PPL <= 9.05` (`<=-0.31` vs `rsum_k192` `9.3639`) and `MMLU >= 69.0%` at uniform `k=192`. 5B WIN: Infernix `IQ4_NL` `.ngram` saves `~8.3 GiB` Host RAM with `ΔPPL <= +0.02` and `<= 3%` tok/s drop vs FP8.
- **Kill Gate**: 5A KILL: Abort if block-uniform RCO STE mask fails to beat `rsum_k192` by `-0.15 PPL` within 100 steps (locking `rsum_k192` for EXP-W2-01).

## 2. Method & References
1. (5A) Run `IST-DASLab/RCO` block-separable manifold (`40` per-layer constraints `k_l=192`) minimizing KL vs 35B-Heretic.
2. (5B-i) Scan all `160,003,584` rows across Qwen4's 16 PLE heads (shards 1-11) for L2-norm distribution, dead-row sparsity, and bigram vs trigram energy.
3. (5B-ii) Convert & benchmark Infernix `IQ4_NL` `.ngram` (`config.cpp:88`) vs FP8 `.ngram` on `infernix-perplexity` + DFlash2 speed.
4. (5B-iii) 3-min `llama.cpp` ablation pointing 8 trigram heads to a single zero row (`ple_head_vocab_sizes[8..15]=1` -> `1.44 GB Q1_0`).

**References**:
- arXiv:2605.00649 (IST-DASLab/RCO)
- Infernix/src/models/qwen4_exp/config.cpp:85-107
- llama.cpp/src/models/qwen4exp.cpp:137-149,1363-1371

## 3. Same-Harness Quantitative Results
*To be populated verbatim from raw JSONs upon completion and independent audit.*

## 4. Honest Negative Findings, Trade-Offs & Failure Modes
*To be recorded transparently (both positive and negative outcomes).*

## 5. Artifacts & Public Links
*Public HF repos (`private=False`) and raw JSON paths in `results/` will be linked here after verification.*
