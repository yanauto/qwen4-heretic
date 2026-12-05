# EXP-W2-01: Healing LoRA via Offline Top-64 Teacher Self-Distillation on `Qwen4-27B-A3B-Heretic-REAP`

- **Status**: `Planned` *(Pre-Registered Wave 2 Experiment)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 2
- **Target Hardware & Estimate**: `NVIDIA RTX PRO 6000 Blackwell (96GB) or NVIDIA A100-SXM4-80GB (PLE pinned in Host RAM)`, `~1.75 hr (~18-23 CU est.)`
- **Verdict**: *Pending Execution*

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: 350-450 steps of offline top-64 teacher KL self-distillation LoRA (teacher = 35B-Heretic T52, RefusalClassifierV2-filtered clean EN+ZH+Code+STEM corpus) on dense + attention + GDN + HC + router projections recovers >=60% of REAP k=192's WT2 PPL (+1.30) and MMLU/MMLU-Pro loss with zero refusal re-injection and 100% frozen NVFP4 routed expert banks.
- **Win Gate**: `WT2 PPL <= 8.65` (`Δ <= -0.71` vs `9.3639`), `MMLU >= 70.0%` (`+3.0pp`), `MMLU-Pro >= 45.0%` (`+5.0pp`), `HumanEval >= 92.5%`, `GSM8K >= 91.0%`, `Benign OR == 0.0%`, `0/462` regex refusals, EN/ZH `off` refusal within `+2.0pp` of unhealed `rsum_k192`.
- **Kill Gate**: Abort at Step 150 if validation WT2 PPL drops `<0.25` OR `opt_bad_off` refusal rises `> +5.0pp`.

## 2. Method & References
1. Cache top-64 teacher token IDs + FP16 logprobs (~1.2 GB) from 35B-Heretic over ~6M clean EN+ZH+Code+STEM tokens (zero eval overlap).
2. Train `r=16, alpha=32` LoRA (`~115M` params, 8-bit AdamW) on `linear_attn.{in_proj_qkv,out_proj}`, `self_attn.{q,k,v,o}_proj`, `shared_expert.*`, `mlp.gate`, and HC mixers with `PLE` pinned on CPU (`requires_grad=False`) and all 192 routed experts frozen (`~66-68 GB` VRAM).
3. Merge LoRA into BF16 (`W + BA`) -> 100% stock `transformers`/`llama.cpp`/`Infernix` compatible; rebuild `Q4_K_M` GGUF and Infernix dense layers without touching NVFP4 routed banks.

**References**:
- arXiv:2510.13999 (REAP, ICLR 2026)
- Recover-LoRA / Self-Distillation Fine-Tuning (SDFT)

## 3. Same-Harness Quantitative Results
*To be populated verbatim from raw JSONs upon completion and independent audit.*

## 4. Honest Negative Findings, Trade-Offs & Failure Modes
*To be recorded transparently (both positive and negative outcomes).*

## 5. Artifacts & Public Links
*Public HF repos (`private=False`) and raw JSON paths in `results/` will be linked here after verification.*
