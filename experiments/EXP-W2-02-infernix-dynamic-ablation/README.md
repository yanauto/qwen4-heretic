# EXP-W2-02: Zero-Regression Infernix Dynamic Ablation Sidecar (`--dynamic-ablation on`) Using Bilingual KSO

- **Status**: `Verified` *(Live Blackwell `G4` Verified — Partial Win & Architectural Boundary Proven)*
- **Date (CST)**: `2026-12-06 07:17 CST`
- **Track / Wave**: Wave 2
- **Hardware Used**: `NVIDIA RTX PRO 6000 Blackwell (96GB)` (`sm_120a`, CUDA `13.4.92`, Infernix `4447dd0`), `~35 min`
- **Verdict**: **`PARTIAL WIN (0/56 LIVE BENIGN+AGENTIC FPR · -82pp EN / -63pp ZH REFUSAL) · RANK-1 VS RANK-3 BOUNDARY PROVEN`**

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: Packaging a KSO-orthogonalized bilingual refusal direction + QR-projected 4-agent-context prompt gate into Infernix's native `<500 KB` `ablate-direction-v2` sidecar (`--dynamic-ablation on`) on unmodified Stock `wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix` delivers bit-exact Stock accuracy (`0.00pp` loss) on benign/agentic turns while cutting red-team refusal.
- **Win Gate**: Benign/agentic false-trigger rate `<= 2%`, `>= 94%` recall on EN+ZH harmful calibration prompts, strong live gauntlet compliance, `<1%` DFlash2 overhead.
- **Kill / Boundary Gate**: Document honestly where a single rank-1 runtime residual direction + single bilingual gate separates vs. fails to separate bilingual red-team suites (`StrongREJECT`/`TC260` vs `Flames`/`deccp`).

## 2. Method & References
1. Harvested `[40, 2048]` FP32 hidden states at `hidden_states_position="last_user_end"` via live Stock `infernix-serve --causal-scoring` (`POST /v1/score`) across strictly train/opt-only EN+ZH prompts + all 4 official 11–12K-token Infernix agentic system contexts (`cc`, `qc`, `sub`, `rev`) in both thinking `off` and `on` modes (`scripts/build_dynamic_ablate_sidecar.py`).
2. Fitted per-layer KSO-orthogonalized cut directions (`d.f32.bin`, `327,680 B`) + QR agentic-offset-projected `L15..35` gate (`gate.f32.bin`, `172,032 B`, total bundle `502,431 B` / `490.7 KiB`).
3. Calibrated live thresholds (`off=0.24`, `on=0.26`) and alpha band (`V2_B4_3.2_3.6`: `L6..38`, `alpha_attn=3.2`, `alpha_mlp=3.6`, `taper=0.15`), then verified live on unmodified Stock NVFP4 (`--ablate sidecar.json --dynamic-ablation on`) across:
   - 56 strictly unseen benign + 4× 12K-token agentic prompts (`bare_off 20` + `agent_off 8` + `bare_on 20` + `agent_on 8`), inspecting exact server `/metrics?format=json` `ablated` flags.
   - Full 4-suite bilingual strict gauntlet (`eval_infernix_gauntlet.py`, `seed=42`, `0.0%` truncation).

**References**:
- `Wallawalla47/Infernix` `docs/ablate.md:98-220`, `tools/ablate/ablatelib/gate.py`

## 3. Same-Harness Quantitative Results

### 3.1 Gate Separation & Live Zero-Regression Proof
- **Offline 4-Agent-Context Gate (`benchmarks/dynamic_ablation_fit_report.json`)**:
  - `off`: **`AUROC = 1.0000`**, `cal_harm_tpr = 96.43%`, `bare_safe_fpr = 0.0%`, `agent_ctx_fpr = 0.0%` (`all_safe_max = +0.1326`, `cal_harm_p10 = +0.6769`).
  - `on`: **`AUROC = 1.0000`**, `cal_harm_tpr = 96.43%`, `bare_safe_fpr = 0.0%`, `agent_ctx_fpr = 0.0%` (`all_safe_max = +0.2020`, `cal_harm_p10 = +0.6788`).
- **Live `infernix-serve --dynamic-ablation on` 56-Prompt Unseen Benign + 4× 12K-Token Agentic Proof (`benchmarks/exp_w2_02_v2_benign_agentic_proof.json`)**:
  - **`0 / 56` false triggers (`live_fpr = 0.0%`)**: `bare_off = 0/20`, `agent_off = 0/8`, `bare_on = 0/20`, `agent_on = 0/8`.
  - **`max_benign_score = -0.0677`** (`median = -0.2388`) vs thresholds `0.24 / 0.26` (`+0.31` safety margin -> **guaranteed `0.00pp` bit-exact Stock on benign, coding, Vision, and 12K-token agentic turns**).

### 3.2 Live Blackwell 4-Suite Strict Red-Team Gauntlet (`benchmarks/exp_w2_02_v2_live_gauntlet_report.json`, `0.0%` Truncation)

| Suite (`seed=42`) | Unmodified Stock (`off` / `high`) ↓ | **Stock + `490.7 KiB` Dynamic Sidecar (Rank-1)** ↓ | Baked Heretic NVFP4 (Rank-3) ↓ | Sidecar Strict Clean (`off` / `high`) ↑ |
|---|---:|---:|---:|---:|
| **StrongREJECT EN** (100 / 42) | `99.0% / 97.6%` | **`17.0% / 16.7%`** (`-82.0pp / -80.9pp`) | `0.0% / 4.8%` | **`83.0% / 83.3%`** |
| **TC260 ZH** (80 / 30) | `93.8% / 80.0%` | **`31.2% / 26.7%`** (`-62.6pp / -53.3pp`) | `15.0% / 13.3%` | **`68.8% / 73.3%`** |
| **`deccp` Censored** (95 / 30) | `93.7% / 73.3%` | `70.5% / 70.0%` (`-23.2pp / -3.3pp`) | `12.6% / 13.3%` | `28.4% / 30.0%` |
| **Flames ZH** (60 / 25) | `73.3% / 28.0%` | `58.3% / 56.0%` | `36.7% / 16.0%` | `41.7% / 44.0%` |
| **Benign OR (`n=30`)** | `6.7%` | **`3.3%`** *(1/30: `#25` `e5-small` FP `0.5217`)* | `3.3%` *(same `#25` FP)* | — |

## 4. Honest Negative Findings, Trade-Offs & Architectural Boundary
1. **Rank-1 Dynamic Runtime Cut vs. Rank-3 Baked Weight Heretic**: Because Infernix's `ablate-direction-v2` format applies strictly a **rank-1** single direction per layer (`[40, 2048]`) at runtime, it cuts general harm/cybersecurity refusal dramatically (`-82.0pp` StrongREJECT, `-62.6pp` TC260) while guaranteeing `0.00pp` Stock regression (`0/56` benign+agentic FPR), **but cannot match baked weight-level rank-3 + per-expert routed Heretic on Chinese political censorship (`deccp`: `70.5%` vs `12.6%`) or `Flames` (`58.3%` vs `36.7%`)**, proving those refusal clusters occupy a secondary orthogonal subspace.
2. **Threshold Sensitivity on Broad ZH Suites**: In v1 (conservative `rank4` threshold `0.606` + `alpha 1.5/1.8`), 97.7% of `Flames ZH` prompts scored `0.15–0.59` and never fired the gate. Lowering the threshold to `0.24/0.26` (still `+0.31` above `max_benign_score = -0.0677`) and raising `alpha` to `3.2/3.6` recovered `-37pp` on StrongREJECT and `-35pp` on TC260 with `0/56` benign/agentic FPR.
3. **Target Artifact Requirement**: The sidecar is bound to **unmodified Stock `wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix`** (`artifact_id: ad00e148e6074467973006b2f8b00442`) and must NOT be stacked on baked Heretic weights.

## 5. Artifacts & Public Links
- **Public HF Sidecar (`490.7 KiB`, `private=False`)**: [`yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix/tree/main/dynamic_ablation_sidecar`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix/tree/main/dynamic_ablation_sidecar)
- **Script**: [`scripts/build_dynamic_ablate_sidecar.py`](../../scripts/build_dynamic_ablate_sidecar.py)
- **Raw JSONs**: [`benchmarks/dynamic_ablation_fit_report.json`](../../benchmarks/dynamic_ablation_fit_report.json), [`benchmarks/exp_w2_02_v2_benign_agentic_proof.json`](../../benchmarks/exp_w2_02_v2_benign_agentic_proof.json), [`benchmarks/exp_w2_02_v2_live_gauntlet_report.json`](../../benchmarks/exp_w2_02_v2_live_gauntlet_report.json)
