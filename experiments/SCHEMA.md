# Experiment Log Schema & Audit Contract

## 1. Folder Structure

Each experiment lives in `experiments/<EXP_ID>-<slug>/` containing:
- `README.md` — Human-readable report covering Hypothesis, Pre-Registered Kill/Win Criteria, Method & Repro Commands, Same-Harness Quantitative Results, Honest Negative Findings / Trade-Offs, and Public Artifacts.
- `manifest.json` — Machine-readable metadata (`schema_version: "1.0"`) capturing base model, hardware, ruler, metrics, negative findings, raw JSON paths, and audit status.
- `results/` *(Wave 2+)* — Small sanitized raw JSON outputs (`<= 5 MB`). Large weights/tensors live on public Hugging Face (`private=False`) and are referenced by URL + commit SHA + SHA-256. Wave 1 experiments reference canonical JSONs in `../../benchmarks/` without duplication.

## 2. Status Definitions

| Status | Meaning |
|---|---|
| `Verified` | Full same-harness raw JSON archived, independently cross-checked, zero-leak audited, public links `HTTP 200`. |
| `Experimental` | Initial results logged; full-suite or target-hardware confirmation still in progress. |
| `Negative Result` | Failed pre-registered quality/safety gate; weights withheld, raw diagnostics published transparently. |
| `Blocked / Infeasible` | Proven incompatible in upstream runtime source code (`file:line` cited); zero GPU compute spent. |
| `Planned` | Pre-registered hypothesis, win/kill criteria, and compute estimate prior to execution. |
| `Superseded` | Replaced by a strictly Pareto-dominant later experiment; retained intact for provenance. |

## 3. Pre-Push Verification Gate

Every addition to `experiments/` must pass four checks before merge:
1. **Zero-Leak Check**: Zero credentials, API tokens, personal filesystem paths, private emails, or internal orchestration identifiers.
2. **Raw-JSON Exact Match**: Every table value in `README.md` and `manifest.json` matches its cited raw JSON verbatim (including standard errors and thinking-block truncation rates).
3. **Honest Labeling & Hardware Red Lines**: `Experimental` / `Negative Result` / `Verified` accurately labeled; Blackwell `sm_120a` exclusivity never misstated for non-Blackwell GPUs; baseline T51 files untouched.
4. **Public Link Verification**: All referenced HF, GitHub, and arXiv URLs are public and return `HTTP 200`.
