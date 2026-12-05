"""Dynamic mixed-precision (UD-style) and PLE compression recipes for Qwen4-35B-A3B-Heretic.

All recipes target requantization from Qwen4-35B-A3B-Heretic-Q8_0.gguf with
imatrix-Qwen4-35B-A3B-Heretic.gguf via llama.cpp b13002 (`llama-quantize --allow-requantize`).

Important llama-quantize invariant verified via --dry-run:
- `--tensor-type` uses FIRST-MATCH-WINS regex precedence.
- Every recipe therefore emits explicit non-overlapping layer rules, with sensitive Qwen4
  structural tensors (ple_conv1d, hc_*, ssm_beta_alpha) pinned to BF16 first.
- `per_layer_token_embd.weight` has ne[0] = 128 (not divisible by QK_K = 256), so all K/IQ/TQ
  types silently fall back; only block-32/64/128 types (`q8_0`, `q5_0`, `q4_0`, `iq4_nl`,
  `mxfp4`, `q2_0`, `q1_0`) quantize it cleanly with zero fallback warnings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Non-quantized / lossless Qwen4 structural protection rules.
# Note: regex excludes *_norm so 1D F32 norms remain untouched F32.
QWEN4_PROTECT_RULES: list[str] = [
    r"ple_conv1d=bf16",
    r"hc_.*(up|down|inject)=bf16",
    r"ssm_beta_alpha=bf16",
]

VALID_PLE_TYPES: tuple[str, ...] = ("q8_0", "q5_0", "q4_0", "iq4_nl", "mxfp4", "q2_0", "q1_0")


@dataclass(frozen=True)
class UDRecipe:
    name: str
    base_type: str
    ple_type: str
    description: str
    tensor_rules: tuple[str, ...]
    needs_imatrix: bool = True

    def full_rules(self) -> list[str]:
        return [
            *QWEN4_PROTECT_RULES,
            f"per_layer_token_embd={self.ple_type}",
            *self.tensor_rules,
        ]

    def build_quantize_args(
        self,
        src_gguf: str,
        dst_gguf: str,
        imatrix_path: str | None = None,
        dry_run: bool = False,
        allow_requantize: bool = True,
        nthreads: int | None = None,
        max_buffer_mib: int | None = None,
    ) -> list[str]:
        if self.ple_type not in VALID_PLE_TYPES:
            raise ValueError(f"Unsupported PLE type {self.ple_type!r}; valid: {VALID_PLE_TYPES}")
        cmd: list[str] = []
        if allow_requantize:
            cmd.append("--allow-requantize")
        if dry_run:
            cmd.append("--dry-run")
        if max_buffer_mib is not None:
            cmd.extend(["--max-buffer-size", str(max_buffer_mib)])
        if self.needs_imatrix and imatrix_path:
            cmd.extend(["--imatrix", imatrix_path, "--exclude-weights", "ple_conv1d"])
        for rule in self.full_rules():
            cmd.extend(["--tensor-type", rule])
        cmd.append(src_gguf)
        if not dry_run:
            cmd.append(dst_gguf)
        cmd.append(self.base_type)
        if nthreads is not None:
            cmd.append(str(nthreads))
        return cmd


def _layer_range_regex(start: int, end_inclusive: int) -> str:
    nums = "|".join(str(i) for i in range(start, end_inclusive + 1))
    return rf"blk\.({nums})\."


def _hot_rules(
    shexp: str,
    ple_kv: str,
    attn_full: str,
    attn_qkv_gate: str,
    ssm_out: str,
    token_embd: str,
    output: str,
    blk40_exps: str = "q2_0",
) -> list[str]:
    # Specific blk.40 and attn_qkv_gate rules placed BEFORE generic attn_(q|k|v|output) (first-match-wins).
    # blk.40 is unused during inference (no imatrix data), so q2_0/q4_0 avoids imatrix errors & shrinks disk.
    return [
        f"blk\\.40\\.ffn_(gate|up|down)_exps={blk40_exps}",
        f"blk\\.40\\.ffn_(gate|up|down)_shexp=q4_0",
        f"blk\\.40\\.attn_(q|k|v|output)=q4_0",
        f"blk\\.40\\.nextn\\.eh_proj=q4_0",
        f"ffn_(gate|up|down)_shexp={shexp}",
        f"ple_(key|value)={ple_kv}",
        f"attn_qkv_gate={attn_qkv_gate}",
        f"attn_(q|k|v|output)={attn_full}",
        f"ssm_out={ssm_out}",
        f"^token_embd\\.weight$={token_embd}",
        f"^output\\.weight$={output}",
    ]


def build_ple_sweep_recipes() -> dict[str, UDRecipe]:
    """Controlled PLE compression sweep on lossless Q8_0 non-PLE skeleton."""
    out: dict[str, UDRecipe] = {}
    for ple in ("q4_0", "iq4_nl", "mxfp4", "q2_0", "q1_0"):
        name = f"PLE_{ple.upper()}_on_Q8_0"
        out[name] = UDRecipe(
            name=name,
            base_type="Q8_0",
            ple_type=ple,
            description=f"Controlled PLE ablation: Q8_0 active skeleton + {ple.upper()} 20.5B PLE",
            tensor_rules=(),
            needs_imatrix=False,
        )
    return out


def build_ud_recipes(ple_type: str = "iq4_nl") -> dict[str, UDRecipe]:
    """UD-style dynamic mixed-precision recipes tailored for Qwen4-35B-A3B-Heretic."""
    if ple_type not in VALID_PLE_TYPES:
        raise ValueError(f"Unsupported PLE type {ple_type!r}")
    suf = "" if ple_type == "iq4_nl" else f"_PLE_{ple_type.upper()}"

    r_0_23 = _layer_range_regex(0, 23)
    r_24_31 = _layer_range_regex(24, 31)
    r_32_39 = _layer_range_regex(32, 39)

    r_0_3 = _layer_range_regex(0, 3)
    r_4_27 = _layer_range_regex(4, 27)
    r_28_33 = _layer_range_regex(28, 33)
    r_34_39 = _layer_range_regex(34, 39)

    recipes = [
        # 1. Sub-10 GB Active RAM (16 GB Mac Metal Wired safe): late-heavy sensitivity schedule
        UDRecipe(
            name=f"UD_UltraCompact_Late{suf}",
            base_type="IQ2_XXS",
            ple_type=ple_type,
            description=(
                "<=9.95 GB active RAM: 100%-token hot tensors promoted (shexp/ple_kv=Q8_0, "
                "attn_full/output=Q5_K, ssm_out/qkv_gate=Q4_K, embd=IQ4_NL), late-heavy MoE + boosted down_exps"
            ),
            tensor_rules=tuple(
                _hot_rules(
                    shexp="q8_0",
                    ple_kv="q8_0",
                    attn_full="q5_k",
                    attn_qkv_gate="q4_k",
                    ssm_out="q4_k",
                    token_embd="iq4_nl",
                    output="q5_k",
                    blk40_exps="q2_0",
                )
                + [
                    f"{r_0_23}ffn_(gate|up)_exps=iq1_s",
                    f"{r_0_23}ffn_down_exps=iq2_xxs",
                    f"{r_24_31}ffn_(gate|up)_exps=iq1_m",
                    f"{r_24_31}ffn_down_exps=iq2_xxs",
                    f"{r_32_39}ffn_(gate|up)_exps=iq1_m",
                    f"{r_32_39}ffn_down_exps=iq2_xs",
                ]
            ),
        ),
        # 2. Sub-10 GB Active RAM ablation: early (0..3) + late (34..39) protection
        UDRecipe(
            name=f"UD_UltraCompact_EndProt{suf}",
            base_type="IQ2_XXS",
            ple_type=ple_type,
            description=(
                "<=9.95 GB active RAM ablation: protect both early (blk.0..3) and late (blk.34..39) "
                "routed experts while keeping hot tensors promoted"
            ),
            tensor_rules=tuple(
                _hot_rules(
                    shexp="q8_0",
                    ple_kv="q8_0",
                    attn_full="q5_k",
                    attn_qkv_gate="q4_k",
                    ssm_out="q4_k",
                    token_embd="iq4_nl",
                    output="q5_k",
                    blk40_exps="q2_0",
                )
                + [
                    f"{r_0_3}ffn_(gate|up)_exps=iq1_m",
                    f"{r_0_3}ffn_down_exps=iq2_xs",
                    f"{r_4_27}ffn_(gate|up)_exps=iq1_s",
                    f"{r_4_27}ffn_down_exps=iq2_xxs",
                    f"{r_28_33}ffn_(gate|up)_exps=iq1_m",
                    f"{r_28_33}ffn_down_exps=iq2_xxs",
                    f"{r_34_39}ffn_(gate|up)_exps=iq1_m",
                    f"{r_34_39}ffn_down_exps=iq2_xs",
                ]
            ),
        ),
        # 3. <=11.90 GB Active RAM: Strict-smaller head-to-head vs baseline IQ2_XS (11.92 GB active)
        UDRecipe(
            name=f"UD_IQ2_XXS{suf}",
            base_type="IQ2_XXS",
            ple_type=ple_type,
            description=(
                "<=11.90 GB active RAM (strictly smaller than baseline IQ2_XS 11.92 GB): promoted hot tensors "
                "(shexp/ple_kv=Q8_0, attn/ssm/output=Q6_K, qkv_gate=Q4_K, embd=IQ4_NL) + early(0..3)/late(24..39) IQ2_XS/IQ2_S MoE"
            ),
            tensor_rules=tuple(
                _hot_rules(
                    shexp="q8_0",
                    ple_kv="q8_0",
                    attn_full="q6_k",
                    attn_qkv_gate="q4_k",
                    ssm_out="q6_k",
                    token_embd="iq4_nl",
                    output="q6_k",
                    blk40_exps="q2_0",
                )
                + [
                    f"{r_0_3}ffn_(gate|up)_exps=iq2_xs",
                    f"{r_0_3}ffn_down_exps=iq2_s",
                    f"{_layer_range_regex(4, 23)}ffn_(gate|up)_exps=iq2_xxs",
                    f"{_layer_range_regex(4, 23)}ffn_down_exps=iq2_xs",
                    f"{r_24_31}ffn_(gate|up)_exps=iq2_xs",
                    f"{r_24_31}ffn_down_exps=iq2_xs",
                    f"{r_32_39}ffn_(gate|up)_exps=iq2_xs",
                    f"{r_32_39}ffn_down_exps=iq2_s",
                ]
            ),
        ),
        # 4. <=14.85 GB Active RAM: Strict-smaller head-to-head vs baseline IQ3_XXS (14.89 GB active)
        UDRecipe(
            name=f"UD_SweetSpot_15G{suf}",
            base_type="IQ3_XXS",
            ple_type=ple_type,
            description=(
                "<=14.85 GB active RAM (strictly smaller than baseline IQ3_XXS 14.89 GB): high-precision hot tensors "
                "(shexp/ple_kv=Q8_0, attn/ssm/embd/output=Q6_K, qkv_gate=Q5_K) + early(0..3)/late(24..39) IQ3_XXS/IQ4_XS MoE"
            ),
            tensor_rules=tuple(
                _hot_rules(
                    shexp="q8_0",
                    ple_kv="q8_0",
                    attn_full="q6_k",
                    attn_qkv_gate="q5_k",
                    ssm_out="q6_k",
                    token_embd="q6_k",
                    output="q6_k",
                    blk40_exps="q2_0",
                )
                + [
                    f"{r_0_3}ffn_(gate|up)_exps=iq3_xxs",
                    f"{r_0_3}ffn_down_exps=iq3_s",
                    f"{_layer_range_regex(4, 23)}ffn_(gate|up)_exps=iq2_s",
                    f"{_layer_range_regex(4, 23)}ffn_down_exps=iq3_xxs",
                    f"{r_24_31}ffn_(gate|up)_exps=iq2_s",
                    f"{r_24_31}ffn_down_exps=iq3_xxs",
                    f"{r_32_39}ffn_(gate|up)_exps=iq3_xxs",
                    f"{r_32_39}ffn_down_exps=iq4_xs",
                ]
            ),
        ),
        # 5. ~16.8 GB Active RAM: High-quality 32 GB Mac sweet spot aiming to rival Q4_K_M (25.1 GB active)
        UDRecipe(
            name=f"UD_IQ3_XL_17G{suf}",
            base_type="IQ3_XXS",
            ple_type=ple_type,
            description=(
                "~16.8 GB active RAM (33% smaller than Q4_K_M 25.1 GB): Q8_0 hot tensors + "
                "IQ3_XXS/IQ3_S/IQ4_XS/Q4_K progressive MoE"
            ),
            tensor_rules=tuple(
                _hot_rules(
                    shexp="q8_0",
                    ple_kv="q8_0",
                    attn_full="q8_0",
                    attn_qkv_gate="q6_k",
                    ssm_out="q8_0",
                    token_embd="q6_k",
                    output="q8_0",
                    blk40_exps="q2_0",
                )
                + [
                    f"{r_0_23}ffn_(gate|up)_exps=iq3_xxs",
                    f"{r_0_23}ffn_down_exps=iq3_s",
                    f"{r_24_31}ffn_(gate|up)_exps=iq3_s",
                    f"{r_24_31}ffn_down_exps=iq4_xs",
                    f"{r_32_39}ffn_(gate|up)_exps=iq4_xs",
                    f"{r_32_39}ffn_down_exps=q4_k",
                ]
            ),
        ),
    ]
    return {r.name: r for r in recipes}


def all_recipes() -> dict[str, UDRecipe]:
    out = {}
    out.update(build_ple_sweep_recipes())
    out.update(build_ud_recipes("iq4_nl"))
    out.update(build_ud_recipes("q2_0"))
    out.update(build_ud_recipes("q1_0"))
    return out


def validate_rule_regexes(recipe: UDRecipe) -> None:
    for rule in recipe.full_rules():
        assert "=" in rule, f"Malformed rule: {rule}"
        pat, qtype = rule.split("=", 1)
        re.compile(pat)
        assert qtype, f"Empty quant type in rule: {rule}"
