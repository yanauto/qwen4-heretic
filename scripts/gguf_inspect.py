"""Pure-stdlib GGUF header parser for exact Qwen4 active-RAM vs PLE byte accounting."""

from __future__ import annotations

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# (name, block_size, bytes_per_block) matching ggml_type enum in llama.cpp b13002
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def inspect_gguf(path: str | Path, header_bytes: int = 32 * 1024 * 1024) -> dict[str, Any]:
    p = Path(path)
    file_bytes = p.stat().st_size
    with p.open("rb") as f:
        buf = f.read(min(file_bytes, header_bytes))

    if buf[:4] != b"GGUF":
        raise ValueError(f"{p} is not a GGUF file (magic={buf[:4]!r})")
    pos = 4

    def rd(fmt: str) -> tuple[Any, ...]:
        nonlocal pos
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, buf, pos)
        pos += sz
        return val

    def rd_str() -> str:
        nonlocal pos
        (n,) = rd("<Q")
        s = buf[pos : pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def skip_val(vtype: int) -> None:
        nonlocal pos
        if vtype in _SCALAR_SIZES:
            pos += _SCALAR_SIZES[vtype]
        elif vtype == 8:
            rd_str()
        elif vtype == 9:
            atype, count = rd("<IQ")
            if atype in _SCALAR_SIZES:
                pos += _SCALAR_SIZES[atype] * count
            else:
                for _ in range(count):
                    skip_val(atype)
        else:
            raise ValueError(f"Unknown GGUF metadata type {vtype}")

    ver, n_tensors, n_kv = rd("<IQQ")
    for _ in range(n_kv):
        _k = rd_str()
        (vt,) = rd("<I")
        skip_val(vt)

    by_cat: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "bytes": 0, "params": 0, "types": defaultdict(int)}
    )
    ple_type = "NONE"
    ple_bytes = 0
    blk40_bytes = 0
    total_tensor_bytes = 0
    total_params = 0

    for _ in range(n_tensors):
        name = rd_str()
        (ndims,) = rd("<I")
        dims = rd(f"<{ndims}Q")
        (ttype, _offset) = rd("<IQ")
        tname, blk, bpb = GGML_TYPES.get(ttype, (f"T{ttype}", 1, 2))
        nel = 1
        for d in dims:
            nel *= d
        nbytes = (nel // blk) * bpb
        total_tensor_bytes += nbytes
        total_params += nel

        if "per_layer_token_embd" in name:
            cat = "per_layer_token_embd"
            ple_type = tname
            ple_bytes += nbytes
        elif "ple" in name:
            cat = "ple_other"
        elif "ffn_gate_exps" in name or "ffn_up_exps" in name or "ffn_down_exps" in name:
            cat = "routed_exps"
        elif "shexp" in name:
            cat = "shared_exp"
        elif "attn_" in name:
            cat = "attn"
        elif "ssm_" in name:
            cat = "ssm"
        elif "hc_" in name:
            cat = "hyper_conn"
        elif name in ("token_embd.weight", "output.weight"):
            cat = name
        elif "ffn_gate_inp" in name:
            cat = "router"
        else:
            cat = "norms_other"

        if name.startswith("blk.40."):
            blk40_bytes += nbytes

        entry = by_cat[cat]
        entry["count"] += 1
        entry["bytes"] += nbytes
        entry["params"] += nel
        entry["types"][tname] += 1

    active_bytes = total_tensor_bytes - ple_bytes
    categories = {
        k: {
            "count": v["count"],
            "gb": round(v["bytes"] / 1e9, 4),
            "types": dict(sorted(v["types"].items())),
        }
        for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1]["bytes"])
    }
    return {
        "file": p.name,
        "gguf_version": ver,
        "n_tensors": n_tensors,
        "file_bytes": file_bytes,
        "file_gb": round(file_bytes / 1e9, 3),
        "file_gib": round(file_bytes / (1024**3), 3),
        "total_tensor_gb": round(total_tensor_bytes / 1e9, 3),
        "ple_type": ple_type,
        "ple_gb": round(ple_bytes / 1e9, 3),
        "ple_gib": round(ple_bytes / (1024**3), 3),
        "active_ram_gb": round(active_bytes / 1e9, 3),
        "active_ram_gib": round(active_bytes / (1024**3), 3),
        "blk40_gb": round(blk40_bytes / 1e9, 3),
        "total_params_b": round(total_params / 1e9, 3),
        "avg_bpw": round(total_tensor_bytes * 8.0 / max(total_params, 1), 3),
        "categories": categories,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 gguf_inspect.py <path.gguf>")
    print(json.dumps(inspect_gguf(sys.argv[1]), indent=2))
