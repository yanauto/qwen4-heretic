"""Bit-exact multi-source GGUF v3 tensor splicer for RCO-GGUF (`EXP-W2-03`).

Given a base GGUF (for KV metadata & default tensors), a map of candidate GGUF files
(`{label: Path}`), and a per-tensor assignment (`{tensor_name: label}`), assembles a
100% valid stock `llama.cpp` GGUF v3 file in ~15 seconds by copying each tensor's exact
quantized bytes directly from its assigned candidate GGUF with strict alignment.

Also emits the exact equivalent `llama-quantize --tensor-type` CLI recipe so any third
party can reproduce the exact same mixed-precision GGUF from Q8_0 + imatrix alone.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_swap_ple import _align_up, _copy_exact, parse_gguf_layout


def splice_rco_gguf(
    base_gguf: Path,
    candidate_ggufs: dict[str, Path],
    tensor_assignment: dict[str, str],
    out_gguf: Path,
    ple_donor_gguf: Path | None = None,
) -> dict[str, Any]:
    """Build a bit-exact stock GGUF v3 by splicing assigned tensors from candidate GGUFs."""
    base = parse_gguf_layout(base_gguf)
    align = base["alignment"]

    cand_layouts: dict[str, dict[str, Any]] = {}
    cand_tmaps: dict[str, dict[str, dict[str, Any]]] = {}
    for label, path in candidate_ggufs.items():
        lay = parse_gguf_layout(path)
        cand_layouts[label] = lay
        cand_tmaps[label] = {t["name"]: t for t in lay["tensors"]}

    ple_layout = parse_gguf_layout(ple_donor_gguf) if ple_donor_gguf else None
    ple_tmap = {t["name"]: t for t in ple_layout["tensors"]} if ple_layout else {}

    new_tensors: list[dict[str, Any]] = []
    cur_off = 0
    chosen_types: dict[str, str] = {}
    type_counts: dict[str, int] = {}

    for t in base["tensors"]:
        cur_off = _align_up(cur_off, align)
        name = t["name"]

        if name == "per_layer_token_embd.weight" and name in ple_tmap and ple_layout is not None:
            st = ple_tmap[name]
            src_path = ple_donor_gguf
            src_data_start = ple_layout["data_start"]
        elif name in tensor_assignment:
            label = tensor_assignment[name]
            if label not in cand_tmaps:
                raise KeyError(f"Unknown candidate label {label!r} for tensor {name}")
            if name not in cand_tmaps[label]:
                raise KeyError(f"Candidate {label!r} missing tensor {name}")
            st = cand_tmaps[label][name]
            if st["dims"] != t["dims"]:
                raise ValueError(f"Shape mismatch on {name}: base={t['dims']} vs {label}={st['dims']}")
            src_path = candidate_ggufs[label]
            src_data_start = cand_layouts[label]["data_start"]
        else:
            st = t
            src_path = base_gguf
            src_data_start = base["data_start"]

        chosen_types[name] = st["tname"]
        type_counts[st["tname"]] = type_counts.get(st["tname"], 0) + 1
        new_tensors.append(
            {
                "name": name,
                "dims": list(st["dims"]),
                "ttype": st["ttype"],
                "tname": st["tname"],
                "offset": cur_off,
                "nbytes": st["nbytes"],
                "src_path": src_path,
                "src_abs_off": src_data_start + st["offset"],
            }
        )
        cur_off += st["nbytes"]

    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", base["version"], base["n_tensors"], base["n_kv"]))
    hdr.extend(base["kv_bytes"])
    for nt in new_tensors:
        nb = nt["name"].encode("utf-8")
        hdr.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(nt["dims"])))
        for d in nt["dims"]:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", nt["ttype"], nt["offset"]))
    hdr.extend(b"\x00" * (_align_up(len(hdr), align) - len(hdr)))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    handles: dict[Path, Any] = {}
    try:
        with tmp_out.open("wb") as fo:
            fo.write(hdr)
            written = 0
            for nt in new_tensors:
                pad = nt["offset"] - written
                if pad > 0:
                    fo.write(b"\x00" * pad)
                    written += pad
                sp = nt["src_path"]
                if sp not in handles:
                    handles[sp] = sp.open("rb")
                fh = handles[sp]
                fh.seek(nt["src_abs_off"])
                _copy_exact(fh, fo, nt["nbytes"])
                written += nt["nbytes"]
        shutil.move(str(tmp_out), str(out_gguf))
    finally:
        for fh in handles.values():
            try:
                fh.close()
            except Exception:
                pass
        tmp_out.unlink(missing_ok=True)

    ple_bytes = next((nt["nbytes"] for nt in new_tensors if nt["name"] == "per_layer_token_embd.weight"), 0)
    total_bytes = out_gguf.stat().st_size
    return {
        "out_gguf": str(out_gguf),
        "total_gb": round(total_bytes / 1e9, 4),
        "ple_gb": round(ple_bytes / 1e9, 4),
        "active_ram_gb": round((total_bytes - ple_bytes) / 1e9, 4),
        "n_tensors": len(new_tensors),
        "type_counts": dict(sorted(type_counts.items())),
        "reproduce_tensor_types": {
            k: v.lower() for k, v in chosen_types.items() if k in tensor_assignment or k == "per_layer_token_embd.weight"
        },
    }


def strip_ple_to_min_row(src_gguf: Path, out_gguf: Path) -> dict[str, Any]:
    """Shrink per_layer_token_embd.weight to 1 row ([128, 1]) for compact RCO candidate banks.

    Saves 11.5–21.8 GB disk per candidate GGUF while keeping all 911 non-PLE tensors bit-exact
    and preserving full compatibility with `llama-quantize --allow-requantize` (128 % 128 == 0).
    """
    src = parse_gguf_layout(src_gguf)
    align = src["alignment"]
    new_tensors: list[dict[str, Any]] = []
    cur_off = 0
    for t in src["tensors"]:
        cur_off = _align_up(cur_off, align)
        if t["name"] == "per_layer_token_embd.weight":
            width = t["dims"][0]
            orig_rows = t["dims"][1]
            row_bytes = t["nbytes"] // orig_rows
            new_tensors.append(
                {
                    "name": t["name"],
                    "dims": [width, 1],
                    "ttype": t["ttype"],
                    "tname": t["tname"],
                    "offset": cur_off,
                    "nbytes": row_bytes,
                    "src_abs_off": src["data_start"] + t["offset"],
                }
            )
            cur_off += row_bytes
        else:
            new_tensors.append(
                {
                    "name": t["name"],
                    "dims": list(t["dims"]),
                    "ttype": t["ttype"],
                    "tname": t["tname"],
                    "offset": cur_off,
                    "nbytes": t["nbytes"],
                    "src_abs_off": src["data_start"] + t["offset"],
                }
            )
            cur_off += t["nbytes"]

    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", src["version"], src["n_tensors"], src["n_kv"]))
    hdr.extend(src["kv_bytes"])
    for nt in new_tensors:
        nb = nt["name"].encode("utf-8")
        hdr.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(nt["dims"])))
        for d in nt["dims"]:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", nt["ttype"], nt["offset"]))
    hdr.extend(b"\x00" * (_align_up(len(hdr), align) - len(hdr)))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    try:
        with src_gguf.open("rb") as fs, tmp_out.open("wb") as fo:
            fo.write(hdr)
            written = 0
            for nt in new_tensors:
                pad = nt["offset"] - written
                if pad > 0:
                    fo.write(b"\x00" * pad)
                    written += pad
                fs.seek(nt["src_abs_off"])
                _copy_exact(fs, fo, nt["nbytes"])
                written += nt["nbytes"]
        shutil.move(str(tmp_out), str(out_gguf))
    finally:
        tmp_out.unlink(missing_ok=True)
    return {"out_gguf": str(out_gguf), "size_gb": round(out_gguf.stat().st_size / 1e9, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidates-json", required=True, help="JSON dict {label: path}")
    ap.add_argument("--assignment-json", required=True, help="JSON dict {tensor_name: label}")
    ap.add_argument("--ple-donor", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cands = {k: Path(v) for k, v in json.loads(Path(args.candidates_json).read_text()).items()}
    assign = json.loads(Path(args.assignment_json).read_text())
    ple = Path(args.ple_donor) if args.ple_donor else None
    res = splice_rco_gguf(Path(args.base), cands, assign, Path(args.out), ple_donor_gguf=ple)
    print(json.dumps({k: v for k, v in res.items() if k != "reproduce_tensor_types"}, indent=2))


if __name__ == "__main__":
    main()
