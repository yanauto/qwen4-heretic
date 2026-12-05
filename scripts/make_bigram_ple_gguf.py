"""Truncate a Qwen4 GGUF's 16-head PLE table (8 bigram + 8 trigram) to 8-head Bigram-Only PLE.

Runs in unmodified stock llama.cpp b13002 (src/models/qwen4exp.cpp:138-149, 200-218, 1371):
  - Keeps rows 0 .. (head_offsets[7] + head_vocab_sizes[7] - 1) verbatim (~80,001,792 rows, 8 bigram heads),
  - Appends 1 exact all-zero row at index `zero_row = bigram_rows` (fp16 scale d=0.0 -> exact 0.0 for Q4_0/IQ4_NL/Q2_0/Q1_0/Q8_0),
  - Patches ONLY elements 8..15 of `qwen4exp.ple.head_offsets` (= zero_row) and `qwen4exp.ple.head_vocab_sizes` (= 1)
    in-place inside the GGUF v3 KV metadata without changing KV byte length.
Halves PLE disk footprint (Q4_0: 11.52 GB -> 5.76 GB; Q1_0: 2.88 GB -> 1.44 GB) in ~10 seconds.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

TARGET_TENSOR = "per_layer_token_embd.weight"
KEY_OFFSETS = "qwen4exp.ple.head_offsets"
KEY_SIZES = "qwen4exp.ple.head_vocab_sizes"
DEFAULT_ALIGNMENT = 32

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# (name, block_elems, block_bytes) covering all Qwen4 GGUF tensor types in llama.cpp b13002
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


def _align_up(val: int, align: int) -> int:
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def _copy_exact(src_f, dst_f, nbytes: int, chunk_size: int = 16 * 1024 * 1024) -> None:
    rem = nbytes
    while rem > 0:
        buf = src_f.read(min(chunk_size, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF with {rem} bytes remaining")
        dst_f.write(buf)
        rem -= len(buf)


def truncate_ple_to_bigram(
    src_gguf: Path,
    dst_gguf: Path,
    *,
    keep_heads: int = 8,
) -> dict[str, Any]:
    t0 = time.time()
    file_size = src_gguf.stat().st_size
    with src_gguf.open("rb") as f:
        buf = bytearray(f.read(min(file_size, 64 * 1024 * 1024)))

    if buf[:4] != b"GGUF":
        raise ValueError(f"{src_gguf}: invalid GGUF magic")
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

    ver, n_tensors, n_kv = rd("<IQQ")
    kv_start = pos
    alignment = DEFAULT_ALIGNMENT

    arr_locs: dict[str, tuple[int, int, int]] = {}  # key -> (data_pos, atype, count)

    def skip_val(vtype: int, key_name: str = "") -> Any:
        nonlocal pos
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if vtype in fmts:
            return rd(fmts[vtype])[0]
        if vtype == 8:
            return rd_str()
        if vtype == 9:
            atype, count = rd("<IQ")
            if key_name in (KEY_OFFSETS, KEY_SIZES):
                arr_locs[key_name] = (pos, atype, count)
            if atype in _SCALAR_SIZES:
                pos += _SCALAR_SIZES[atype] * count
                return None
            for _ in range(count):
                skip_val(atype)
            return None
        raise ValueError(f"Unsupported GGUF metadata type {vtype}")

    for _ in range(n_kv):
        k = rd_str()
        (vt,) = rd("<I")
        v = skip_val(vt, k)
        if k == "general.alignment" and isinstance(v, int) and v > 0:
            alignment = v
    kv_end = pos

    if KEY_OFFSETS not in arr_locs or KEY_SIZES not in arr_locs:
        raise KeyError(f"Missing {KEY_OFFSETS} or {KEY_SIZES} in {src_gguf}")

    off_pos, off_type, off_cnt = arr_locs[KEY_OFFSETS]
    sz_pos, sz_type, sz_cnt = arr_locs[KEY_SIZES]
    if off_type != 10 or sz_type != 10 or off_cnt != sz_cnt or keep_heads >= off_cnt:
        raise ValueError(f"Unexpected PLE head array metadata: off=({off_type},{off_cnt}), sz=({sz_type},{sz_cnt})")

    offsets = list(struct.unpack_from(f"<{off_cnt}Q", buf, off_pos))
    sizes = list(struct.unpack_from(f"<{sz_cnt}Q", buf, sz_pos))

    bigram_rows = max(offsets[h] + sizes[h] for h in range(keep_heads))
    zero_row_idx = bigram_rows
    new_rows = bigram_rows + 1

    new_offsets = offsets[:keep_heads] + [zero_row_idx] * (off_cnt - keep_heads)
    new_sizes = sizes[:keep_heads] + [1] * (sz_cnt - keep_heads)
    struct.pack_into(f"<{off_cnt}Q", buf, off_pos, *new_offsets)
    struct.pack_into(f"<{sz_cnt}Q", buf, sz_pos, *new_sizes)
    kv_bytes = bytes(buf[kv_start:kv_end])

    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        name = rd_str()
        (ndims,) = rd("<I")
        dims = list(rd(f"<{ndims}Q"))
        ttype, offset = rd("<IQ")
        if ttype not in GGML_TYPES:
            raise ValueError(f"Unknown ggml_type {ttype} for tensor {name}")
        tname, blk, bpb = GGML_TYPES[ttype]
        nel = 1
        for d in dims:
            nel *= d
        nbytes = (nel // blk) * bpb
        tensors.append({
            "name": name,
            "dims": dims,
            "ttype": ttype,
            "tname": tname,
            "blk": blk,
            "bpb": bpb,
            "offset": offset,
            "nbytes": nbytes,
        })
    src_data_start = _align_up(pos, alignment)

    # Recompute tensor table with truncated PLE rows [width, new_rows]
    ple_info: dict[str, Any] = {}
    new_tensors: list[dict[str, Any]] = []
    cur_off = 0
    for t in tensors:
        cur_off = _align_up(cur_off, alignment)
        if t["name"] == TARGET_TENSOR:
            width, orig_rows = t["dims"][0], t["dims"][1]
            row_bytes = (width // t["blk"]) * t["bpb"]
            copy_bytes = bigram_rows * row_bytes
            new_nbytes = new_rows * row_bytes
            ple_info = {
                "orig_rows": orig_rows,
                "new_rows": new_rows,
                "bigram_rows": bigram_rows,
                "zero_row_idx": zero_row_idx,
                "ple_type": t["tname"],
                "row_bytes": row_bytes,
                "orig_ple_gb": round(t["nbytes"] / 1e9, 3),
                "new_ple_gb": round(new_nbytes / 1e9, 3),
            }
            new_tensors.append({
                **t,
                "dims": [width, new_rows],
                "new_offset": cur_off,
                "copy_bytes": copy_bytes,
                "pad_zero_bytes": row_bytes,
                "new_nbytes": new_nbytes,
            })
            cur_off += new_nbytes
        else:
            new_tensors.append({
                **t,
                "new_offset": cur_off,
                "copy_bytes": t["nbytes"],
                "pad_zero_bytes": 0,
                "new_nbytes": t["nbytes"],
            })
            cur_off += t["nbytes"]

    if not ple_info:
        raise KeyError(f"Tensor {TARGET_TENSOR} not found in {src_gguf}")

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", ver, n_tensors, n_kv)
    header += kv_bytes
    for nt in new_tensors:
        nb = nt["name"].encode("utf-8")
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(nt["dims"]))
        header += struct.pack(f"<{len(nt['dims'])}Q", *nt["dims"])
        header += struct.pack("<IQ", nt["ttype"], nt["new_offset"])
    dst_data_start = _align_up(len(header), alignment)
    header += bytes(dst_data_start - len(header))

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_gguf.with_name(dst_gguf.name + ".tmp")
    with src_gguf.open("rb") as fin, tmp.open("wb") as fout:
        fout.write(header)
        written_data = 0
        for nt in new_tensors:
            if nt["new_offset"] > written_data:
                fout.write(bytes(nt["new_offset"] - written_data))
                written_data = nt["new_offset"]
            fin.seek(src_data_start + nt["offset"])
            _copy_exact(fin, fout, nt["copy_bytes"])
            if nt["pad_zero_bytes"] > 0:
                fout.write(bytes(nt["pad_zero_bytes"]))
            written_data += nt["new_nbytes"]
    tmp.replace(dst_gguf)

    elapsed = time.time() - t0
    out_summary = {
        "src_gguf": src_gguf.name,
        "dst_gguf": dst_gguf.name,
        "keep_heads": keep_heads,
        "total_heads": off_cnt,
        "src_total_gb": round(file_size / 1e9, 3),
        "dst_total_gb": round(dst_gguf.stat().st_size / 1e9, 3),
        "saved_gb": round((file_size - dst_gguf.stat().st_size) / 1e9, 3),
        **ple_info,
        "elapsed_sec": round(elapsed, 2),
    }
    print("[bigram-ple] DONE:", json.dumps(out_summary, indent=2), flush=True)
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Truncate Qwen4 GGUF PLE table from 16 heads to 8 bigram-only heads.")
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--keep-heads", type=int, default=8)
    args = ap.parse_args()
    truncate_ple_to_bigram(args.src, args.dst, keep_heads=args.keep_heads)


if __name__ == "__main__":
    main()
