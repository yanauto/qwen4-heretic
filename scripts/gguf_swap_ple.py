"""Fast, bit-exact GGUF v3 PLE (`per_layer_token_embd.weight`) tensor splicer.

Replaces ONLY `per_layer_token_embd.weight` (its ggml_type, dimensions, and raw aligned bytes)
in `base_gguf` with the tensor from `donor_gguf`, copying all KV metadata and every other
tensor's bytes verbatim with strict GGUF v3 alignment.

This enables:
1. Controlled 6-point PLE compression sweeps (Q8_0 / Q4_0 / IQ4_NL / MXFP4 / Q2_0 / Q1_0)
   with BIT-EXACT identical non-PLE weights in ~8 seconds per swap instead of re-running
   35-minute imatrix MoE quantization 6 times.
2. Instant PLE swapping onto any UD-GGUF architecture after quantizing its MoE layers once.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import GGML_TYPES, _SCALAR_SIZES

TARGET_TENSOR = "per_layer_token_embd.weight"
DEFAULT_ALIGNMENT = 32


def _align_up(val: int, align: int) -> int:
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def parse_gguf_layout(path: Path) -> dict[str, Any]:
    """Parse exact GGUF v3 header, KV byte span, alignment, tensor descriptors, and data_start."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        # Read generous header window (up to 64 MiB; typical Qwen4 header is ~12 MiB due to 248K vocab)
        buf = f.read(min(file_size, 64 * 1024 * 1024))

    if buf[:4] != b"GGUF":
        raise ValueError(f"{path}: invalid magic {buf[:4]!r}")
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

    def rd_val(vtype: int) -> Any:
        nonlocal pos
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if vtype in fmts:
            return rd(fmts[vtype])[0]
        if vtype == 8:
            return rd_str()
        if vtype == 9:
            atype, count = rd("<IQ")
            if atype in _SCALAR_SIZES:
                pos += _SCALAR_SIZES[atype] * count
                return None
            for _ in range(count):
                rd_val(atype)
            return None
        raise ValueError(f"Unsupported GGUF metadata type {vtype}")

    ver, n_tensors, n_kv = rd("<IQQ")
    if ver < 2:
        raise ValueError(f"Unsupported GGUF version {ver}")

    kv_start = pos
    alignment = DEFAULT_ALIGNMENT
    for _ in range(n_kv):
        k = rd_str()
        (vt,) = rd("<I")
        v = rd_val(vt)
        if k == "general.alignment" and isinstance(v, int) and v > 0:
            alignment = v
    kv_end = pos

    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        name = rd_str()
        (ndims,) = rd("<I")
        dims = list(rd(f"<{ndims}Q"))
        ttype, offset = rd("<IQ")
        if ttype not in GGML_TYPES:
            raise ValueError(f"{path}: unknown ggml_type {ttype} for tensor {name}")
        tname, blk, bpb = GGML_TYPES[ttype]
        nel = 1
        for d in dims:
            nel *= d
        assert nel % blk == 0, f"{name}: nel={nel} not divisible by block_size={blk}"
        nbytes = (nel // blk) * bpb
        tensors.append(
            {
                "name": name,
                "dims": dims,
                "ttype": ttype,
                "tname": tname,
                "offset": offset,
                "nbytes": nbytes,
            }
        )

    data_start = _align_up(pos, alignment)
    return {
        "path": path,
        "version": ver,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "kv_bytes": buf[kv_start:kv_end],
        "tensors": tensors,
        "data_start": data_start,
    }


def _copy_exact(src_f, dst_f, nbytes: int, chunk_size: int = 16 * 1024 * 1024) -> None:
    rem = nbytes
    while rem > 0:
        buf = src_f.read(min(chunk_size, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF with {rem} bytes remaining")
        dst_f.write(buf)
        rem -= len(buf)


def swap_ple_tensor(
    base_gguf: Path,
    donor_gguf: Path,
    out_gguf: Path,
    tensor_name: str = TARGET_TENSOR,
) -> dict[str, Any]:
    base = parse_gguf_layout(base_gguf)
    donor = parse_gguf_layout(donor_gguf)

    donor_map = {t["name"]: t for t in donor["tensors"]}
    if tensor_name not in donor_map:
        raise KeyError(f"Donor {donor_gguf} does not contain tensor {tensor_name}")
    donor_t = donor_map[tensor_name]

    found = False
    new_tensors: list[dict[str, Any]] = []
    cur_off = 0
    align = base["alignment"]

    for t in base["tensors"]:
        cur_off = _align_up(cur_off, align)
        if t["name"] == tensor_name:
            found = True
            if t["dims"] != donor_t["dims"]:
                raise ValueError(f"Shape mismatch for {tensor_name}: base={t['dims']} vs donor={donor_t['dims']}")
            new_tensors.append(
                {
                    "name": t["name"],
                    "dims": list(donor_t["dims"]),
                    "ttype": donor_t["ttype"],
                    "tname": donor_t["tname"],
                    "offset": cur_off,
                    "nbytes": donor_t["nbytes"],
                    "source": "donor",
                    "src_abs_off": donor["data_start"] + donor_t["offset"],
                }
            )
            cur_off += donor_t["nbytes"]
        else:
            new_tensors.append(
                {
                    "name": t["name"],
                    "dims": list(t["dims"]),
                    "ttype": t["ttype"],
                    "tname": t["tname"],
                    "offset": cur_off,
                    "nbytes": t["nbytes"],
                    "source": "base",
                    "src_abs_off": base["data_start"] + t["offset"],
                }
            )
            cur_off += t["nbytes"]

    if not found:
        raise KeyError(f"Base {base_gguf} does not contain tensor {tensor_name}")

    # Assemble header in memory
    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", base["version"], base["n_tensors"], base["n_kv"]))
    hdr.extend(base["kv_bytes"])
    for nt in new_tensors:
        name_b = nt["name"].encode("utf-8")
        hdr.extend(struct.pack("<Q", len(name_b)))
        hdr.extend(name_b)
        hdr.extend(struct.pack("<I", len(nt["dims"])))
        for d in nt["dims"]:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", nt["ttype"], nt["offset"]))

    new_data_start = _align_up(len(hdr), align)
    hdr.extend(b"\x00" * (new_data_start - len(hdr)))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    try:
        with base_gguf.open("rb") as fb, donor_gguf.open("rb") as fd, tmp_out.open("wb") as fo:
            fo.write(hdr)
            written = 0
            for nt in new_tensors:
                pad = nt["offset"] - written
                if pad > 0:
                    fo.write(b"\x00" * pad)
                    written += pad
                src_f = fd if nt["source"] == "donor" else fb
                src_f.seek(nt["src_abs_off"])
                _copy_exact(src_f, fo, nt["nbytes"])
                written += nt["nbytes"]
        shutil.move(str(tmp_out), str(out_gguf))
    finally:
        tmp_out.unlink(missing_ok=True)

    return {
        "out_gguf": str(out_gguf),
        "out_bytes": out_gguf.stat().st_size,
        "replaced_tensor": tensor_name,
        "new_type": donor_t["tname"],
        "new_tensor_bytes": donor_t["nbytes"],
    }


def extract_tensor_gguf(
    src_gguf: Path,
    out_gguf: Path,
    tensor_name: str = TARGET_TENSOR,
) -> dict[str, Any]:
    """Extract a single tensor into a compact valid GGUF v3 donor file (saves 38+ GB disk)."""
    src = parse_gguf_layout(src_gguf)
    tmap = {t["name"]: t for t in src["tensors"]}
    if tensor_name not in tmap:
        raise KeyError(f"{src_gguf} does not contain tensor {tensor_name}")
    t = tmap[tensor_name]
    align = src["alignment"]

    hdr = bytearray()
    hdr.extend(b"GGUF")
    # Minimal 1-KV header (general.alignment)
    hdr.extend(struct.pack("<IQQ", src["version"], 1, 1))
    kb = b"general.alignment"
    hdr.extend(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, align))

    nb = t["name"].encode("utf-8")
    hdr.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"])))
    for d in t["dims"]:
        hdr.extend(struct.pack("<Q", d))
    hdr.extend(struct.pack("<IQ", t["ttype"], 0))

    data_start = _align_up(len(hdr), align)
    hdr.extend(b"\x00" * (data_start - len(hdr)))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_gguf.with_suffix(".gguf.tmp")
    try:
        with src_gguf.open("rb") as fs, tmp_out.open("wb") as fo:
            fo.write(hdr)
            fs.seek(src["data_start"] + t["offset"])
            _copy_exact(fs, fo, t["nbytes"])
        shutil.move(str(tmp_out), str(out_gguf))
    finally:
        tmp_out.unlink(missing_ok=True)
    return {"donor_gguf": str(out_gguf), "type": t["tname"], "bytes": t["nbytes"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--donor")
    ap.add_argument("--extract-from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensor", default=TARGET_TENSOR)
    args = ap.parse_args()
    if args.extract_from:
        res = extract_tensor_gguf(Path(args.extract_from), Path(args.out), args.tensor)
    else:
        assert args.base and args.donor, "Provide --base and --donor (or --extract-from)"
        res = swap_ple_tensor(Path(args.base), Path(args.donor), Path(args.out), args.tensor)
    print(res)


if __name__ == "__main__":
    main()
