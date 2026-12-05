"""Pure-binary unit test for gguf_swap_ple.py (zero model loading, runs locally in <0.1s)."""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import inspect_gguf
from gguf_swap_ple import _align_up, extract_tensor_gguf, parse_gguf_layout, swap_ple_tensor


def _write_synth_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], align: int = 32) -> None:
    hdr = bytearray()
    hdr.extend(b"GGUF")
    # 2 KV entries: general.architecture (str) and general.alignment (uint32)
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), 2))
    for k, vt, val in [
        ("general.architecture", 8, b"qwen4exp"),
        ("general.alignment", 4, align),
    ]:
        kb = k.encode()
        hdr.extend(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt))
        if vt == 8:
            hdr.extend(struct.pack("<Q", len(val)) + val)
        else:
            hdr.extend(struct.pack("<I", val))

    off = 0
    offsets = []
    for name, dims, ttype, payload in tensors:
        off = _align_up(off, align)
        offsets.append(off)
        nb = name.encode()
        hdr.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", ttype, off))
        off += len(payload)

    data_start = _align_up(len(hdr), align)
    hdr.extend(b"\x00" * (data_start - len(hdr)))

    with path.open("wb") as f:
        f.write(hdr)
        cur = 0
        for (_, _, _, payload), t_off in zip(tensors, offsets):
            if t_off > cur:
                f.write(b"\x00" * (t_off - cur))
                cur = t_off
            f.write(payload)
            cur += len(payload)


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        base_p = tdp / "base.gguf"
        donor_p = tdp / "donor.gguf"
        out_p = tdp / "out.gguf"

        # 3 tensors: output (F32, 32 elems=128B), per_layer_token_embd (dims [128, 4] = 512 elems),
        # and blk.0.ffn_down_exps (BF16, 64 elems=128B).
        t0_bytes = bytes(range(128))
        # Q4_0: 512/32 = 16 blocks * 18B = 288B
        ple_q4_bytes = bytes((i * 7) % 256 for i in range(288))
        # Q2_0 (type 42): 512/64 = 8 blocks * 18B = 144B
        ple_q2_bytes = bytes((i * 13 + 5) % 256 for i in range(144))
        t2_bytes = bytes((255 - i) % 256 for i in range(128))

        _write_synth_gguf(
            base_p,
            [
                ("output.weight", [32], 0, t0_bytes),
                ("per_layer_token_embd.weight", [128, 4], 2, ple_q4_bytes),
                ("blk.0.ffn_down_exps.weight", [64], 30, t2_bytes),
            ],
        )
        _write_synth_gguf(
            donor_p,
            [
                ("output.weight", [32], 0, bytes(128)),
                ("per_layer_token_embd.weight", [128, 4], 42, ple_q2_bytes),
            ],
        )

        # First extract 1-tensor donor GGUF, then splice into base
        compact_donor = tdp / "ple_only_q2_0.gguf"
        ext = extract_tensor_gguf(donor_p, compact_donor)
        assert ext["type"] == "Q2_0" and ext["bytes"] == 144, ext

        res = swap_ple_tensor(base_p, compact_donor, out_p)
        assert res["new_type"] == "Q2_0", res
        assert res["new_tensor_bytes"] == 144, res

        meta = inspect_gguf(out_p)
        assert meta["n_tensors"] == 3
        assert meta["ple_type"] == "Q2_0"

        layout = parse_gguf_layout(out_p)
        by_name = {t["name"]: t for t in layout["tensors"]}
        raw = out_p.read_bytes()
        ds = layout["data_start"]

        def get_bytes(name: str) -> bytes:
            t = by_name[name]
            assert (ds + t["offset"]) % 32 == 0, f"{name} unaligned!"
            return raw[ds + t["offset"] : ds + t["offset"] + t["nbytes"]]

        assert get_bytes("output.weight") == t0_bytes, "output.weight corrupted!"
        assert get_bytes("per_layer_token_embd.weight") == ple_q2_bytes, "PLE payload mismatch!"
        assert get_bytes("blk.0.ffn_down_exps.weight") == t2_bytes, "blk.0.ffn_down_exps corrupted!"

        print("PASS test_swap_ple_local: bit-exact non-PLE preservation + Q4_0->Q2_0 PLE splice + 32B alignment verified!")


if __name__ == "__main__":
    main()
