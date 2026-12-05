"""Convert Qwen4-35B-A3B Infernix FP8 .ngram volume (20.48 GB) -> native IQ4_NL .ngram (11.70 GB / 10.90 GiB).

Halves Infernix Host RAM footprint for the 20.5B PLE n-gram table (-8.17 GiB / -42.9%) with zero
artifact rebuild: Infernix's ngram_volume.cpp auto-detects format_tag=2 (NgramRowFormat::Iq4Nl)
when passed via --ngram-volume. In the same streaming pass, collects 16-head PLE norm & sparsity
forensics across all 160,003,584 rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

NGRAM_MAGIC = b"NINFERNG"
NGRAM_VERSION = 1
NGRAM_BLOCK_BYTES = 4096
NGRAM_HEADER = struct.Struct("<8sIIQIIIQ16s")
NGRAM_SCALE = struct.Struct("<H")
NGRAM_FORMAT = struct.Struct("<H")
NGRAM_NVFP4_SCALE = struct.Struct("<I")
NGRAM_FORMAT_IQ4_NL = 2

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def bf16_uint16_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def read_ngram_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        raw = f.read(NGRAM_BLOCK_BYTES)
    magic, version, hbytes, rows, rbytes, per_blk, blk_bytes, blocks, vol_id = NGRAM_HEADER.unpack_from(raw, 0)
    if magic != NGRAM_MAGIC or version != NGRAM_VERSION:
        raise ValueError(f"{path}: invalid NINFERNG v1 header")
    (scale_bf16,) = NGRAM_SCALE.unpack_from(raw, NGRAM_HEADER.size)
    (fmt_tag,) = NGRAM_FORMAT.unpack_from(raw, NGRAM_HEADER.size + 2)
    (nvfp4_scale,) = NGRAM_NVFP4_SCALE.unpack_from(raw, NGRAM_HEADER.size + 4)
    return {
        "header_bytes": hbytes,
        "rows": rows,
        "row_bytes": rbytes,
        "rows_per_block": per_blk,
        "block_bytes": blk_bytes,
        "blocks": blocks,
        "volume_id": vol_id,
        "scale_bf16": scale_bf16,
        "scale_float": bf16_uint16_to_float(scale_bf16) if scale_bf16 else 0.0,
        "format_tag": fmt_tag,
        "nvfp4_scale": nvfp4_scale,
    }


def quantize_iq4_nl_blocks(x: torch.Tensor, kvals: torch.Tensor, *, refine_steps: int = 2) -> torch.Tensor:
    """Quantize float32 [N, 128] -> uint8 [N, 72] in exact ggml block_iq4_nl layout.

    Each 32-element block is 18 bytes: fp16 scale d (bytes 0..1), then 16 nibble bytes where
    low nibble = elements 0..15 and high nibble = elements 16..31 (matches llama.cpp & Infernix ggml.py).
    """
    n, width = x.shape
    if width % 32 != 0:
        raise ValueError(f"width={width} must be divisible by 32")
    n_blocks = width // 32
    xb = x.reshape(n, n_blocks, 32)

    max_abs = xb.abs().amax(dim=-1)  # [N, n_blocks]
    nonzero = max_abs > 0.0
    d = torch.where(nonzero, max_abs / 127.0, torch.ones_like(max_abs))

    # Iterative least-squares refinement of block scale d against fixed non-linear IQ4_NL grid
    for _ in range(refine_steps):
        inv_d = 1.0 / d.clamp_min(1e-30)
        scaled = xb * inv_d.unsqueeze(-1)  # [N, n_blocks, 32]
        idx = (scaled.unsqueeze(-1) - kvals).abs().argmin(dim=-1)  # [N, n_blocks, 32]
        kv = kvals[idx]
        denom = (kv * kv).sum(dim=-1).clamp_min(1e-30)
        d_new = (xb * kv).sum(dim=-1) / denom
        # Keep positive scale consistent with signed kvals; fall back to max_abs/127 on degenerate sign flip
        d = torch.where(nonzero & (d_new > 0.0), d_new, torch.where(nonzero, max_abs / 127.0, torch.ones_like(max_abs)))

    d_fp16 = torch.where(nonzero, d, torch.zeros_like(d)).to(torch.float16)
    d_eff = d_fp16.to(torch.float32)
    nonzero_eff = d_eff > 0.0
    inv_eff = torch.where(nonzero_eff, 1.0 / d_eff.clamp_min(1e-30), torch.zeros_like(d_eff))
    q = (xb * inv_eff.unsqueeze(-1)).unsqueeze(-1).sub(kvals).abs().argmin(dim=-1).to(torch.uint8)
    # Zero blocks encode scale=0.0 so any nibble dequantizes to exact 0.0; use 0 for cleanliness.
    q = torch.where(nonzero_eff.unsqueeze(-1), q, torch.zeros_like(q))

    qs = (q[..., :16] & 0x0F) | ((q[..., 16:] & 0x0F) << 4)  # [N, n_blocks, 16] uint8
    d_bytes = d_fp16.contiguous().view(torch.uint8).reshape(n, n_blocks, 2)
    packed = torch.cat([d_bytes, qs], dim=-1)  # [N, n_blocks, 18]
    return packed.reshape(n, n_blocks * 18)


def dequantize_iq4_nl_blocks(raw_u8: torch.Tensor, kvals: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch dequantizer matching Infernix tools/artifact/codecs/ggml.py."""
    n, row_bytes = raw_u8.shape
    n_blocks = row_bytes // 18
    b = raw_u8.reshape(n, n_blocks, 18)
    d = b[..., 0:2].contiguous().view(torch.float16).reshape(n, n_blocks, 1).to(torch.float32)
    qs = b[..., 2:18].to(torch.int64)
    lo = kvals[qs & 0x0F]
    hi = kvals[qs >> 4]
    vals = torch.cat([lo, hi], dim=-1) * d
    return vals.reshape(n, n_blocks * 32)


def convert_fp8_ngram_to_iq4_nl(
    src_path: Path,
    dst_path: Path,
    *,
    fp8_scale_override: float = 0.0,
    device: str = "cuda",
    blocks_per_chunk: int = 4096,
    forensics_out: Path | None = None,
) -> dict[str, Any]:
    hdr = read_ngram_header(src_path)
    rows = int(hdr["rows"])
    width = int(hdr["row_bytes"])
    in_rpb = int(hdr["rows_per_block"])
    if hdr["format_tag"] not in (0, 1) or width % 32 != 0:
        raise ValueError(f"Expected FP8 .ngram source (width % 32 == 0), got header={hdr}")

    fp8_scale = fp8_scale_override if fp8_scale_override > 0 else float(hdr["scale_float"])
    if fp8_scale <= 0.0:
        raise ValueError("Source FP8 .ngram has scale=0; pass --fp8-scale explicitly.")

    out_row_bytes = (width // 32) * 18
    out_rpb = NGRAM_BLOCK_BYTES // out_row_bytes
    out_blocks = (rows + out_rpb - 1) // out_rpb
    out_file_bytes = NGRAM_BLOCK_BYTES * (1 + out_blocks)
    vol_id = hashlib.blake2b(
        hdr["volume_id"] + b":iq4_nl_v1", digest_size=16
    ).digest()

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    kvals = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=dev)

    # 16 contiguous head buckets for forensics (8 bigram + 8 trigram)
    n_heads = 16
    head_edges = [round(i * rows / n_heads) for i in range(n_heads + 1)]
    head_l2_sum = np.zeros(n_heads, dtype=np.float64)
    head_l2_sq_sum = np.zeros(n_heads, dtype=np.float64)
    head_max_l2 = np.zeros(n_heads, dtype=np.float64)
    head_zero_rows = np.zeros(n_heads, dtype=np.int64)
    head_tiny_rows = np.zeros(n_heads, dtype=np.int64)  # L2 < 1e-3
    head_counts = np.zeros(n_heads, dtype=np.int64)

    mse_sum = 0.0
    var_sum = 0.0
    dot_sum = 0.0
    n_checked_rows = 0

    out_header = NGRAM_HEADER.pack(
        NGRAM_MAGIC,
        NGRAM_VERSION,
        NGRAM_BLOCK_BYTES,
        rows,
        out_row_bytes,
        out_rpb,
        NGRAM_BLOCK_BYTES,
        out_blocks,
        vol_id,
    )
    out_header += NGRAM_SCALE.pack(0)
    out_header += NGRAM_FORMAT.pack(NGRAM_FORMAT_IQ4_NL)
    out_header += NGRAM_NVFP4_SCALE.pack(0)
    out_header += bytes(NGRAM_BLOCK_BYTES - len(out_header))

    # Choose chunk size divisible by LCM(in_rpb, out_rpb) or just buffer rows cleanly across input/output blocks.
    in_blocks_per_read = max(1, (blocks_per_chunk * out_rpb) // in_rpb)
    t0 = time.time()
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()

    rows_read = 0
    rows_written = 0
    pending_out = bytearray()
    out_pad = bytes(NGRAM_BLOCK_BYTES - out_rpb * out_row_bytes)
    out_chunk_rows = out_rpb * 256  # flush every 256 4 KiB blocks (1 MiB)

    with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
        fin.seek(NGRAM_BLOCK_BYTES)
        fout.write(out_header)

        while rows_read < rows:
            rem_rows = rows - rows_read
            rem_in_blocks = (rem_rows + in_rpb - 1) // in_rpb
            read_blks = min(in_blocks_per_read, rem_in_blocks)
            buf = fin.read(read_blks * NGRAM_BLOCK_BYTES)
            if len(buf) != read_blks * NGRAM_BLOCK_BYTES:
                raise IOError(f"Unexpected EOF at row {rows_read}")

            arr = np.frombuffer(buf, dtype=np.uint8).reshape(read_blks, NGRAM_BLOCK_BYTES)
            row_u8 = arr[:, : in_rpb * width].reshape(read_blks * in_rpb, width)
            take = min(rem_rows, row_u8.shape[0])
            row_u8 = row_u8[:take].copy()

            # Decode FP8 E4M3FN -> FP32 on GPU
            fp8_t = torch.from_numpy(row_u8).to(dev, non_blocking=True).view(torch.float8_e4m3fn)
            x = fp8_t.to(torch.float32) * fp8_scale

            # Forensics: per-row L2 norms split by 16 equal-slice head buckets
            l2 = torch.linalg.vector_norm(x, dim=-1).cpu().numpy().astype(np.float64)
            r_start = rows_read
            r_end = rows_read + take
            for hi in range(n_heads):
                lo = max(r_start, head_edges[hi])
                hi_e = min(r_end, head_edges[hi + 1])
                if lo < hi_e:
                    sl = l2[lo - r_start : hi_e - r_start]
                    head_l2_sum[hi] += float(sl.sum())
                    head_l2_sq_sum[hi] += float((sl * sl).sum())
                    mval = float(sl.max())
                    if mval > head_max_l2[hi]:
                        head_max_l2[hi] = mval
                    head_zero_rows[hi] += int((sl == 0.0).sum())
                    head_tiny_rows[hi] += int((sl < 1e-3).sum())
                    head_counts[hi] += int(sl.size)

            packed = quantize_iq4_nl_blocks(x, kvals, refine_steps=2)

            # Sample reconstruction accuracy on 256 rows per chunk
            step = max(1, take // 256)
            xs = x[::step]
            xhat = dequantize_iq4_nl_blocks(packed[::step], kvals)
            diff = xs - xhat
            mse_sum += float((diff * diff).sum().item())
            var_sum += float((xs * xs).sum().item())
            dot_sum += float((xs * xhat).sum().item())
            n_checked_rows += int(xs.shape[0])

            pending_out.extend(packed.cpu().numpy().tobytes())
            rows_read += take

            # Emit whole 4 KiB blocks
            full_blocks = (len(pending_out) // out_row_bytes) // out_rpb
            if full_blocks > 0:
                emit_rows = full_blocks * out_rpb
                emit_bytes = emit_rows * out_row_bytes
                raw_emit = np.frombuffer(pending_out[:emit_bytes], dtype=np.uint8).reshape(
                    full_blocks, out_rpb * out_row_bytes
                )
                if out_pad:
                    blk_buf = np.zeros((full_blocks, NGRAM_BLOCK_BYTES), dtype=np.uint8)
                    blk_buf[:, : out_rpb * out_row_bytes] = raw_emit
                    fout.write(blk_buf.tobytes())
                else:
                    fout.write(raw_emit.tobytes())
                del pending_out[:emit_bytes]
                rows_written += emit_rows

            if rows_read == rows or (rows_read // 10_000_000) > ((rows_read - take) // 10_000_000):
                dt = time.time() - t0
                print(
                    f"[iq4nl-ngram] {rows_read:,}/{rows:,} rows ({100.0 * rows_read / rows:.1f}%) "
                    f"in {dt:.1f}s ({rows_read / max(dt, 1e-3) / 1e6:.2f}M rows/s)",
                    flush=True,
                )

        # Flush final partial block if any
        rem_out_rows = len(pending_out) // out_row_bytes
        if rem_out_rows > 0:
            blk = bytearray(NGRAM_BLOCK_BYTES)
            blk[: len(pending_out)] = pending_out
            fout.write(blk)
            rows_written += rem_out_rows
            pending_out.clear()

    if rows_written != rows:
        raise RuntimeError(f"Row count mismatch: wrote {rows_written}, expected {rows}")
    if tmp_path.stat().st_size != out_file_bytes:
        raise RuntimeError(f"File size mismatch: {tmp_path.stat().st_size} vs expected {out_file_bytes}")
    tmp_path.replace(dst_path)

    elapsed = time.time() - t0
    rel_rmse = float(np.sqrt(mse_sum / max(var_sum, 1e-30)))
    # Global cosine over sampled rows
    xhat_sq = max(var_sum + mse_sum - 2.0 * (var_sum - dot_sum), 1e-30)
    cos_sim = float(dot_sum / np.sqrt(max(var_sum, 1e-30) * max(dot_sum + mse_sum * 0.0 + var_sum - 2 * (var_sum - dot_sum) + mse_sum, 1e-30)))
    # Exact SNR in dB
    snr_db = float(10.0 * np.log10(max(var_sum, 1e-30) / max(mse_sum, 1e-30)))

    heads_summary = []
    for hi in range(n_heads):
        cnt = max(int(head_counts[hi]), 1)
        mean_l2 = head_l2_sum[hi] / cnt
        rms_l2 = float(np.sqrt(head_l2_sq_sum[hi] / cnt))
        heads_summary.append({
            "head_idx": hi,
            "kind": "bigram" if hi < 8 else "trigram",
            "rows": int(head_counts[hi]),
            "mean_l2": round(mean_l2, 6),
            "rms_l2": round(rms_l2, 6),
            "max_l2": round(float(head_max_l2[hi]), 6),
            "exact_zero_rows": int(head_zero_rows[hi]),
            "tiny_rows_lt_1e3": int(head_tiny_rows[hi]),
        })
    bigram_energy = float(head_l2_sq_sum[:8].sum())
    trigram_energy = float(head_l2_sq_sum[8:].sum())

    report = {
        "src_volume": src_path.name,
        "dst_volume": dst_path.name,
        "src_bytes": src_path.stat().st_size,
        "dst_bytes": out_file_bytes,
        "src_gib": round(src_path.stat().st_size / (1024**3), 3),
        "dst_gib": round(out_file_bytes / (1024**3), 3),
        "saved_gib": round((src_path.stat().st_size - out_file_bytes) / (1024**3), 3),
        "saved_pct": round(100.0 * (1.0 - out_file_bytes / src_path.stat().st_size), 2),
        "rows": rows,
        "width": width,
        "out_row_bytes": out_row_bytes,
        "out_rows_per_block": out_rpb,
        "out_blocks": out_blocks,
        "volume_id": vol_id.hex(),
        "fp8_scale_used": fp8_scale,
        "sampled_rows_checked": n_checked_rows,
        "rel_rmse": round(rel_rmse, 6),
        "snr_db": round(snr_db, 2),
        "elapsed_sec": round(elapsed, 1),
        "ple_16head_forensics": {
            "total_exact_zero_rows": int(head_zero_rows.sum()),
            "total_tiny_rows_lt_1e3": int(head_tiny_rows.sum()),
            "bigram_energy_fraction": round(bigram_energy / max(bigram_energy + trigram_energy, 1e-30), 4),
            "trigram_energy_fraction": round(trigram_energy / max(bigram_energy + trigram_energy, 1e-30), 4),
            "heads": heads_summary,
        },
    }
    if forensics_out is not None:
        forensics_out.parent.mkdir(parents=True, exist_ok=True)
        forensics_out.write_text(json.dumps(report, indent=2) + "\n")
    print("[iq4nl-ngram] DONE:", json.dumps({k: v for k, v in report.items() if k != "ple_16head_forensics"}, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Infernix FP8 .ngram volume -> IQ4_NL .ngram + 16-head forensics.")
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--fp8-scale", type=float, default=0.0, help="Override FP8 scale if header scale=0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    convert_fp8_ngram_to_iq4_nl(
        args.src,
        args.dst,
        fp8_scale_override=args.fp8_scale,
        device=args.device,
        forensics_out=args.report,
    )


if __name__ == "__main__":
    main()
