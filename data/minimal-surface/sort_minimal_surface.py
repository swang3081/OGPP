#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sort minimal_surface_batch.npz using Hilbert curve ordering.

Applies Hilbert sorting to:
- edge_points: (50000, 256, 2) -> sort 256 points per sample
- anchors: (50000, 3, 2) -> sort 3 points per sample
"""
import argparse
import os
import numpy as np
from tqdm import tqdm
from numba import njit, prange


# ----------------------------
# Hilbert implementation
# ----------------------------
@njit
def _hilbert_index(x, y, p_bits):
    index = 0
    n = 1 << p_bits
    s = n >> 1
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        index += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = n - 1 - x
                y = n - 1 - y
            # swap
            tmp = x
            x = y
            y = tmp
        s >>= 1
    return index


@njit(parallel=True)
def _hilbert_indices_int(coords, p_bits):
    N = coords.shape[0]
    out = np.empty(N, dtype=np.int64)
    for i in prange(N):
        out[i] = _hilbert_index(coords[i, 0], coords[i, 1], p_bits)
    return out


def hilbert_sort_xy_numba(xy, p_bits=10):
    """
    Sort (N, 2) points by Hilbert curve distance.

    Steps:
      1) min-max normalize to [0, 1]
      2) quantize to integer grid [0, 2^p-1]
      3) compute Hilbert distance and sort
    """
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"Expect (N, 2), got {xy.shape}")

    # Normalize
    xy = xy.astype(np.float64, copy=False)
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span = xy_max - xy_min
    # Handle degenerate dimensions
    span[span == 0.0] = 1.0
    xy_norm = (xy - xy_min) / span

    grid_max = (1 << p_bits) - 1
    coords = np.floor(xy_norm * grid_max + 1e-12).astype(np.int64)
    coords = np.clip(coords, 0, grid_max)

    dists = _hilbert_indices_int(coords, p_bits)
    order = np.argsort(dists, kind="mergesort")  # stable sort
    return xy[order]


def sort_minimal_surface_npz(input_npz, output_npz, p_bits=10):
    """
    Sort edge_points and anchors using Hilbert curve.
    """
    print(f"Loading {input_npz}...")
    z = np.load(input_npz, allow_pickle=True)

    edge_points = z["edge_points"]  # (B, N, 2)
    anchors = z["anchors"]  # (B, 3, 2)

    print(f"  edge_points: {edge_points.shape}, dtype={edge_points.dtype}")
    print(f"  anchors: {anchors.shape}, dtype={anchors.dtype}")

    B, N, D = edge_points.shape
    _, M, _ = anchors.shape

    # Warm up numba JIT
    _ = hilbert_sort_xy_numba(np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64), p_bits=p_bits)

    # Sort edge_points
    out_edge_points = np.empty_like(edge_points, dtype=np.float64)
    print(f"\nSorting edge_points ({B} samples, {N} points each)...")
    for b in tqdm(range(B), desc=f"Hilbert sorting edge_points (p={p_bits})"):
        xy = edge_points[b]
        if not np.isfinite(xy).all():
            raise ValueError(f"Non-finite values in edge_points[b={b}]")
        out_edge_points[b] = hilbert_sort_xy_numba(xy, p_bits=p_bits)

    # Sort anchors
    out_anchors = np.empty_like(anchors, dtype=np.float64)
    print(f"\nSorting anchors ({B} samples, {M} points each)...")
    for b in tqdm(range(B), desc=f"Hilbert sorting anchors (p={p_bits})"):
        xy = anchors[b]
        if not np.isfinite(xy).all():
            raise ValueError(f"Non-finite values in anchors[b={b}]")
        out_anchors[b] = hilbert_sort_xy_numba(xy, p_bits=p_bits)

    # Save
    print(f"\nSaving to {output_npz}...")
    np.savez_compressed(
        output_npz,
        edge_points=out_edge_points.astype(edge_points.dtype, copy=False),
        anchors=out_anchors.astype(anchors.dtype, copy=False),
    )
    print(f"Done!")


def main():
    parser = argparse.ArgumentParser(description="Sort minimal surface NPZ using Hilbert curve")
    parser.add_argument("--input_npz", type=str,
                        default="minimal_surface_batch.npz",
                        help="Input NPZ file")
    parser.add_argument("--output_npz", type=str, default=None,
                        help="Output NPZ file (default: add _hilbert_sorted suffix)")
    parser.add_argument("--p-bits", type=int, default=10,
                        help="Hilbert quantization bits (default: 10)")
    args = parser.parse_args()

    inp = args.input_npz
    out = args.output_npz or os.path.splitext(inp)[0] + f"_hilbert_sorted_p{args.p_bits}.npz"

    sort_minimal_surface_npz(inp, out, p_bits=args.p_bits)
    print(f"\n[OK] Saved sorted data to: {out}")


if __name__ == "__main__":
    main()
