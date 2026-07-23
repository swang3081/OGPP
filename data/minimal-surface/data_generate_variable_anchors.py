#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Batch generation of minimal surface with VARIABLE anchor counts (3-8).

Output format:
- anchors: (N, max_anchors, 2) - padded with NaN for unused slots
- edge_points: (N, n_edge_points, 2)
- n_anchors: (N,) - actual anchor count per sample
"""

import numpy as np
import sys
import argparse
from typing import Tuple
from multiprocessing import Pool, cpu_count
from functools import partial

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def get_progress_bar(iterable, desc="Processing", total=None, show_progress=True):
    """Get appropriate progress bar."""
    if not show_progress:
        return iterable
    if HAS_TQDM:
        return tqdm(iterable, desc=desc, total=total)

    # Simple fallback
    def simple_progress(iterable, desc, total):
        for i, item in enumerate(iterable):
            if (i + 1) % 1000 == 0 or i == 0:
                print(f"\r{desc}: {i+1}/{total} ({100*(i+1)/total:.1f}%)", end="", flush=True)
            yield item
        print()
    return simple_progress(iterable, desc, total)


def compute_arc_params_approximate(p1: np.ndarray, p2: np.ndarray, bulge_factor: float,
                                    centroid: np.ndarray) -> dict:
    """
    Compute arc parameters using APPROXIMATE method (uniform h/L ratio).

    This matches _init_multi_points_approximate in minimal_surface_init.py:
    - h = bulge_factor * edge_len (bulge height proportional to edge length)
    - R = (L²/4 + h²) / (2h) (radius computed per-edge)

    Args:
        p1, p2: Edge endpoints
        bulge_factor: Ratio of bulge height to edge length (can be negative for concave)
        centroid: Centroid of the polygon (to determine bulge direction)
    """
    L = np.linalg.norm(p2 - p1)
    mid = (p1 + p2) / 2
    edge_vec = p2 - p1

    if L < 1e-6 or abs(bulge_factor) < 1e-10:
        return {'p1': p1, 'p2': p2, 'is_straight': True, 'arc_length': L}

    # Perpendicular direction - determine inward vs outward
    perp = np.array([-edge_vec[1], edge_vec[0]]) / L
    if np.dot(perp, centroid - mid) < 0:
        perp = -perp
    # Now perp points TOWARDS centroid (inward)

    # Bulge height proportional to edge length (approximate method)
    h = abs(bulge_factor) * L

    if h < 1e-3:
        return {'p1': p1, 'p2': p2, 'is_straight': True, 'arc_length': L}

    # Compute radius from h and L: R = (L²/4 + h²) / (2h)
    R = (L * L / 4 + h * h) / (2 * h + 1e-10)

    if bulge_factor >= 0:
        # Convex: center towards centroid (along +perp), arc bulges away
        arc_center = mid + perp * (R - h)
        bulge_point = mid - perp * h  # Bulge away from centroid
    else:
        # Concave: center away from centroid (along -perp), arc bulges towards centroid
        perp_out = -perp  # Points outward
        arc_center = mid + perp_out * (R - h)
        bulge_point = mid - perp_out * h  # Bulge towards centroid

    theta1 = np.arctan2(p1[1] - arc_center[1], p1[0] - arc_center[0])
    theta2 = np.arctan2(p2[1] - arc_center[1], p2[0] - arc_center[0])
    theta_bulge = np.arctan2(bulge_point[1] - arc_center[1], bulge_point[0] - arc_center[0])

    theta1 = theta1 % (2 * np.pi)
    theta2 = theta2 % (2 * np.pi)
    theta_bulge = theta_bulge % (2 * np.pi)

    def angle_between_ccw(start, end):
        return (end - start) % (2 * np.pi)

    ccw_to_bulge = angle_between_ccw(theta1, theta_bulge)
    ccw_to_end = angle_between_ccw(theta1, theta2)

    if ccw_to_bulge < ccw_to_end:
        arc_angle = ccw_to_end
        clockwise = False
    else:
        arc_angle = (2 * np.pi - ccw_to_end)
        clockwise = True

    arc_length = R * arc_angle

    return {
        'p1': p1, 'p2': p2,
        'center': arc_center, 'radius': R,
        'theta1': theta1, 'theta2': theta2,
        'arc_angle': arc_angle, 'clockwise': clockwise,
        'arc_length': arc_length, 'is_straight': False
    }


def compute_arc_params_analytic(p1: np.ndarray, p2: np.ndarray, kappa: float,
                                centroid: np.ndarray) -> dict:
    """
    Compute arc parameters using ANALYTIC method (uniform kappa on all edges).

    This matches _init_multi_points_analytic in minimal_surface_init.py:
    - R = 1/|kappa| (same radius for all edges)
    - h = R - sqrt(R² - L²/4) (bulge height varies by edge length)
    """
    L = np.linalg.norm(p2 - p1)
    mid = (p1 + p2) / 2
    edge_vec = p2 - p1

    if L < 1e-6 or abs(kappa) < 1e-10:
        return {'p1': p1, 'p2': p2, 'is_straight': True, 'arc_length': L}

    perp = np.array([-edge_vec[1], edge_vec[0]]) / L
    if np.dot(perp, centroid - mid) < 0:
        perp = -perp

    R = 1.0 / abs(kappa)
    if L > 2 * R:
        return {'p1': p1, 'p2': p2, 'is_straight': True, 'arc_length': L}

    h = R - np.sqrt(R*R - L*L/4)

    if kappa > 0:
        arc_center = mid + perp * (R - h)
        bulge_point = mid - perp * h
    else:
        arc_center = mid - perp * (R - h)
        bulge_point = mid + perp * h

    theta1 = np.arctan2(p1[1] - arc_center[1], p1[0] - arc_center[0])
    theta2 = np.arctan2(p2[1] - arc_center[1], p2[0] - arc_center[0])
    theta_bulge = np.arctan2(bulge_point[1] - arc_center[1], bulge_point[0] - arc_center[0])

    theta1 = theta1 % (2 * np.pi)
    theta2 = theta2 % (2 * np.pi)
    theta_bulge = theta_bulge % (2 * np.pi)

    def angle_between_ccw(start, end):
        return (end - start) % (2 * np.pi)

    ccw_to_bulge = angle_between_ccw(theta1, theta_bulge)
    ccw_to_end = angle_between_ccw(theta1, theta2)

    if ccw_to_bulge < ccw_to_end:
        arc_angle = ccw_to_end
        clockwise = False
    else:
        arc_angle = (2 * np.pi - ccw_to_end)
        clockwise = True

    arc_length = R * arc_angle

    return {
        'p1': p1, 'p2': p2,
        'center': arc_center, 'radius': R,
        'theta1': theta1, 'theta2': theta2,
        'arc_angle': arc_angle, 'clockwise': clockwise,
        'arc_length': arc_length, 'is_straight': False
    }


def sample_arc_points(arc_params: dict, n_points: int) -> np.ndarray:
    """Sample n_points uniformly along an arc."""
    if arc_params['is_straight']:
        t = np.linspace(0, 1, n_points)
        p1, p2 = arc_params['p1'], arc_params['p2']
        return p1 + t[:, None] * (p2 - p1)

    center = arc_params['center']
    R = arc_params['radius']
    theta1 = arc_params['theta1']
    arc_angle = arc_params['arc_angle']
    clockwise = arc_params['clockwise']

    if clockwise:
        thetas = theta1 - np.linspace(0, arc_angle, n_points)
    else:
        thetas = theta1 + np.linspace(0, arc_angle, n_points)

    points = np.zeros((n_points, 2))
    points[:, 0] = center[0] + R * np.cos(thetas)
    points[:, 1] = center[1] + R * np.sin(thetas)

    return points


def sample_edge_points_approximate(ordered_points: np.ndarray, bulge_factor: float,
                                    n_samples: int = 256) -> np.ndarray:
    """
    Sample edge points using APPROXIMATE method (uniform h/L ratio).
    """
    n_points = len(ordered_points)
    centroid = ordered_points.mean(axis=0)

    arc_params_list = []
    total_length = 0
    for i in range(n_points):
        p1 = ordered_points[i]
        p2 = ordered_points[(i + 1) % n_points]
        params = compute_arc_params_approximate(p1, p2, bulge_factor, centroid)
        arc_params_list.append(params)
        total_length += params['arc_length']

    samples_per_edge = []
    remaining = n_samples
    for i, params in enumerate(arc_params_list):
        if i == len(arc_params_list) - 1:
            n = remaining
        else:
            n = max(1, int(round(n_samples * params['arc_length'] / total_length)))
            n = min(n, remaining - (len(arc_params_list) - i - 1))
        samples_per_edge.append(n)
        remaining -= n

    all_points = []
    for params, n in zip(arc_params_list, samples_per_edge):
        if n > 0:
            points = sample_arc_points(params, n + 1)[:-1]
            all_points.append(points)

    result = np.concatenate(all_points, axis=0)

    if len(result) < n_samples:
        pad = np.tile(result[-1:], (n_samples - len(result), 1))
        result = np.concatenate([result, pad], axis=0)
    elif len(result) > n_samples:
        result = result[:n_samples]

    return result


def sample_edge_points_analytic(ordered_points: np.ndarray, kappa: float,
                                n_samples: int = 256) -> np.ndarray:
    """
    Sample edge points using ANALYTIC method (uniform kappa on all edges).
    """
    n_points = len(ordered_points)
    centroid = ordered_points.mean(axis=0)

    arc_params_list = []
    total_length = 0
    for i in range(n_points):
        p1 = ordered_points[i]
        p2 = ordered_points[(i + 1) % n_points]
        params = compute_arc_params_analytic(p1, p2, kappa, centroid)
        arc_params_list.append(params)
        total_length += params['arc_length']

    samples_per_edge = []
    remaining = n_samples
    for i, params in enumerate(arc_params_list):
        if i == len(arc_params_list) - 1:
            n = remaining
        else:
            n = max(1, int(round(n_samples * params['arc_length'] / total_length)))
            n = min(n, remaining - (len(arc_params_list) - i - 1))
        samples_per_edge.append(n)
        remaining -= n

    all_points = []
    for params, n in zip(arc_params_list, samples_per_edge):
        if n > 0:
            points = sample_arc_points(params, n + 1)[:-1]
            all_points.append(points)

    result = np.concatenate(all_points, axis=0)

    if len(result) < n_samples:
        pad = np.tile(result[-1:], (n_samples - len(result), 1))
        result = np.concatenate([result, pad], axis=0)
    elif len(result) > n_samples:
        result = result[:n_samples]

    return result


def kappa_to_bulge_factor(kappa: float, edge_lengths: np.ndarray) -> float:
    """
    Convert kappa (from approximate method) back to bulge_factor.

    In approximate method:
        avg_L = mean(edge_lengths)
        h = bulge_factor * avg_L
        R = (avg_L²/4 + h²) / (2h)
        kappa = 1/R (or -1/R for concave)

    Reverse: given kappa and avg_L, solve for bulge_factor.
    """
    if abs(kappa) < 1e-10:
        return 0.0

    avg_L = np.mean(edge_lengths)
    R = 1.0 / abs(kappa)

    # From R = (L²/4 + h²) / (2h), solve quadratic: h² - 2Rh + L²/4 = 0
    # h = R - sqrt(R² - L²/4)
    discriminant = R * R - avg_L * avg_L / 4
    if discriminant < 0:
        # R too small, use maximum bulge
        h = R
    else:
        h = R - np.sqrt(discriminant)

    bulge_factor = h / avg_L if avg_L > 1e-6 else 0.0

    # Preserve sign from kappa
    if kappa < 0:
        bulge_factor = -bulge_factor

    return bulge_factor


def _process_single_sample(args):
    """
    Worker function for processing a single sample (for multiprocessing).
    """
    from minimal_surface_init import random_boundary_anchors, initialize_minimal_surface

    (i, sample_seed, n_anch, grid_size, n_edge_points, area_frac, method, max_anchors) = args

    W = H = grid_size

    # Generate random anchors
    _, anchor_info = random_boundary_anchors(W, H, n_anchors=n_anch,
                                             seed=sample_seed, anchor_radius=8)

    # Get anchor coordinates
    points = np.array([[info['x'], info['y']] for info in anchor_info])

    # Order points by angle from centroid
    centroid = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered_points = points[order]

    # Compute minimal surface to get kappa
    anchor_mask = np.zeros((H, W), dtype=np.uint8)
    _, kappa = initialize_minimal_surface(anchor_mask, anchor_info,
                                          area_frac, return_curvature=True,
                                          method=method)

    # Sample edge points using the appropriate method
    if method == 'approximate':
        edge_lengths = np.array([
            np.linalg.norm(ordered_points[(j+1) % n_anch] - ordered_points[j])
            for j in range(n_anch)
        ])
        bulge_factor = kappa_to_bulge_factor(kappa, edge_lengths)
        edge_pts = sample_edge_points_approximate(ordered_points, bulge_factor, n_edge_points)
    else:
        edge_pts = sample_edge_points_analytic(ordered_points, kappa, n_edge_points)

    # Prepare anchor array with NaN padding
    anchor_arr = np.full((max_anchors, 2), np.nan, dtype=np.float32)
    anchor_arr[:n_anch] = ordered_points

    return i, anchor_arr, edge_pts, n_anch


def generate_batch_variable_anchors(
    n_samples: int,
    min_anchors: int = 3,
    max_anchors: int = 8,
    grid_size: int = 256,
    n_edge_points: int = 256,
    area_frac: float = 1.0,
    method: str = 'approximate',
    seed: int = 42,
    show_progress: bool = True,
    n_workers: int = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate batch with variable anchor counts.

    Parameters
    ----------
    method : str
        'approximate': uniform h/L ratio on all edges (matches minimal_surface_init.py)
        'analytic': uniform kappa on all edges (true Laplace solution)
    n_workers : int
        Number of parallel workers. Default: number of CPU cores.

    Returns
    -------
    anchors : (n_samples, max_anchors, 2) - NaN padded
    edge_points : (n_samples, n_edge_points, 2)
    n_anchors_arr : (n_samples,) - actual anchor count per sample
    """
    if n_workers is None:
        n_workers = cpu_count()

    rng = np.random.default_rng(seed)

    # Pre-generate random anchor counts for all samples
    n_anchors_list = rng.integers(min_anchors, max_anchors + 1, size=n_samples)

    # Prepare arguments for each sample
    args_list = [
        (i, seed + i, int(n_anchors_list[i]), grid_size, n_edge_points,
         area_frac, method, max_anchors)
        for i in range(n_samples)
    ]

    # Pre-allocate output arrays
    anchors = np.full((n_samples, max_anchors, 2), np.nan, dtype=np.float32)
    edge_points = np.zeros((n_samples, n_edge_points, 2), dtype=np.float32)
    n_anchors_arr = np.zeros(n_samples, dtype=np.int32)

    if n_workers == 1:
        # Single process mode (for debugging)
        iterator = get_progress_bar(args_list, desc="Generating",
                                    total=n_samples, show_progress=show_progress)
        for args in iterator:
            i, anchor_arr, edge_pts, n_anch = _process_single_sample(args)
            anchors[i] = anchor_arr
            edge_points[i] = edge_pts
            n_anchors_arr[i] = n_anch
    else:
        # Multi-process mode
        print(f"Using {n_workers} workers...")
        with Pool(n_workers) as pool:
            if show_progress and HAS_TQDM:
                results = list(tqdm(
                    pool.imap(_process_single_sample, args_list),
                    total=n_samples,
                    desc=f"Generating ({n_workers} workers)"
                ))
            else:
                results = pool.map(_process_single_sample, args_list)

        # Collect results
        for i, anchor_arr, edge_pts, n_anch in results:
            anchors[i] = anchor_arr
            edge_points[i] = edge_pts
            n_anchors_arr[i] = n_anch

    return anchors, edge_points, n_anchors_arr


def main():
    parser = argparse.ArgumentParser(
        description="Generate minimal surface data with variable anchor counts (3-8)"
    )
    parser.add_argument("--n-samples", type=int, default=50000,
                        help="Number of samples to generate")
    parser.add_argument("--min-anchors", type=int, default=3,
                        help="Minimum number of anchors")
    parser.add_argument("--max-anchors", type=int, default=8,
                        help="Maximum number of anchors")
    parser.add_argument("--grid-size", type=int, default=256,
                        help="Grid size")
    parser.add_argument("--n-edge-points", type=int, default=256,
                        help="Number of edge points to sample")
    parser.add_argument("--area-frac", type=float, default=0.7,
                        help="Target area as fraction of hull")
    parser.add_argument("--method", type=str, default="approximate",
                        choices=["analytic", "approximate"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str,
                        default="minimal_surface_variable_anchors.npz",
                        help="Output file path")
    parser.add_argument("--test", action="store_true",
                        help="Run small test batch (100 samples)")
    parser.add_argument("--n-workers", type=int, default=None,
                        help="Number of parallel workers (default: all CPU cores)")

    args = parser.parse_args()

    n_samples = 100 if args.test else args.n_samples
    output_path = args.output if not args.test else "test_variable_anchors.npz"

    n_workers = args.n_workers if args.n_workers else cpu_count()

    print(f"Generating {n_samples} samples...")
    print(f"  Anchors: {args.min_anchors} to {args.max_anchors} (random)")
    print(f"  Grid size: {args.grid_size}")
    print(f"  Edge points: {args.n_edge_points}")
    print(f"  Area fraction: {args.area_frac}")
    print(f"  Method: {args.method}")
    print(f"  Workers: {n_workers}")

    anchors, edge_points, n_anchors_arr = generate_batch_variable_anchors(
        n_samples=n_samples,
        min_anchors=args.min_anchors,
        max_anchors=args.max_anchors,
        grid_size=args.grid_size,
        n_edge_points=args.n_edge_points,
        area_frac=args.area_frac,
        method=args.method,
        seed=args.seed,
        n_workers=n_workers
    )

    print(f"\nResults:")
    print(f"  anchors shape: {anchors.shape} (NaN-padded)")
    print(f"  edge_points shape: {edge_points.shape}")
    print(f"  n_anchors shape: {n_anchors_arr.shape}")
    print(f"  Anchor count distribution:")
    for k in range(args.min_anchors, args.max_anchors + 1):
        count = (n_anchors_arr == k).sum()
        print(f"    {k} anchors: {count} samples ({100*count/n_samples:.1f}%)")

    # Save
    np.savez_compressed(
        output_path,
        anchors=anchors,
        edge_points=edge_points,
        n_anchors=n_anchors_arr
    )
    print(f"\nSaved to: {output_path}")

    # Visualize samples
    if args.test:
        visualize_samples(anchors, edge_points, n_anchors_arr,
                          "test_variable_anchors.png")


def visualize_samples(anchors, edge_points, n_anchors_arr, save_path):
    """Visualize samples with different anchor counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Find one sample for each anchor count
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, n_anch in enumerate(range(3, 9)):
        if idx >= len(axes):
            break
        ax = axes[idx]

        # Find a sample with this anchor count
        mask = n_anchors_arr == n_anch
        if not mask.any():
            ax.set_title(f"{n_anch} anchors: No samples")
            ax.axis('off')
            continue

        sample_idx = np.where(mask)[0][0]
        anch = anchors[sample_idx, :n_anch]  # Only valid anchors
        edge = edge_points[sample_idx]

        # Plot
        ax.plot(edge[:, 0], edge[:, 1], 'b-', linewidth=1.5, alpha=0.7)
        ax.scatter(edge[::16, 0], edge[::16, 1], c='blue', s=10, zorder=3)
        ax.scatter(anch[:, 0], anch[:, 1], c='red', s=80, marker='^',
                   edgecolor='white', linewidth=1.5, zorder=5)

        ax.set_xlim(-10, 266)
        ax.set_ylim(-10, 266)
        ax.set_aspect('equal')
        ax.set_title(f"{n_anch} anchors (sample {sample_idx})")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to: {save_path}")


if __name__ == "__main__":
    main()
