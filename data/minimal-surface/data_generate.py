#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Batch generation of minimal surface initializations with edge sampling.

Generates random 3-anchor configurations and samples points uniformly
along the arc edges of the minimal surface.
"""

import numpy as np
import sys
from typing import Tuple, List, Dict

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def simple_progress(iterable, desc="Processing", total=None):
    """Simple progress bar without tqdm dependency."""
    if total is None:
        total = len(iterable)

    bar_length = 40

    for i, item in enumerate(iterable):
        progress = (i + 1) / total
        filled = int(bar_length * progress)
        bar = '=' * filled + '>' + '.' * (bar_length - filled - 1)
        sys.stdout.write(f'\r{desc}: [{bar}] {i+1}/{total} ({100*progress:.1f}%)')
        sys.stdout.flush()
        yield item

    sys.stdout.write('\n')
    sys.stdout.flush()


def get_progress_bar(iterable, desc="Processing", total=None, show_progress=True):
    """Get appropriate progress bar."""
    if not show_progress:
        return iterable
    if HAS_TQDM:
        return tqdm(iterable, desc=desc, total=total)
    return simple_progress(iterable, desc=desc, total=total)


def compute_arc_params(p1: np.ndarray, p2: np.ndarray, kappa: float,
                       centroid: np.ndarray) -> Dict:
    """
    Compute arc parameters for an edge.

    Returns dict with: center, radius, theta1, theta2, arc_length, is_straight
    """
    L = np.linalg.norm(p2 - p1)
    mid = (p1 + p2) / 2
    edge_vec = p2 - p1

    if L < 1e-6 or abs(kappa) < 1e-10:
        # Straight edge
        return {
            'p1': p1, 'p2': p2,
            'is_straight': True,
            'arc_length': L
        }

    # Perpendicular direction pointing towards centroid
    perp = np.array([-edge_vec[1], edge_vec[0]]) / L
    if np.dot(perp, centroid - mid) < 0:
        perp = -perp
    # Now perp points towards centroid

    R = 1.0 / abs(kappa)
    if L > 2 * R:
        # Can't form arc with this radius
        return {
            'p1': p1, 'p2': p2,
            'is_straight': True,
            'arc_length': L
        }

    h = R - np.sqrt(R*R - L*L/4)

    if kappa > 0:
        # Convex: center towards centroid, arc bulges away
        arc_center = mid + perp * (R - h)
    else:
        # Concave: center away from centroid, arc bulges towards
        arc_center = mid - perp * (R - h)

    # Compute angles
    theta1 = np.arctan2(p1[1] - arc_center[1], p1[0] - arc_center[0])
    theta2 = np.arctan2(p2[1] - arc_center[1], p2[0] - arc_center[0])

    # Determine arc direction (should go through the bulge point)
    # Bulge is opposite to arc center from mid
    if kappa > 0:
        # Convex: center towards centroid, bulge away from centroid
        bulge_point = mid - perp * h
    else:
        # Concave: center away from centroid, bulge towards centroid
        bulge_point = mid + perp * h
    theta_bulge = np.arctan2(bulge_point[1] - arc_center[1], bulge_point[0] - arc_center[0])

    # Normalize angles to [0, 2*pi)
    theta1 = theta1 % (2 * np.pi)
    theta2 = theta2 % (2 * np.pi)
    theta_bulge = theta_bulge % (2 * np.pi)

    # Determine if we go counterclockwise or clockwise from theta1 to theta2
    # We should pass through theta_bulge
    def angle_between_ccw(start, end):
        """Counterclockwise angle from start to end"""
        diff = (end - start) % (2 * np.pi)
        return diff

    ccw_to_bulge = angle_between_ccw(theta1, theta_bulge)
    ccw_to_end = angle_between_ccw(theta1, theta2)

    if ccw_to_bulge < ccw_to_end:
        # Counterclockwise path passes through bulge
        arc_angle = ccw_to_end
        clockwise = False
    else:
        # Clockwise path passes through bulge
        arc_angle = (2 * np.pi - ccw_to_end)
        clockwise = True

    arc_length = R * arc_angle

    return {
        'p1': p1, 'p2': p2,
        'center': arc_center,
        'radius': R,
        'theta1': theta1,
        'theta2': theta2,
        'arc_angle': arc_angle,
        'clockwise': clockwise,
        'arc_length': arc_length,
        'is_straight': False
    }


def sample_arc_points(arc_params: Dict, n_points: int) -> np.ndarray:
    """
    Sample n_points uniformly along an arc.

    Returns array of shape (n_points, 2)
    """
    if arc_params['is_straight']:
        # Linear interpolation
        t = np.linspace(0, 1, n_points)
        p1, p2 = arc_params['p1'], arc_params['p2']
        return p1 + t[:, None] * (p2 - p1)

    center = arc_params['center']
    R = arc_params['radius']
    theta1 = arc_params['theta1']
    arc_angle = arc_params['arc_angle']
    clockwise = arc_params['clockwise']

    # Generate angles
    if clockwise:
        thetas = theta1 - np.linspace(0, arc_angle, n_points)
    else:
        thetas = theta1 + np.linspace(0, arc_angle, n_points)

    # Convert to points
    points = np.zeros((n_points, 2))
    points[:, 0] = center[0] + R * np.cos(thetas)
    points[:, 1] = center[1] + R * np.sin(thetas)

    return points


def sample_edge_points(ordered_points: np.ndarray, kappa: float,
                       n_samples: int = 256) -> np.ndarray:
    """
    Sample n_samples points uniformly along all edges of the minimal surface.

    Parameters
    ----------
    ordered_points : ndarray (n, 2)
        Ordered anchor points
    kappa : float
        Uniform curvature of all edges
    n_samples : int
        Number of points to sample along the entire boundary

    Returns
    -------
    points : ndarray (n_samples, 2)
        Sampled points along edges
    """
    n_points = len(ordered_points)
    centroid = ordered_points.mean(axis=0)

    # Compute arc params for each edge
    arc_params_list = []
    total_length = 0
    for i in range(n_points):
        p1 = ordered_points[i]
        p2 = ordered_points[(i + 1) % n_points]
        params = compute_arc_params(p1, p2, kappa, centroid)
        arc_params_list.append(params)
        total_length += params['arc_length']

    # Distribute samples proportionally to arc length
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

    # Sample points from each edge
    all_points = []
    for params, n in zip(arc_params_list, samples_per_edge):
        if n > 0:
            # Sample n+1 points and exclude the last (to avoid duplicates at vertices)
            points = sample_arc_points(params, n + 1)[:-1]
            all_points.append(points)

    result = np.concatenate(all_points, axis=0)

    # Ensure exactly n_samples points
    if len(result) < n_samples:
        # Pad with last point
        pad = np.tile(result[-1:], (n_samples - len(result), 1))
        result = np.concatenate([result, pad], axis=0)
    elif len(result) > n_samples:
        result = result[:n_samples]

    return result


def generate_batch(n_samples: int, n_anchors: int = 3,
                   grid_size: int = 256, n_edge_points: int = 256,
                   area_frac: float = 1.0, method: str = 'analytic',
                   seed: int = 42, show_progress: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a batch of minimal surface initializations with edge sampling.

    Parameters
    ----------
    n_samples : int
        Number of random configurations to generate
    n_anchors : int
        Number of anchor points (default 3)
    grid_size : int
        Size of the grid (W = H = grid_size)
    n_edge_points : int
        Number of points to sample along each boundary
    area_frac : float
        Target area as fraction of hull
    method : str
        'analytic' or 'approximate'
    seed : int
        Random seed for reproducibility
    show_progress : bool
        Show progress bar

    Returns
    -------
    anchors : ndarray (n_samples, n_anchors, 2)
        Anchor point coordinates
    edge_points : ndarray (n_samples, n_edge_points, 2)
        Sampled edge points
    """
    from minimal_surface_init import random_boundary_anchors, initialize_minimal_surface

    W = H = grid_size

    anchors = np.zeros((n_samples, n_anchors, 2), dtype=np.float32)
    edge_points = np.zeros((n_samples, n_edge_points, 2), dtype=np.float32)

    iterator = get_progress_bar(range(n_samples), desc="Generating",
                                 total=n_samples, show_progress=show_progress)

    for i in iterator:
        sample_seed = seed + i

        # Generate random anchors
        _, anchor_info = random_boundary_anchors(W, H, n_anchors=n_anchors,
                                                  seed=sample_seed, anchor_radius=8)

        # Get anchor coordinates
        points = np.array([[info['x'], info['y']] for info in anchor_info])

        # Order points by angle from centroid
        centroid = points.mean(axis=0)
        angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
        order = np.argsort(angles)
        ordered_points = points[order]

        anchors[i] = ordered_points

        # Compute minimal surface to get kappa
        anchor_mask = np.zeros((H, W), dtype=np.uint8)
        _, kappa = initialize_minimal_surface(anchor_mask, anchor_info,
                                              area_frac, return_curvature=True,
                                              method=method)

        # Sample edge points
        edge_points[i] = sample_edge_points(ordered_points, kappa, n_edge_points)

    return anchors, edge_points


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Batch minimal surface generation")
    parser.add_argument("--n-samples", type=int, default=50000,
                        help="Number of samples to generate")
    parser.add_argument("--n-anchors", type=int, default=3,
                        help="Number of anchor points")
    parser.add_argument("--grid-size", type=int, default=256,
                        help="Grid size")
    parser.add_argument("--n-edge-points", type=int, default=256,
                        help="Number of edge points to sample")
    parser.add_argument("--area-frac", type=float, default=1.0,
                        help="Target area as fraction of hull")
    parser.add_argument("--method", type=str, default="analytic",
                        choices=["analytic", "approximate"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="minimal_surface_batch.npz",
                        help="Output file path")
    parser.add_argument("--test", action="store_true",
                        help="Run small test batch (100 samples)")

    args = parser.parse_args()

    n_samples = 100 if args.test else args.n_samples

    print(f"Generating {n_samples} samples...")
    print(f"  Anchors: {args.n_anchors}")
    print(f"  Grid size: {args.grid_size}")
    print(f"  Edge points: {args.n_edge_points}")
    print(f"  Area fraction: {args.area_frac}")
    print(f"  Method: {args.method}")

    anchors, edge_points = generate_batch(
        n_samples=n_samples,
        n_anchors=args.n_anchors,
        grid_size=args.grid_size,
        n_edge_points=args.n_edge_points,
        area_frac=args.area_frac,
        method=args.method,
        seed=args.seed
    )

    print(f"\nResults:")
    print(f"  Anchors shape: {anchors.shape}")
    print(f"  Edge points shape: {edge_points.shape}")

    # Save
    output_path = args.output if not args.test else "test_batch.npz"
    np.savez_compressed(output_path, anchors=anchors, edge_points=edge_points)
    print(f"\nSaved to: {output_path}")

    # Visualize one sample
    if args.test:
        visualize_sample(anchors[0], edge_points[0], "test_sample.png")
        print("Saved visualization to: test_sample.png")


def visualize_sample(anchors: np.ndarray, edge_points: np.ndarray,
                     save_path: str = None):
    """Visualize a single sample."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)

    # Plot edge points
    ax.plot(edge_points[:, 0], edge_points[:, 1], 'b-', linewidth=2,
            label='Edge boundary')
    ax.scatter(edge_points[::16, 0], edge_points[::16, 1], c='blue', s=20,
               zorder=3, label='Sample points')

    # Plot anchors
    ax.scatter(anchors[:, 0], anchors[:, 1], c='red', s=100, marker='o',
               edgecolor='white', linewidth=2, zorder=5, label='Anchors')

    # Connect anchors to show hull
    hull_points = np.vstack([anchors, anchors[0:1]])
    ax.plot(hull_points[:, 0], hull_points[:, 1], 'r--', alpha=0.5,
            linewidth=1, label='Hull')

    ax.set_xlim(-10, 266)
    ax.set_ylim(-10, 266)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title(f"Minimal Surface Edge Sampling\n{len(edge_points)} points")
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    main()
