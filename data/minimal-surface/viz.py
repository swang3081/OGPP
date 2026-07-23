#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualize random samples from minimal_surface_batch.npz
"""

import numpy as np
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def visualize_batch(npz_path: str, k: int = 9, seed: int = None, output: str = "batch_vis.png",
                    connect: bool = True):
    """
    Visualize k random samples from the batch.

    Parameters
    ----------
    npz_path : str
        Path to the .npz file
    k : int
        Number of samples to visualize (0-32)
    seed : int
        Random seed for sample selection
    output : str
        Output image path
    connect : bool
        If True, connect edge points with lines; if False, show as scatter
    """
    # Load data
    data = np.load(npz_path)
    anchors = data['anchors']  # (n_samples, 3, 2)
    edge_points = data['edge_points']  # (n_samples, 256, 2)

    n_samples = len(anchors)
    print(f"Loaded {n_samples} samples from {npz_path}")
    print(f"  Anchors shape: {anchors.shape}")
    print(f"  Edge points shape: {edge_points.shape}")

    if k <= 0:
        print("k must be > 0")
        return

    k = min(k, 32, n_samples)

    # Select random samples
    rng = np.random.default_rng(seed)
    indices = rng.choice(n_samples, size=k, replace=False)

    # Determine grid layout
    if k <= 4:
        nrows, ncols = 1, k
    elif k <= 8:
        nrows, ncols = 2, (k + 1) // 2
    elif k <= 12:
        nrows, ncols = 3, (k + 2) // 3
    elif k <= 16:
        nrows, ncols = 4, 4
    elif k <= 20:
        nrows, ncols = 4, 5
    elif k <= 25:
        nrows, ncols = 5, 5
    else:
        nrows, ncols = 6, 6

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows), dpi=100)
    if k == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        ax = axes[i]

        anchor = anchors[idx]  # (3, 2)
        edge = edge_points[idx]  # (256, 2)

        # Plot edge boundary
        if connect:
            ax.plot(edge[:, 0], edge[:, 1], 'b-', linewidth=1.5)
        else:
            ax.scatter(edge[:, 0], edge[:, 1], c='blue', s=3, alpha=0.7)

        # Plot hull (dashed)
        hull = np.vstack([anchor, anchor[0:1]])
        ax.plot(hull[:, 0], hull[:, 1], 'r--', alpha=0.4, linewidth=1)

        # Plot anchors
        ax.scatter(anchor[:, 0], anchor[:, 1], c='red', s=40, marker='o',
                   edgecolor='white', linewidth=1, zorder=5)

        ax.set_xlim(-5, 261)
        ax.set_ylim(-5, 261)
        ax.set_aspect('equal')
        ax.set_title(f"#{idx}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused axes
    for i in range(k, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f"Random {k} samples from {npz_path}", fontsize=12)
    plt.tight_layout()
    plt.savefig(output, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Saved visualization to: {output}")
    print(f"Sample indices: {sorted(indices)}")


def main():
    parser = argparse.ArgumentParser(description="Visualize batch samples")
    parser.add_argument("npz_path", type=str, nargs='?', default="minimal_surface_batch.npz",
                        help="Path to .npz file")
    parser.add_argument("-k", type=int, default=9,
                        help="Number of samples to visualize (1-32)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for sample selection")
    parser.add_argument("-o", "--output", type=str, default="batch_vis.png",
                        help="Output image path")
    parser.add_argument("--no-connect", action="store_true",
                        help="Show edge points as scatter instead of connected lines")

    args = parser.parse_args()

    visualize_batch(args.npz_path, k=args.k, seed=args.seed, output=args.output,
                    connect=not args.no_connect)


if __name__ == "__main__":
    main()
