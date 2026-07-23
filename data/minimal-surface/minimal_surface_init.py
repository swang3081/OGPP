#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
MINIMAL SURFACE INITIALIZATION
================================================================================

Analytic initialization for 2D minimal surface (Plateau problem).

This module provides functions to create initial bubble shapes that are
already close to the optimal minimal surface solution by using circular arcs
to connect anchor points - which is the exact solution according to Laplace's law.

Key insight:
- Laplace's law: constant pressure difference => constant curvature
- In 2D, constant curvature curves are circular arcs
- Therefore, the optimal bubble boundary consists of circular arcs connecting anchors
- This initialization computes these arcs analytically, achieving near-optimal results

================================================================================
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable


def create_boundary_anchors(W: int, H: int, anchor_specs: List[Dict],
                            anchor_radius: int = 3) -> Tuple[np.ndarray, List[Dict]]:
    """
    Create anchor points on the domain boundary.

    Parameters
    ----------
    W, H : int
        Grid dimensions
    anchor_specs : list of dict
        Each dict specifies an anchor point:
        - 'side': 'bottom', 'top', 'left', 'right'
        - 'pos': float in [0,1], position along the side
    anchor_radius : int
        Radius of anchor region (to make anchors "sticky")

    Returns
    -------
    anchors : ndarray (H, W), uint8
        1 for anchor pixels, 0 otherwise
    anchor_info : list of dict
        Resolved pixel coordinates for each anchor
    """
    anchors = np.zeros((H, W), dtype=np.uint8)
    anchor_info = []

    for spec in anchor_specs:
        side = spec.get('side', 'bottom')
        pos_frac = spec.get('pos', 0.5)

        if side in ('bottom', 'top'):
            col = int(round(pos_frac * (W - 1)))
            col = max(0, min(W - 1, col))
            row = 0 if side == 'bottom' else H - 1
            # Mark a small region around the anchor point
            for dr in range(-anchor_radius, anchor_radius + 1):
                for dc in range(-anchor_radius, anchor_radius + 1):
                    rr, cc = row + dr, col + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        if dr*dr + dc*dc <= anchor_radius*anchor_radius:
                            anchors[rr, cc] = 1
            anchor_info.append({
                'side': side,
                'row': row,
                'col': col,
                'x': col,
                'y': row
            })
        else:
            row = int(round(pos_frac * (H - 1)))
            row = max(0, min(H - 1, row))
            col = 0 if side == 'left' else W - 1
            # Mark a small region around the anchor point
            for dr in range(-anchor_radius, anchor_radius + 1):
                for dc in range(-anchor_radius, anchor_radius + 1):
                    rr, cc = row + dr, col + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        if dr*dr + dc*dc <= anchor_radius*anchor_radius:
                            anchors[rr, cc] = 1
            anchor_info.append({
                'side': side,
                'row': row,
                'col': col,
                'x': col,
                'y': row
            })

    return anchors, anchor_info


def random_boundary_anchors(W: int, H: int, n_anchors: int = 4,
                            seed: int = 42, anchor_radius: int = 5) -> Tuple[np.ndarray, List[Dict]]:
    """
    Generate random anchor points on the domain boundary.

    Parameters
    ----------
    W, H : int
        Grid dimensions
    n_anchors : int
        Number of anchor points (typically 2-6)
    seed : int
        Random seed
    anchor_radius : int
        Radius of each anchor region

    Returns
    -------
    anchors, anchor_info : as from create_boundary_anchors
    """
    rng = np.random.default_rng(seed)

    # Distribute anchors around the perimeter
    perimeter = 2 * (W - 1) + 2 * (H - 1)

    # Generate evenly-spaced positions with some jitter
    base_positions = np.linspace(0, perimeter, n_anchors, endpoint=False)
    jitter = rng.uniform(-perimeter / (3 * n_anchors), perimeter / (3 * n_anchors), n_anchors)
    positions = (base_positions + jitter) % perimeter

    anchor_specs = []
    for pos in positions:
        if pos < W - 1:
            # Bottom edge
            anchor_specs.append({'side': 'bottom', 'pos': pos / (W - 1)})
        elif pos < W - 1 + H - 1:
            # Right edge
            anchor_specs.append({'side': 'right', 'pos': (pos - (W - 1)) / (H - 1)})
        elif pos < 2 * (W - 1) + H - 1:
            # Top edge (reverse direction)
            anchor_specs.append({'side': 'top', 'pos': 1.0 - (pos - (W - 1 + H - 1)) / (W - 1)})
        else:
            # Left edge (reverse direction)
            anchor_specs.append({'side': 'left', 'pos': 1.0 - (pos - (2 * (W - 1) + H - 1)) / (H - 1)})

    return create_boundary_anchors(W, H, anchor_specs, anchor_radius=anchor_radius)


def initialize_minimal_surface(anchors: np.ndarray, anchor_info: List[Dict],
                               target_area_fraction: float = 1.0,
                               return_curvature: bool = False,
                               method: str = 'approximate'):
    """
    Initialize a minimal surface shape connecting anchor points using circular arcs.

    Parameters
    ----------
    anchors : ndarray (H, W)
        Anchor pixel mask (1 at anchor points)
    anchor_info : list of dict
        Information about each anchor point with 'x', 'y' coordinates
    target_area_fraction : float
        Target area as fraction of CONVEX HULL area (not domain area):
        - 1.0 = area equals convex hull (straight edges)
        - > 1.0 = convex bubble (arcs bulge outward)
        - < 1.0 = concave bubble (arcs bulge inward)
    return_curvature : bool
        If True, also return the computed curvature value
    method : str
        'analytic': TRUE solution with uniform curvature κ on all edges (Laplace's law)
        'approximate': Original method with uniform bulge ratio h/L on all edges

    Returns
    -------
    u : ndarray (H, W), float32
        Binary mask of the minimal surface region
    kappa : float (only if return_curvature=True)
        The uniform curvature of all boundary arcs (κ = 1/R)
    """
    H, W = anchors.shape
    points = np.array([[info['x'], info['y']] for info in anchor_info])

    if len(points) == 2:
        # For 2 points, use fraction of domain area (hull area is 0)
        result = _init_two_points(points, W, H, target_area_fraction * 0.25)  # scale down
        if return_curvature:
            p1, p2 = points[0], points[1]
            L = np.linalg.norm(p2 - p1)
            target_area = target_area_fraction * 0.25 * W * H
            width = target_area / (0.67 * L + 1e-8)
            width = min(width, L)
            kappa = 2 * width / (L * L / 4 + width * width / 4) if L > 0 else 0
            return result, kappa
        return result
    elif len(points) >= 3:
        if method == 'analytic':
            result, kappa = _init_multi_points_analytic(points, W, H, target_area_fraction)
        else:
            result, kappa = _init_multi_points_approximate(points, W, H, target_area_fraction)
        if return_curvature:
            return result, kappa
        return result
    else:
        # Single point: use fraction of domain area
        result = _init_single_point(points, W, H, target_area_fraction * 0.25)
        if return_curvature:
            r = np.sqrt(target_area_fraction * 0.25 * W * H / np.pi)
            kappa = 1.0 / r if r > 0 else 0
            return result, kappa
        return result


def _init_multi_points_approximate(points: np.ndarray, W: int, H: int,
                                    target_area_fraction: float) -> Tuple[np.ndarray, float]:
    """
    Original approximate method: uniform bulge ratio (h/L) on all edges.

    This is NOT the true analytic solution (edges have different curvatures),
    but it works well in practice when edge lengths are similar.

    Parameters
    ----------
    target_area_fraction : float
        Target area as fraction of convex hull area:
        - 1.0 = straight edges (area = hull)
        - > 1.0 = convex
        - < 1.0 = concave
    """
    from scipy.spatial import ConvexHull, Delaunay

    yy, xx = np.mgrid[:H, :W]

    centroid = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered_points = points[order]
    n_points = len(ordered_points)

    try:
        hull = ConvexHull(points)
        delaunay = Delaunay(points[hull.vertices])
        coords = np.column_stack([xx.ravel(), yy.ravel()])
        inside_hull = delaunay.find_simplex(coords) >= 0
        hull_mask = inside_hull.reshape((H, W))
        hull_area = hull_mask.sum()
    except:
        hull_mask = np.zeros((H, W), dtype=bool)
        hull_area = 0

    # Target area is fraction of hull area (not domain area)
    # - 1.0 = hull area (straight edges)
    # - > 1.0 = convex (larger than hull)
    # - < 1.0 = concave (smaller than hull)
    target_area = int(target_area_fraction * hull_area) if hull_area > 0 else int(0.25 * W * H)

    def create_arc_mask(bulge_factor: float) -> np.ndarray:
        if bulge_factor >= 0:
            mask = hull_mask.copy()
            for i in range(n_points):
                p1 = ordered_points[i]
                p2 = ordered_points[(i + 1) % n_points]
                mid = (p1 + p2) / 2
                edge_vec = p2 - p1
                edge_len = np.linalg.norm(edge_vec)
                if edge_len < 1e-6:
                    continue
                edge_dir = edge_vec / edge_len
                perp = np.array([-edge_vec[1], edge_vec[0]]) / edge_len
                if np.dot(perp, centroid - mid) < 0:
                    perp = -perp
                bulge = bulge_factor * edge_len
                if bulge < 1e-3:
                    continue
                h = bulge
                L = edge_len
                R = (L*L/4 + h*h) / (2*h + 1e-10)
                # For convex: center towards centroid, arc bulges away
                arc_center = mid + perp * (R - h)
                dist_sq = (xx - arc_center[0])**2 + (yy - arc_center[1])**2
                v = np.stack([xx - mid[0], yy - mid[1]], axis=-1)
                side = np.sum(v * perp, axis=-1)
                # Constrain to pixels between p1 and p2 along edge direction
                proj = (xx - p1[0]) * edge_dir[0] + (yy - p1[1]) * edge_dir[1]
                along_edge = (proj >= 0) & (proj <= L)
                arc_cap = (dist_sq <= R*R) & (side <= 0) & along_edge
                mask |= arc_cap
        else:
            mask = hull_mask.copy()
            for i in range(n_points):
                p1 = ordered_points[i]
                p2 = ordered_points[(i + 1) % n_points]
                mid = (p1 + p2) / 2
                edge_vec = p2 - p1
                edge_len = np.linalg.norm(edge_vec)
                if edge_len < 1e-6:
                    continue
                edge_dir = edge_vec / edge_len
                perp_out = np.array([-edge_vec[1], edge_vec[0]]) / edge_len
                if np.dot(perp_out, centroid - mid) > 0:
                    perp_out = -perp_out
                bulge = abs(bulge_factor) * edge_len
                if bulge < 1e-3:
                    continue
                h = bulge
                L = edge_len
                R = (L*L/4 + h*h) / (2*h + 1e-10)
                arc_center = mid + perp_out * (R - h)
                dist_sq = (xx - arc_center[0])**2 + (yy - arc_center[1])**2
                v = np.stack([xx - mid[0], yy - mid[1]], axis=-1)
                side = np.sum(v * perp_out, axis=-1)
                # Constrain to pixels between p1 and p2 along edge direction
                proj = (xx - p1[0]) * edge_dir[0] + (yy - p1[1]) * edge_dir[1]
                along_edge = (proj >= 0) & (proj <= L)
                arc_cutout = (dist_sq <= R*R) & (side <= 0) & along_edge
                mask &= ~arc_cutout
        return mask

    # Binary search for bulge factor
    test_bfs = np.linspace(-0.5, 0.5, 21)
    areas = [(bf, create_arc_mask(bf).sum()) for bf in test_bfs]

    bf_lo, bf_hi = -0.5, 0.5
    for i in range(len(areas) - 1):
        bf1, area1 = areas[i]
        bf2, area2 = areas[i + 1]
        if (area1 <= target_area <= area2) or (area2 <= target_area <= area1):
            bf_lo, bf_hi = bf1, bf2
            break

    for _ in range(30):
        bf_mid = (bf_lo + bf_hi) / 2
        area = create_arc_mask(bf_mid).sum()
        if area < target_area:
            bf_lo = bf_mid
        else:
            bf_hi = bf_mid

    final_bf = (bf_lo + bf_hi) / 2
    final_mask = create_arc_mask(final_bf)

    # Remove small floating artifacts by keeping only the largest connected component
    from scipy import ndimage
    labeled, num_features = ndimage.label(final_mask)
    if num_features > 1:
        sizes = ndimage.sum(final_mask, labeled, range(1, num_features + 1))
        largest = np.argmax(sizes) + 1
        final_mask = (labeled == largest)

    # Estimate average curvature
    edge_lengths = [np.linalg.norm(ordered_points[(i+1) % n_points] - ordered_points[i])
                    for i in range(n_points)]
    avg_L = np.mean(edge_lengths)
    h = abs(final_bf) * avg_L
    if h > 1e-6:
        R = (avg_L*avg_L/4 + h*h) / (2*h)
        kappa = 1.0 / R if final_bf >= 0 else -1.0 / R
    else:
        kappa = 0.0

    return final_mask.astype(np.float32), kappa


def _init_multi_points_analytic(points: np.ndarray, W: int, H: int,
                                 target_area_fraction: float) -> Tuple[np.ndarray, float]:
    """
    TRUE analytic solution: uniform curvature κ on all edges.

    This satisfies Laplace's law: all boundary arcs have the same curvature,
    which corresponds to constant pressure difference across the interface.

    Parameters
    ----------
    target_area_fraction : float
        Target area as fraction of convex hull area:
        - 1.0 = straight edges (area = hull)
        - > 1.0 = convex
        - < 1.0 = concave
    """
    from scipy.spatial import ConvexHull, Delaunay

    yy, xx = np.mgrid[:H, :W]

    # Order points by angle from centroid (counter-clockwise)
    centroid = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered_points = points[order]
    n_points = len(ordered_points)

    # Compute edge lengths
    edge_lengths = []
    for i in range(n_points):
        p1 = ordered_points[i]
        p2 = ordered_points[(i + 1) % n_points]
        edge_lengths.append(np.linalg.norm(p2 - p1))
    edge_lengths = np.array(edge_lengths)
    max_edge_len = edge_lengths.max()

    # Compute convex hull area
    try:
        hull = ConvexHull(points)
        delaunay = Delaunay(points[hull.vertices])
        coords = np.column_stack([xx.ravel(), yy.ravel()])
        inside_hull = delaunay.find_simplex(coords) >= 0
        hull_mask = inside_hull.reshape((H, W))
        hull_area = hull_mask.sum()
    except:
        hull_mask = np.zeros((H, W), dtype=bool)
        hull_area = 0

    # Target area is fraction of hull area (not domain area)
    target_area = int(target_area_fraction * hull_area) if hull_area > 0 else int(0.25 * W * H)

    def compute_arc_geometry(L: float, kappa: float) -> Tuple[float, float]:
        if abs(kappa) < 1e-10:
            return 0.0, float('inf')
        R = 1.0 / abs(kappa)
        if L > 2 * R:
            return R, R
        h = R - np.sqrt(R*R - L*L/4)
        return h, R

    def compute_segment_area(L: float, kappa: float) -> float:
        if abs(kappa) < 1e-10:
            return 0.0
        R = 1.0 / abs(kappa)
        if L > 2 * R:
            return np.pi * R * R / 2
        sin_half_theta = L / (2 * R)
        half_theta = np.arcsin(sin_half_theta)
        theta = 2 * half_theta
        area = R * R * (theta - np.sin(theta)) / 2
        return area

    def create_arc_mask_uniform_curvature(kappa: float) -> np.ndarray:
        if abs(kappa) < 1e-10:
            return hull_mask.copy()

        if kappa > 0:
            mask = hull_mask.copy()
            for i in range(n_points):
                p1 = ordered_points[i]
                p2 = ordered_points[(i + 1) % n_points]
                L = edge_lengths[i]
                if L < 1e-6:
                    continue
                mid = (p1 + p2) / 2
                edge_vec = p2 - p1
                edge_dir = edge_vec / L
                perp = np.array([-edge_vec[1], edge_vec[0]]) / L
                if np.dot(perp, centroid - mid) < 0:
                    perp = -perp
                h, R = compute_arc_geometry(L, kappa)
                if h < 1e-3:
                    continue
                # For convex: center towards centroid, arc bulges away
                arc_center = mid + perp * (R - h)
                dist_sq = (xx - arc_center[0])**2 + (yy - arc_center[1])**2
                v = np.stack([xx - mid[0], yy - mid[1]], axis=-1)
                side = np.sum(v * perp, axis=-1)
                # Constrain to pixels between p1 and p2 along edge direction
                proj = (xx - p1[0]) * edge_dir[0] + (yy - p1[1]) * edge_dir[1]
                along_edge = (proj >= 0) & (proj <= L)
                arc_cap = (dist_sq <= R*R) & (side <= 0) & along_edge
                mask |= arc_cap
        else:
            mask = hull_mask.copy()
            kappa_abs = abs(kappa)
            for i in range(n_points):
                p1 = ordered_points[i]
                p2 = ordered_points[(i + 1) % n_points]
                L = edge_lengths[i]
                if L < 1e-6:
                    continue
                mid = (p1 + p2) / 2
                edge_vec = p2 - p1
                edge_dir = edge_vec / L
                perp_out = np.array([-edge_vec[1], edge_vec[0]]) / L
                if np.dot(perp_out, centroid - mid) > 0:
                    perp_out = -perp_out
                h, R = compute_arc_geometry(L, kappa_abs)
                if h < 1e-3:
                    continue
                arc_center = mid + perp_out * (R - h)
                dist_sq = (xx - arc_center[0])**2 + (yy - arc_center[1])**2
                v = np.stack([xx - mid[0], yy - mid[1]], axis=-1)
                side = np.sum(v * perp_out, axis=-1)
                # Constrain to pixels between p1 and p2 along edge direction
                proj = (xx - p1[0]) * edge_dir[0] + (yy - p1[1]) * edge_dir[1]
                along_edge = (proj >= 0) & (proj <= L)
                arc_cutout = (dist_sq <= R*R) & (side <= 0) & along_edge
                mask &= ~arc_cutout
        return mask

    # Use PIXEL-based area for binary search (not analytic formula)
    # This ensures the final mask has exactly the target area
    def compute_mask_area(kappa: float) -> int:
        mask = create_arc_mask_uniform_curvature(kappa)
        return int(mask.sum())

    kappa_max = 2.0 / (max_edge_len + 1e-6)

    # Determine search range based on whether we need convex or concave
    if target_area >= hull_area:
        # Need convex (expand): kappa > 0
        kappa_lo, kappa_hi = 0.0, kappa_max * 0.95
    else:
        # Need concave (shrink): kappa < 0
        kappa_lo, kappa_hi = -kappa_max * 0.95, 0.0

    # Binary search using actual pixel area
    # Key insight: area is monotonic in kappa
    # - For convex (kappa > 0): larger kappa = larger area
    # - For concave (kappa < 0): kappa closer to 0 = larger area
    # In both cases: larger kappa = larger area (since kappa_lo < kappa_hi)
    for _ in range(50):
        kappa_mid = (kappa_lo + kappa_hi) / 2
        area = compute_mask_area(kappa_mid)
        if area < target_area:
            kappa_lo = kappa_mid  # need larger area -> larger kappa
        else:
            kappa_hi = kappa_mid  # need smaller area -> smaller kappa

    final_kappa = (kappa_lo + kappa_hi) / 2
    final_mask = create_arc_mask_uniform_curvature(final_kappa)

    # Remove small floating artifacts by keeping only the largest connected component
    from scipy import ndimage
    labeled, num_features = ndimage.label(final_mask)
    if num_features > 1:
        sizes = ndimage.sum(final_mask, labeled, range(1, num_features + 1))
        largest = np.argmax(sizes) + 1
        final_mask = (labeled == largest)

    return final_mask.astype(np.float32), final_kappa


def _init_two_points(points: np.ndarray, W: int, H: int,
                     target_area_fraction: float) -> np.ndarray:
    """
    Initialize for two anchor points: create a lens/spindle shape.

    The lens is formed by two circular arcs meeting at the anchor points.
    """
    p1, p2 = points[0], points[1]
    cx, cy = (p1 + p2) / 2  # midpoint

    # Direction vector and perpendicular
    d = p2 - p1
    length = np.linalg.norm(d)
    d_norm = d / (length + 1e-8)

    # Width of lens determined by target area
    # Area of lens ≈ (2/3) * length * width for two circular arcs
    target_area = target_area_fraction * W * H
    width = target_area / (0.67 * length + 1e-8)
    width = min(width, length)  # cap width

    yy, xx = np.mgrid[:H, :W]
    coords = np.stack([xx, yy], axis=-1)  # (H, W, 2)

    # Distance from the line segment
    v = coords - p1
    t = np.clip(np.sum(v * d_norm, axis=-1) / (length + 1e-8), 0, 1)
    closest = p1 + t[..., None] * d
    dist_to_line = np.linalg.norm(coords - closest, axis=-1)

    # Lens shape: ellipse-like
    along_axis = np.sum((coords - cx) * d_norm, axis=-1)
    a = length / 2
    b = width / 2
    u = ((along_axis / (a + 1e-8))**2 + (dist_to_line / (b + 1e-8))**2 < 1).astype(np.float32)

    return u


def _init_single_point(points: np.ndarray, W: int, H: int,
                       target_area_fraction: float) -> np.ndarray:
    """Initialize for single point or empty: create disk."""
    if len(points) > 0:
        cx, cy = points[0]
    else:
        cx, cy = W / 2, H / 2

    r = np.sqrt(target_area_fraction * W * H / np.pi)
    yy, xx = np.ogrid[:H, :W]
    u = ((xx - cx)**2 + (yy - cy)**2 < r**2).astype(np.float32)
    return u


def compute_convex_hull_area(anchor_info: List[Dict], W: int, H: int) -> int:
    """
    Compute the area of the convex hull of anchor points.

    This is useful to determine if the target area will result in
    a convex (target > hull) or concave (target < hull) bubble.
    """
    from scipy.spatial import ConvexHull, Delaunay

    points = np.array([[info['x'], info['y']] for info in anchor_info])

    if len(points) < 3:
        return 0

    try:
        hull = ConvexHull(points)
        delaunay = Delaunay(points[hull.vertices])
        yy, xx = np.mgrid[:H, :W]
        coords = np.column_stack([xx.ravel(), yy.ravel()])
        inside = delaunay.find_simplex(coords) >= 0
        return int(inside.sum())
    except:
        return 0


def visualize_minimal_surface(u: np.ndarray, anchors: np.ndarray,
                              anchor_info: List[Dict],
                              save_path: Optional[str] = None,
                              title: str = "Minimal Surface Initialization"):
    """
    Visualize the minimal surface initialization.

    Parameters
    ----------
    u : ndarray (H, W)
        Binary mask of the bubble region
    anchors : ndarray (H, W)
        Anchor pixel mask
    anchor_info : list of dict
        Anchor point information
    save_path : str, optional
        Path to save the figure
    title : str
        Plot title
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = u.shape

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)

    # Create RGB image
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :] = [0.1, 0.12, 0.15]  # Background

    bubble_mask = u > 0.5
    img[bubble_mask] = [0.4, 0.8, 0.9]  # Bubble region

    lock_mask = anchors > 0
    img[lock_mask] = [1.0, 0.85, 0.2]  # Anchor regions

    ax.imshow(img, origin='lower', interpolation='nearest')

    # Draw anchor points
    for info in anchor_info:
        ax.plot(info['x'], info['y'], 'o', color='#ff5500',
               markersize=12, markeredgecolor='white', markeredgewidth=2)

    # Compute metrics
    area = int(bubble_mask.sum())
    area_frac = area / (W * H)

    ax.set_title(f"{title}\nArea: {area} pixels ({area_frac:.1%})",
                fontsize=12, color='white')
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)
    ax.tick_params(colors='gray', labelsize=9)

    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")

    plt.close()
    return fig


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def main():
    """Demo of minimal surface initialization."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Minimal Surface Initialization Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Random anchors with straight edges (area = hull)
  python minimal_surface_init.py --n-anchors 4 --area-frac 1.0

  # Convex bubble (area = 1.5x hull)
  python minimal_surface_init.py --n-anchors 4 --area-frac 1.5

  # Concave bubble (area = 0.7x hull)
  python minimal_surface_init.py --n-anchors 4 --area-frac 0.7

  # Custom anchors
  python minimal_surface_init.py --anchors '[{"side":"bottom","pos":0.2},{"side":"top","pos":0.8}]'
        """
    )

    parser.add_argument("--W", type=int, default=256, help="Grid width")
    parser.add_argument("--H", type=int, default=256, help="Grid height")
    parser.add_argument("--anchors", type=str, default=None,
                        help="Anchor specs as JSON")
    parser.add_argument("--n-anchors", type=int, default=4,
                        help="Number of random anchors")
    parser.add_argument("--area-frac", type=float, default=1.0,
                        help="Target area as fraction of hull (1.0=straight, >1=convex, <1=concave)")
    parser.add_argument("--method", type=str, default="approximate",
                        choices=["approximate", "analytic"],
                        help="Method: 'approximate' (uniform h/L) or 'analytic' (uniform κ)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="minimal_surface_init.png",
                        help="Output image path")

    args = parser.parse_args()

    print("="*60)
    print("MINIMAL SURFACE INITIALIZATION")
    print("="*60)
    print(f"Grid: {args.W} x {args.H}")
    print(f"Target area: {args.area_frac:.1%} of hull")
    print(f"Method: {args.method}")

    # Create anchors
    anchor_radius = max(8, int(0.03 * min(args.W, args.H)))

    if args.anchors:
        import json
        anchor_specs = json.loads(args.anchors)
        anchors, anchor_info = create_boundary_anchors(
            args.W, args.H, anchor_specs, anchor_radius=anchor_radius)
    else:
        anchors, anchor_info = random_boundary_anchors(
            args.W, args.H, n_anchors=args.n_anchors,
            seed=args.seed, anchor_radius=anchor_radius)

    print(f"\nAnchor points ({len(anchor_info)}):")
    for i, info in enumerate(anchor_info):
        print(f"  {i+1}. ({info['x']}, {info['y']}) on {info['side']} edge")

    # Compute convex hull area
    hull_area = compute_convex_hull_area(anchor_info, args.W, args.H)
    target_area = int(args.area_frac * hull_area) if hull_area > 0 else int(0.25 * args.W * args.H)

    print(f"\nConvex hull area: {hull_area} pixels ({100*hull_area/(args.W*args.H):.1f}% of domain)")
    print(f"Target area: {target_area} pixels ({args.area_frac:.1%} of hull)")

    if args.area_frac < 1.0:
        print("  -> Will create CONCAVE bubble (arcs curve inward)")
    elif args.area_frac > 1.0:
        print("  -> Will create CONVEX bubble (arcs curve outward)")
    else:
        print("  -> Will create straight edges (area = hull)")

    # Initialize minimal surface
    print(f"\nComputing minimal surface ({args.method} method)...")
    u, kappa = initialize_minimal_surface(anchors, anchor_info, args.area_frac,
                                          return_curvature=True, method=args.method)

    actual_area = int((u > 0.5).sum())
    print(f"Actual area: {actual_area} pixels ({100*actual_area/(args.W*args.H):.1f}%)")
    print(f"Area error: {abs(actual_area - target_area)} pixels")

    # Display solution parameters
    print("\n" + "="*60)
    print(f"SOLUTION ({args.method.upper()})")
    print("="*60)
    if args.method == 'analytic':
        print(f"Uniform curvature: κ = {kappa:.6f} (1/pixel)")
        print("  (All edges have the SAME curvature - Laplace's law)")
    else:
        print(f"Average curvature: κ ≈ {kappa:.6f} (1/pixel)")
        print("  (Edges have uniform h/L ratio, curvatures vary by edge length)")

    if abs(kappa) > 1e-10:
        R = 1.0 / abs(kappa)
        print(f"Arc radius: R = {R:.2f} pixels")
        print(f"Curvature sign: {'positive (convex)' if kappa > 0 else 'negative (concave)'}")
    else:
        print("Arc radius: R = ∞ (straight edges)")

    # Visualize
    method_label = "Analytic" if args.method == 'analytic' else "Approximate"
    visualize_minimal_surface(u, anchors, anchor_info, save_path=args.output,
                              title=f"{method_label} Minimal Surface (κ≈{kappa:.4f})")

    print("\nDone.")


if __name__ == "__main__":
    main()
