"""
Custom SLIC (Simple Linear Iterative Clustering) Superpixel implementation in pure NumPy.
Based on Achanta et al. (IEEE TPAMI 2012).
Features:
- CIELAB color space + spatial distance normalization
- Gradient-based center perturbation (lowest gradient in 3x3)
- Local 2S x 2S neighborhood search
- Compactness parameter (m) and grid step (S) control
- Connected component post-processing (enforce connectivity)
- Benchmarking and comparison with skimage.segmentation.slic
"""

import time
import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional
from scipy import ndimage
from skimage.segmentation import slic as skimage_slic

try:
    from utils.image_processing import rgb_to_lab, compute_gradient_magnitude
except (ImportError, ValueError):
    from ..utils.image_processing import rgb_to_lab, compute_gradient_magnitude


class CustomSLIC:
    def __init__(self, n_segments: int = 150, compactness: float = 10.0,
                 max_iter: int = 10, enforce_connectivity: bool = True,
                 min_size_factor: float = 0.25):
        """
        n_segments: Target number of superpixels (K)
        compactness: Balances color proximity and spatial proximity (m)
        max_iter: Number of clustering iterations (typically 5-10)
        enforce_connectivity: Whether to merge small disconnected components
        min_size_factor: Minimum component size relative to S*S
        """
        self.n_segments = n_segments
        self.compactness = float(compactness)
        self.max_iter = max_iter
        self.enforce_connectivity = enforce_connectivity
        self.min_size_factor = min_size_factor

        self.cluster_centers_ = None
        self.labels_ = None
        self.step_ = 0

    def _init_centers(self, lab: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """
        Sample K initial centers on a regular grid spaced S = sqrt(N/K) apart.
        Perturb centers to local minimum gradient in 3x3 neighborhood.
        """
        h, w = lab.shape[:2]
        n_pixels = h * w
        s = int(np.sqrt(n_pixels / float(self.n_segments)))
        s = max(s, 2)
        self.step_ = s

        # Sample grid points
        centers = []
        for y in range(s // 2, h, s):
            for x in range(s // 2, w, s):
                # Search 3x3 window around (x, y) for lowest gradient
                min_grad = float("inf")
                best_x, best_y = x, y
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w:
                            if grad[ny, nx] < min_grad:
                                min_grad = grad[ny, nx]
                                best_y, best_x = ny, nx

                # Center representation: [L, a, b, x, y]
                l, a, b = lab[best_y, best_x]
                centers.append([l, a, b, float(best_x), float(best_y)])

        return np.array(centers, dtype=np.float32)

    def fit(self, img_rgb: np.ndarray) -> "CustomSLIC":
        """
        Execute SLIC clustering on RGB image.
        """
        h, w = img_rgb.shape[:2]
        lab = rgb_to_lab(img_rgb)
        grad = compute_gradient_magnitude(img_rgb)

        centers = self._init_centers(lab, grad)
        k_actual = len(centers)
        s = self.step_
        m = self.compactness

        # Distance map and label map
        dist_map = np.full((h, w), np.inf, dtype=np.float32)
        labels = np.full((h, w), -1, dtype=np.int32)

        # Coordinate grids
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        for iteration in range(self.max_iter):
            dist_map.fill(np.inf)

            # Local 2S x 2S search for each center
            for k in range(k_actual):
                ck = centers[k]
                cl, ca, cb, cx, cy = ck

                # Bounding box of 2S x 2S region
                x_min = max(int(cx - s), 0)
                x_max = min(int(cx + s + 1), w)
                y_min = max(int(cy - s), 0)
                y_max = min(int(cy + s + 1), h)

                if x_min >= x_max or y_min >= y_max:
                    continue

                # Local slices
                sub_lab = lab[y_min:y_max, x_min:x_max]
                sub_xx = xx[y_min:y_max, x_min:x_max]
                sub_yy = yy[y_min:y_max, x_min:x_max]

                # Color distance dc
                d_color_sq = (
                    (sub_lab[:, :, 0] - cl) ** 2 +
                    (sub_lab[:, :, 1] - ca) ** 2 +
                    (sub_lab[:, :, 2] - cb) ** 2
                )
                # Spatial distance ds
                d_spatial_sq = (sub_xx - cx) ** 2 + (sub_yy - cy) ** 2

                # Combined distance D = sqrt(dc^2 + (m/S)^2 * ds^2)
                d_combined_sq = d_color_sq + ((m / float(s)) ** 2) * d_spatial_sq

                # Update labels where this center is closer
                mask = d_combined_sq < dist_map[y_min:y_max, x_min:x_max]
                sub_dist = dist_map[y_min:y_max, x_min:x_max]
                sub_lbls = labels[y_min:y_max, x_min:x_max]

                sub_dist[mask] = d_combined_sq[mask]
                sub_lbls[mask] = k

            # Update cluster centers to mean of assigned pixels
            for k in range(k_actual):
                assigned_mask = (labels == k)
                if np.any(assigned_mask):
                    mean_l = np.mean(lab[assigned_mask, 0])
                    mean_a = np.mean(lab[assigned_mask, 1])
                    mean_b = np.mean(lab[assigned_mask, 2])
                    mean_x = np.mean(xx[assigned_mask])
                    mean_y = np.mean(yy[assigned_mask])
                    centers[k] = [mean_l, mean_a, mean_b, mean_x, mean_y]

        # Handle any remaining unassigned pixels (-1) by nearest center
        unassigned = (labels == -1)
        if np.any(unassigned):
            center_coords = centers[:, 3:5]  # (x, y)
            for y in range(h):
                for x in range(w):
                    if labels[y, x] == -1:
                        dists = (center_coords[:, 0] - x) ** 2 + (center_coords[:, 1] - y) ** 2
                        labels[y, x] = int(np.argmin(dists))

        # Enforce connectivity
        if self.enforce_connectivity:
            labels = self._enforce_connectivity(labels, min_size=int(s * s * self.min_size_factor))

        self.cluster_centers_ = centers
        self.labels_ = labels
        return self

    def _enforce_connectivity(self, labels: np.ndarray, min_size: int = 10) -> np.ndarray:
        """
        Merge small disconnected segments into their largest neighboring superpixel.
        """
        h, w = labels.shape
        cleaned_labels = labels.copy()
        unique_labels = np.unique(labels)

        for lbl in unique_labels:
            mask = (labels == lbl)
            labeled_comp, num_comp = ndimage.label(mask)
            if num_comp <= 1:
                continue

            sizes = ndimage.sum(mask, labeled_comp, range(1, num_comp + 1))
            # Merge components smaller than min_size
            for c_idx, sz in enumerate(sizes, start=1):
                if sz < min_size:
                    comp_mask = (labeled_comp == c_idx)
                    dilated = ndimage.binary_dilation(comp_mask)
                    neighbor_mask = dilated & (~comp_mask)
                    neighbor_labels = cleaned_labels[neighbor_mask]
                    # Filter out current label
                    neighbor_labels = neighbor_labels[neighbor_labels != lbl]
                    if len(neighbor_labels) > 0:
                        # Assign to most frequent adjacent neighbor
                        majority_lbl = np.bincount(neighbor_labels).argmax()
                        cleaned_labels[comp_mask] = majority_lbl

        return cleaned_labels


def segment_image_slic(img_rgb: np.ndarray, n_segments: int = 150,
                       compactness: float = 10.0, max_iter: int = 10,
                       enforce_connectivity: bool = True) -> Dict:
    """
    SLIC superpixel pipeline with timing.
    """
    start_time = time.perf_counter()
    slic_model = CustomSLIC(
        n_segments=n_segments,
        compactness=compactness,
        max_iter=max_iter,
        enforce_connectivity=enforce_connectivity
    )
    slic_model.fit(img_rgb)
    elapsed_time = (time.perf_counter() - start_time) * 1000.0  # ms

    actual_segments = len(np.unique(slic_model.labels_))

    return {
        "labels": slic_model.labels_,
        "n_segments_target": n_segments,
        "n_segments_actual": actual_segments,
        "elapsed_ms": elapsed_time,
        "step_s": slic_model.step_,
        "compactness": compactness
    }


def compare_slic_implementations(img_rgb: np.ndarray, n_segments: int = 150,
                                compactness: float = 10.0) -> Dict:
    """
    Benchmark custom NumPy SLIC against skimage.segmentation.slic.
    """
    # 1. Custom SLIC
    t0 = time.perf_counter()
    custom_model = CustomSLIC(n_segments=n_segments, compactness=compactness, max_iter=10)
    custom_model.fit(img_rgb)
    t_custom = (time.perf_counter() - t0) * 1000.0

    # 2. Skimage SLIC
    t0 = time.perf_counter()
    sk_labels = skimage_slic(img_rgb, n_segments=n_segments, compactness=compactness,
                             start_label=0, channel_axis=-1)
    t_skimage = (time.perf_counter() - t0) * 1000.0

    return {
        "custom_time_ms": t_custom,
        "skimage_time_ms": t_skimage,
        "custom_n_segments": len(np.unique(custom_model.labels_)),
        "skimage_n_segments": len(np.unique(sk_labels)),
        "custom_labels": custom_model.labels_,
        "skimage_labels": sk_labels
    }
