"""
Mean-Shift Clustering implementation in pure NumPy.
Features:
- Flat (Uniform) kernel and Gaussian kernel
- Mode-seeking trajectory recorder for convergence analysis
- Acceleration via spatial indexing (scipy.spatial.cKDTree)
- Bandwidth survey (number of modes vs. radius h)
- Comparison with scikit-learn MeanShift and OpenCV pyrMeanShiftFiltering
"""

import time
import numpy as np
from typing import Tuple, List, Dict, Optional
from scipy.spatial import cKDTree
from sklearn.cluster import MeanShift as SklearnMeanShift

try:
    from utils.image_processing import rgb_to_lab, create_labxy_features
except (ImportError, ValueError):
    from ..utils.image_processing import rgb_to_lab, create_labxy_features


class CustomMeanShift:
    def __init__(self, bandwidth: float = 25.0, kernel: str = "gaussian",
                 max_iter: int = 50, tol: float = 1e-2, merge_distance: Optional[float] = None):
        """
        bandwidth: Radius h of the neighborhood kernel
        kernel: 'flat' (uniform) or 'gaussian'
        max_iter: Maximum iterations per seed point
        tol: Convergence shift threshold
        merge_distance: Distance threshold to merge identical/adjacent modes.
                        Defaults to bandwidth / 2.
        """
        self.bandwidth = float(bandwidth)
        self.kernel = kernel.lower()
        self.max_iter = max_iter
        self.tol = tol
        self.merge_distance = merge_distance if merge_distance is not None else (self.bandwidth * 0.5)

        self.cluster_centers_ = None
        self.labels_ = None
        self.trajectories_ = []  # For convergence visualization

    def _apply_kernel(self, distances: np.ndarray) -> np.ndarray:
        """Compute weights using selected kernel on Euclidean distances."""
        if self.kernel == "flat":
            # Uniform kernel: weight = 1 for all points within bandwidth
            return np.ones_like(distances, dtype=np.float32)
        elif self.kernel == "gaussian":
            # Gaussian kernel: K(d) = exp(-d^2 / (2 * h^2))
            return np.exp(-0.5 * (distances / self.bandwidth) ** 2)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel}")

    def fit(self, X: np.ndarray, seeds: Optional[np.ndarray] = None,
            track_trajectories: bool = False, max_trajectories: int = 8) -> "CustomMeanShift":
        """
        Fit Mean-Shift on feature points X.
        Uses cKDTree for efficient radius neighbor queries.
        """
        X = np.asarray(X, dtype=np.float32)
        n_samples, n_features = X.shape
        tree = cKDTree(X)

        if seeds is None:
            # Subsample seeds if dataset is large to maintain interactive performance
            if n_samples > 1000:
                # Giới hạn mầm hạt giống ~100 điểm phân bố đều để đảm bảo phản hồi tương tác tức thì
                step = max(1, n_samples // 100)
                seed_indices = np.arange(0, n_samples, step)
                seeds = X[seed_indices].copy()
                self.seed_indices_ = seed_indices
            else:
                seeds = X.copy()
                self.seed_indices_ = np.arange(n_samples)
        else:
            seeds = np.asarray(seeds, dtype=np.float32)
            self.seed_indices_ = None

        self.seeds_ = seeds.copy()

        n_seeds = len(seeds)
        converged_points = np.zeros_like(seeds)
        self.trajectories_ = []

        # Determine which seeds to track for trajectory visualization
        track_indices = set()
        if track_trajectories and n_seeds > 0:
            track_indices = set(np.linspace(0, n_seeds - 1, min(n_seeds, max_trajectories), dtype=int))

        for idx, seed in enumerate(seeds):
            current_x = seed.copy()
            traj = [current_x.copy()] if idx in track_indices else None

            for it in range(self.max_iter):
                # Query all points within radius bandwidth h
                neighbor_indices = tree.query_ball_point(current_x, r=self.bandwidth)
                if not neighbor_indices:
                    break

                neighbors = X[neighbor_indices]
                diffs = neighbors - current_x
                dists = np.linalg.norm(diffs, axis=1)

                weights = self._apply_kernel(dists)
                sum_weights = np.sum(weights)

                if sum_weights < 1e-7:
                    break

                # Mean shift computation: m(x) = sum(w * x_i) / sum(w) - current_x
                new_x = np.sum(weights[:, None] * neighbors, axis=0) / sum_weights
                shift = np.linalg.norm(new_x - current_x)
                current_x = new_x

                if traj is not None:
                    traj.append(current_x.copy())

                if shift < self.tol:
                    break

            converged_points[idx] = current_x
            if traj is not None:
                self.trajectories_.append(np.array(traj))

        # Merge modes that converged within merge_distance
        modes = []
        for pt in converged_points:
            if not modes:
                modes.append(pt)
            else:
                dists = np.linalg.norm(np.array(modes) - pt, axis=1)
                if np.min(dists) > self.merge_distance:
                    modes.append(pt)

        self.cluster_centers_ = np.array(modes, dtype=np.float32)

        # Assign all original samples X to the nearest discovered mode
        mode_tree = cKDTree(self.cluster_centers_)
        _, labels = mode_tree.query(X)
        self.labels_ = labels

        return self


def segment_image_meanshift(img_rgb: np.ndarray, bandwidth: float = 20.0,
                            kernel: str = "gaussian", use_spatial: bool = False,
                            spatial_weight: float = 0.3, max_iter: int = 40,
                            track_trajectories: bool = True) -> Dict:
    """
    Mean-Shift image segmentation pipeline.
    use_spatial=True uses (L, a, b, x, y); False uses (L, a, b).
    """
    start_time = time.perf_counter()
    h, w = img_rgb.shape[:2]

    if use_spatial:
        features, shape = create_labxy_features(img_rgb, spatial_weight=spatial_weight)
    else:
        lab = rgb_to_lab(img_rgb)
        features = lab.reshape(-1, 3)
        shape = (h, w)

    model = CustomMeanShift(bandwidth=bandwidth, kernel=kernel, max_iter=max_iter)
    model.fit(features, track_trajectories=track_trajectories)

    elapsed_time = (time.perf_counter() - start_time) * 1000.0  # ms
    labels_2d = model.labels_.reshape(shape)

    return {
        "labels": labels_2d,
        "model": model,
        "elapsed_ms": elapsed_time,
        "n_clusters": len(model.cluster_centers_),
        "cluster_centers": model.cluster_centers_,
        "seeds": getattr(model, "seeds_", None),
        "seed_indices": getattr(model, "seed_indices_", None),
        "trajectories": model.trajectories_,
        "shape": shape
    }


def survey_meanshift_bandwidth(img_rgb: np.ndarray,
                               bandwidths: List[float] = [12.0, 18.0, 25.0, 35.0, 50.0],
                               kernel: str = "gaussian") -> List[Dict]:
    """
    Survey the effect of changing bandwidth h on cluster count and runtime.
    """
    results = []
    for bw in bandwidths:
        res = segment_image_meanshift(img_rgb, bandwidth=bw, kernel=kernel,
                                      use_spatial=False, max_iter=30, track_trajectories=False)
        results.append({
            "bandwidth": bw,
            "n_clusters": res["n_clusters"],
            "elapsed_ms": res["elapsed_ms"],
            "labels": res["labels"]
        })
    return results


def compare_meanshift_implementations(X: np.ndarray, bandwidth: float = 25.0,
                                     kernel: str = "gaussian") -> Dict:
    """
    Benchmark custom MeanShift against scikit-learn MeanShift on feature subset X.
    """
    # 1. Custom MeanShift
    start = time.perf_counter()
    custom_model = CustomMeanShift(bandwidth=bandwidth, kernel=kernel, max_iter=40)
    custom_model.fit(X)
    custom_time = (time.perf_counter() - start) * 1000.0

    # 2. Sklearn MeanShift
    start = time.perf_counter()
    sk_model = SklearnMeanShift(bandwidth=bandwidth, bin_seeding=True, max_iter=40)
    sk_model.fit(X)
    sk_time = (time.perf_counter() - start) * 1000.0

    return {
        "custom_time_ms": custom_time,
        "sklearn_time_ms": sk_time,
        "custom_n_clusters": len(custom_model.cluster_centers_),
        "sklearn_n_clusters": len(sk_model.cluster_centers_),
        "custom_labels": custom_model.labels_,
        "sklearn_labels": sk_model.labels_
    }
