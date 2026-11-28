"""
K-Means Clustering implementation in pure NumPy on (L, a, b, x, y) space.
Includes:
- K-Means++ initialization & Random initialization
- Convergence tracking (Inertia history)
- Automatic K selection using Silhouette Score
- Benchmarking and comparison with scikit-learn KMeans
"""

import time
import numpy as np
from typing import Tuple, List, Dict, Optional
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score as sklearn_silhouette

try:
    from utils.image_processing import create_labxy_features
except (ImportError, ValueError):
    from ..utils.image_processing import create_labxy_features


class CustomKMeans:
    def __init__(self, n_clusters: int = 5, init: str = "k-means++",
                 max_iter: int = 100, tol: float = 1e-4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.inertia_history_ = []
        self.n_iter_ = 0

    def _init_centers(self, X: np.ndarray) -> np.ndarray:
        """Initialize cluster centers using random choice or k-means++ algorithm."""
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape

        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        elif self.init == "k-means++":
            # 1. Pick first center uniformly at random
            centers = np.empty((self.n_clusters, n_features), dtype=X.dtype)
            first_idx = rng.randint(0, n_samples)
            centers[0] = X[first_idx]

            # 2. Compute distance of each point to the closest center already chosen
            # Keep track of min squared distance for all points
            closest_dist_sq = np.sum((X - centers[0]) ** 2, axis=1)

            for c in range(1, self.n_clusters):
                # Probability proportional to D(x)^2
                sum_sq = np.sum(closest_dist_sq)
                if sum_sq == 0:
                    probs = np.ones(n_samples) / n_samples
                else:
                    probs = closest_dist_sq / sum_sq

                # Sample next center
                cumulative_probs = np.cumsum(probs)
                r = rng.rand()
                next_idx = np.searchsorted(cumulative_probs, r)
                next_idx = min(next_idx, n_samples - 1)
                centers[c] = X[next_idx]

                # Update closest squared distance
                new_dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
                closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

            return centers
        else:
            raise ValueError(f"Unknown init method: {self.init}")

    def fit(self, X: np.ndarray) -> "CustomKMeans":
        """
        Fit K-Means to feature array X of shape (N, D).
        Uses chunked vectorized squared distances for memory efficiency.
        """
        X = np.asarray(X, dtype=np.float32)
        n_samples, n_features = X.shape
        self.cluster_centers_ = self._init_centers(X)
        self.initial_centers_ = self.cluster_centers_.copy()
        self.inertia_history_ = []

        for iteration in range(self.max_iter):
            # Compute distance matrix (n_samples, n_clusters)
            # ||x - c||^2 = ||x||^2 - 2 x c^T + ||c||^2
            # For numerical stability and efficiency:
            dist_sq = np.zeros((n_samples, self.n_clusters), dtype=np.float32)
            for k in range(self.n_clusters):
                diff = X - self.cluster_centers_[k]
                dist_sq[:, k] = np.sum(diff * diff, axis=1)

            # Assign labels
            new_labels = np.argmin(dist_sq, axis=1)
            min_dist_sq = dist_sq[np.arange(n_samples), new_labels]
            inertia = float(np.sum(min_dist_sq))
            self.inertia_history_.append(inertia)

            # Compute new centroids
            new_centers = np.zeros_like(self.cluster_centers_)
            counts = np.bincount(new_labels, minlength=self.n_clusters)

            for k in range(self.n_clusters):
                if counts[k] > 0:
                    new_centers[k] = np.mean(X[new_labels == k], axis=0)
                else:
                    # Handle empty cluster: reinitialize with the point furthest from any center
                    furthest_idx = np.argmax(min_dist_sq)
                    new_centers[k] = X[furthest_idx]

            # Check convergence
            center_shift = np.max(np.linalg.norm(new_centers - self.cluster_centers_, axis=1))
            self.cluster_centers_ = new_centers
            self.labels_ = new_labels
            self.inertia_ = inertia
            self.n_iter_ = iteration + 1

            if center_shift < self.tol:
                break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict closest cluster for each point in X."""
        X = np.asarray(X, dtype=np.float32)
        dist_sq = np.zeros((len(X), self.n_clusters), dtype=np.float32)
        for k in range(self.n_clusters):
            diff = X - self.cluster_centers_[k]
            dist_sq[:, k] = np.sum(diff * diff, axis=1)
        return np.argmin(dist_sq, axis=1)


def compute_silhouette(X: np.ndarray, labels: np.ndarray, sample_size: int = 2500,
                       random_state: int = 42) -> float:
    """
    Calculate Silhouette Score for clustering validation.
    Applies stratified random sampling for speed on large image grids.
    """
    n_samples = len(X)
    unique_labels = np.unique(labels)
    if len(unique_labels) <= 1 or len(unique_labels) >= n_samples:
        return -1.0

    if n_samples > sample_size:
        rng = np.random.RandomState(random_state)
        indices = rng.choice(n_samples, size=sample_size, replace=False)
        X_sub = X[indices]
        labels_sub = labels[indices]
    else:
        X_sub = X
        labels_sub = labels

    try:
        score = float(sklearn_silhouette(X_sub, labels_sub, metric="euclidean"))
    except Exception:
        score = -1.0
    return score


def auto_select_k_kmeans(X: np.ndarray, k_range: Tuple[int, int] = (2, 8),
                         sample_size: int = 2000, random_state: int = 42) -> Dict:
    """
    Evaluate multiple K values and automatically choose the optimal K
    maximizing the Silhouette score.
    Returns dictionary with scores, inertias, and best K.
    """
    k_values = list(range(k_range[0], k_range[1] + 1))
    silhouette_scores = []
    inertias = []
    models = {}

    for k in k_values:
        model = CustomKMeans(n_clusters=k, init="k-means++", max_iter=60, random_state=random_state)
        model.fit(X)
        score = compute_silhouette(X, model.labels_, sample_size=sample_size, random_state=random_state)
        silhouette_scores.append(score)
        inertias.append(model.inertia_)
        models[k] = model

    best_idx = int(np.argmax(silhouette_scores))
    best_k = k_values[best_idx]

    return {
        "k_values": k_values,
        "silhouette_scores": silhouette_scores,
        "inertias": inertias,
        "best_k": best_k,
        "best_model": models[best_k]
    }


def segment_image_kmeans(img_rgb: np.ndarray, n_clusters: int = 5,
                         spatial_weight: float = 0.5, init: str = "k-means++",
                         auto_k: bool = False, k_range: Tuple[int, int] = (2, 7),
                         random_state: int = 42) -> Dict:
    """
    Complete pipeline to segment an image using CustomKMeans on (L, a, b, x, y).
    """
    features, shape = create_labxy_features(img_rgb, spatial_weight=spatial_weight)
    start_time = time.perf_counter()

    auto_k_results = None
    if auto_k:
        auto_k_results = auto_select_k_kmeans(features, k_range=k_range, random_state=random_state)
        model = auto_k_results["best_model"]
        chosen_k = auto_k_results["best_k"]
    else:
        model = CustomKMeans(n_clusters=n_clusters, init=init, random_state=random_state)
        model.fit(features)
        chosen_k = n_clusters

    elapsed_time = (time.perf_counter() - start_time) * 1000.0  # ms
    labels_2d = model.labels_.reshape(shape)

    return {
        "labels": labels_2d,
        "model": model,
        "elapsed_ms": elapsed_time,
        "k": chosen_k,
        "inertia": model.inertia_,
        "inertia_history": model.inertia_history_,
        "initial_centers": getattr(model, "initial_centers_", None),
        "cluster_centers": model.cluster_centers_,
        "auto_k_results": auto_k_results
    }


def compare_kmeans_implementations(X: np.ndarray, n_clusters: int = 5,
                                  random_state: int = 42) -> Dict:
    """
    Benchmark custom NumPy KMeans against scikit-learn KMeans.
    """
    # 1. Custom KMeans
    start = time.perf_counter()
    custom_model = CustomKMeans(n_clusters=n_clusters, init="k-means++", random_state=random_state)
    custom_model.fit(X)
    custom_time = (time.perf_counter() - start) * 1000.0

    # 2. Sklearn KMeans
    start = time.perf_counter()
    sk_model = SklearnKMeans(n_clusters=n_clusters, init="k-means++", n_init=1, random_state=random_state)
    sk_model.fit(X)
    sk_time = (time.perf_counter() - start) * 1000.0

    # Adjusted Rand Index between the two labelings
    ari = float(adjusted_rand_score(custom_model.labels_, sk_model.labels_))

    return {
        "custom_time_ms": custom_time,
        "sklearn_time_ms": sk_time,
        "custom_inertia": custom_model.inertia_,
        "sklearn_inertia": float(sk_model.inertia_),
        "ari_agreement": ari,
        "custom_labels": custom_model.labels_,
        "sklearn_labels": sk_model.labels_
    }
