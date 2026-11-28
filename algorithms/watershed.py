"""
Marker-Controlled Watershed Segmentation implementation from scratch.
Includes:
- Meyer's Flooding algorithm via priority queue (min-heap)
- Distance transform peak extraction for automatic marker generation
- Interactive seed marker support
- Side-by-side comparison of naive over-segmentation vs. marker-controlled
- Verification against OpenCV cv2.watershed and skimage.segmentation.watershed
"""

import heapq
import time
import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional
from scipy import ndimage
from skimage.segmentation import watershed as skimage_watershed

try:
    from utils.image_processing import compute_gradient_magnitude, compute_distance_transform
except (ImportError, ValueError):
    from ..utils.image_processing import compute_gradient_magnitude, compute_distance_transform


def extract_markers_from_distance_transform(img_rgb: np.ndarray,
                                            threshold_ratio: float = 0.4,
                                            min_distance: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate clean markers using Euclidean Distance Transform:
    1. Threshold foreground mask (Otsu + Morphological opening)
    2. Compute distance transform to background
    3. Identify local maxima of distance transform as markers
    Returns:
        markers: (H, W) int32 labeled array (1..M, 0 for unlabeled)
        dist_transform: (H, W) float32 distance map
        gradient: (H, W) float32 gradient magnitude
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # Compute morphological gradient or Sobel gradient
    gradient = compute_gradient_magnitude(img_rgb)

    # 1. Binarize using Otsu's thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Noise removal with morphological opening
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # Sure background area via dilation
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # 2. Distance transform on foreground
    dist_transform = compute_distance_transform(opening)

    # Sure foreground area: threshold distance transform
    max_dist = dist_transform.max()
    if max_dist > 0:
        _, sure_fg = cv2.threshold(dist_transform, threshold_ratio * max_dist, 255, cv2.THRESH_BINARY)
    else:
        sure_fg = np.zeros_like(opening)

    sure_fg = np.uint8(sure_fg)

    # Finding unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marker labeling
    num_markers, markers = cv2.connectedComponents(sure_fg)

    # Add one to all labels so sure background is not 0, but 1
    markers = markers + 1
    # Mark the unknown region as 0
    markers[unknown == 255] = 0

    return markers.astype(np.int32), dist_transform, gradient


def create_interactive_markers(shape: Tuple[int, int],
                               fg_points: List[Tuple[int, int]],
                               bg_points: Optional[List[Tuple[int, int]]] = None,
                               radius: int = 4) -> np.ndarray:
    """
    Create a marker map from user-clicked foreground and background points.
    Marker 1 = Foreground, Marker 2 = Background, 0 = Unlabeled.
    """
    h, w = shape
    markers = np.zeros((h, w), dtype=np.int32)

    # Draw foreground marker spots
    for (x, y) in fg_points:
        cv2.circle(markers, (int(x), int(y)), radius, 1, -1)

    if bg_points:
        for (x, y) in bg_points:
            cv2.circle(markers, (int(x), int(y)), radius, 2, -1)
    else:
        # Default background marker: outer 3-pixel border of the image
        markers[:3, :] = 2
        markers[-3:, :] = 2
        markers[:, :3] = 2
        markers[:, -3:] = 2

    return markers


def custom_watershed_flooding(gradient: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """
    Custom Meyer's Watershed Flooding Algorithm implemented in pure Python/NumPy using Min-Heap.
    gradient: (H, W) float32 topographic surface
    markers: (H, W) int32 marker seeds (labels > 0 are seeds; 0 is unlabeled)
    Returns:
        labels: (H, W) int32 segmentation mask with flooded labels.
    """
    h, w = gradient.shape
    labels = markers.copy().astype(np.int32)
    gradient = gradient.astype(np.float32)

    # Priority queue: items are (priority, y, x, label)
    # Using a flat counter for tie-breaking in heap
    pqueue = []
    counter = 0

    # 4-connected neighbors offsets
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    # Initialize priority queue with boundary pixels of markers
    in_queue = np.zeros((h, w), dtype=bool)

    # Find initial seed pixels
    seed_ys, seed_xs = np.nonzero(labels > 0)
    for y, x in zip(seed_ys, seed_xs):
        lbl = labels[y, x]
        for dy, dx in neighbors:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                if labels[ny, nx] == 0 and not in_queue[ny, nx]:
                    heapq.heappush(pqueue, (gradient[ny, nx], counter, ny, nx, lbl))
                    counter += 1
                    in_queue[ny, nx] = True

    # Flooding process
    while pqueue:
        grad_val, _, y, x, lbl = heapq.heappop(pqueue)

        if labels[y, x] == 0:
            labels[y, x] = lbl

            # Inspect 4-neighbors
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if labels[ny, nx] == 0 and not in_queue[ny, nx]:
                        heapq.heappush(pqueue, (gradient[ny, nx], counter, ny, nx, lbl))
                        counter += 1
                        in_queue[ny, nx] = True

    return labels


def naive_watershed_without_markers(gradient: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Standard naive watershed without marker control:
    Every regional minimum in the gradient image acts as a seed.
    Demonstrates severe over-segmentation!
    """
    h, w = gradient.shape
    # Find local minima in gradient using 3x3 footprint
    local_min = ndimage.minimum_filter(gradient, size=3) == gradient
    minima_labels, num_minima = ndimage.label(local_min)
    
    # Run flooding on all regional minima
    flooded_labels = custom_watershed_flooding(gradient, minima_labels)
    return flooded_labels, num_minima


def segment_image_watershed(img_rgb: np.ndarray,
                            use_markers: bool = True,
                            interactive_seeds: Optional[Dict] = None,
                            threshold_ratio: float = 0.4) -> Dict:
    """
    End-to-end Watershed segmentation pipeline.
    Compares naive vs marker-controlled watershed.
    """
    start_time = time.perf_counter()
    gradient = compute_gradient_magnitude(img_rgb)
    h, w = img_rgb.shape[:2]

    if not use_markers:
        # Run naive watershed to show over-segmentation
        labels, n_basins = naive_watershed_without_markers(gradient)
        elapsed_time = (time.perf_counter() - start_time) * 1000.0
        return {
            "labels": labels,
            "n_basins": n_basins,
            "elapsed_ms": elapsed_time,
            "gradient": gradient,
            "dist_transform": None,
            "markers": None,
            "type": "naive_oversegmented"
        }

    # Marker-controlled Watershed
    if interactive_seeds is not None:
        markers = create_interactive_markers(
            (h, w),
            fg_points=interactive_seeds.get("fg", []),
            bg_points=interactive_seeds.get("bg", None)
        )
        dist_transform = None
    else:
        markers, dist_transform, _ = extract_markers_from_distance_transform(
            img_rgb, threshold_ratio=threshold_ratio
        )

    labels = custom_watershed_flooding(gradient, markers)
    elapsed_time = (time.perf_counter() - start_time) * 1000.0

    return {
        "labels": labels,
        "n_basins": len(np.unique(labels)),
        "elapsed_ms": elapsed_time,
        "gradient": gradient,
        "dist_transform": dist_transform,
        "markers": markers,
        "type": "marker_controlled"
    }


def compare_watershed_implementations(img_rgb: np.ndarray, markers: np.ndarray) -> Dict:
    """
    Compare Custom Meyer's Watershed against cv2.watershed and skimage.segmentation.watershed.
    """
    gradient = compute_gradient_magnitude(img_rgb)

    # 1. Custom Watershed
    t0 = time.perf_counter()
    custom_labels = custom_watershed_flooding(gradient, markers)
    t_custom = (time.perf_counter() - t0) * 1000.0

    # 2. OpenCV cv2.watershed (requires 3-channel 8-bit image and int32 markers)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2_markers = markers.copy().astype(np.int32)
    t0 = time.perf_counter()
    cv2.watershed(img_bgr, cv2_markers)
    t_cv2 = (time.perf_counter() - t0) * 1000.0

    # 3. Skimage watershed
    t0 = time.perf_counter()
    sk_labels = skimage_watershed(gradient, markers=markers)
    t_skimage = (time.perf_counter() - t0) * 1000.0

    return {
        "custom_time_ms": t_custom,
        "cv2_time_ms": t_cv2,
        "skimage_time_ms": t_skimage,
        "custom_labels": custom_labels,
        "cv2_labels": cv2_markers,
        "skimage_labels": sk_labels
    }
