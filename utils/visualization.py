"""
Visualization utilities for image segmentation and clustering analysis.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple


def label_to_color_image(labels: np.ndarray, colors: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Map 2D integer label array to a colorful RGB image.
    If colors is None, deterministic distinct colors are generated.
    """
    h, w = labels.shape
    unique_labels = np.unique(labels)
    k = len(unique_labels)

    if colors is None:
        np.random.seed(42)
        # Generate random pleasant colors
        color_map = {lbl: (np.random.randint(40, 240),
                           np.random.randint(40, 240),
                           np.random.randint(40, 240)) for lbl in unique_labels}
    else:
        # Use provided cluster mean colors
        color_map = {lbl: tuple(map(int, colors[i % len(colors)])) for i, lbl in enumerate(unique_labels)}

    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for lbl, color in color_map.items():
        color_img[labels == lbl] = color

    return color_img


def label_to_mean_color_image(img_rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Replace each segment's pixels with the mean RGB color of that segment.
    """
    h, w = labels.shape
    mean_img = np.zeros_like(img_rgb, dtype=np.uint8)
    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        mask = (labels == lbl)
        if np.any(mask):
            mean_color = img_rgb[mask].mean(axis=0).astype(np.uint8)
            mean_img[mask] = mean_color
    return mean_img


def draw_segmentation_boundaries(img_rgb: np.ndarray, labels: np.ndarray,
                                 color: Tuple[int, int, int] = (255, 255, 0),
                                 thickness: int = 1) -> np.ndarray:
    """
    Draw yellow or colored contour boundaries of segments on top of the original RGB image.
    """
    overlay = img_rgb.copy()
    unique_labels = np.unique(labels)
    
    # Fast boundary detection using morphological gradient or Sobel on labels
    h, w = labels.shape
    boundaries = np.zeros((h, w), dtype=bool)

    # Shift horizontal & vertical
    boundaries[:-1, :] |= (labels[:-1, :] != labels[1:, :])
    boundaries[:, :-1] |= (labels[:, :-1] != labels[:, 1:])

    if thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (thickness, thickness))
        boundaries = cv2.dilate(boundaries.astype(np.uint8), kernel).astype(bool)

    overlay[boundaries] = color
    return overlay


def draw_markers_on_image(img_rgb: np.ndarray,
                          fg_points: List[Tuple[int, int]],
                          bg_points: Optional[List[Tuple[int, int]]] = None) -> np.ndarray:
    """
    Draw foreground (green circle) and background (red circle) marker points.
    Points are (x, y).
    """
    canvas = img_rgb.copy()
    for (x, y) in fg_points:
        cv2.circle(canvas, (int(x), int(y)), 6, (0, 255, 0), -1)
        cv2.circle(canvas, (int(x), int(y)), 8, (255, 255, 255), 2)

    if bg_points:
        for (x, y) in bg_points:
            cv2.circle(canvas, (int(x), int(y)), 6, (255, 0, 0), -1)
            cv2.circle(canvas, (int(x), int(y)), 8, (255, 255, 255), 2)

    return canvas


def plot_kmeans_init_centers(img_rgb: np.ndarray,
                             initial_centers: np.ndarray,
                             spatial_weight: float = 1.0) -> np.ndarray:
    """
    Draw initial K-Means++ centers on the RGB image.
    """
    h, w = img_rgb.shape[:2]
    canvas = img_rgb.copy()
    if initial_centers is None or len(initial_centers) == 0:
        return canvas

    palette = [
        (255, 0, 0), (0, 255, 0), (0, 140, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)
    ]

    for idx, center in enumerate(initial_centers):
        if len(center) >= 5:
            norm_x = center[3]
            norm_y = center[4]
            denom = 255.0 * max(spatial_weight, 1e-4)
            px = int(np.clip((norm_x / denom) * max(w - 1, 1), 0, w - 1))
            py = int(np.clip((norm_y / denom) * max(h - 1, 1), 0, h - 1))
        else:
            px = int((idx + 1) * w / (len(initial_centers) + 1))
            py = h // 2

        col = palette[idx % len(palette)]
        cv2.circle(canvas, (px, py), 9, (255, 255, 255), 3)
        cv2.circle(canvas, (px, py), 7, col, -1)
        cv2.line(canvas, (px - 14, py), (px + 14, py), (255, 255, 255), 2)
        cv2.line(canvas, (px, py - 14), (px, py + 14), (255, 255, 255), 2)
        cv2.line(canvas, (px - 12, py), (px + 12, py), col, 1)
        cv2.line(canvas, (px, py - 12), (px, py + 12), col, 1)

    return canvas


def plot_inertia_curve(inertia_history: List[float]):
    """
    Create a matplotlib figure showing convergence of Inertia J over iterations.
    """
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=120)
    iters = list(range(1, len(inertia_history) + 1))
    ax.plot(iters, inertia_history, marker='o', color='#0284C7', linewidth=2, markersize=6, label='Hàm mất mát $J$ (Inertia / SSE)')
    
    min_idx = len(inertia_history) - 1
    ax.scatter([iters[min_idx]], [inertia_history[min_idx]], color='#DC2626', s=80, zorder=5, label=f'Điểm hội tụ ({inertia_history[min_idx]:.1f})')

    ax.set_title("Đường cong hội tụ hàm mất mát Inertia $J$ qua các vòng lặp K-Means", fontsize=10.5, fontweight='bold', pad=10)
    ax.set_xlabel("Vòng lặp (Iteration $t$)", fontsize=9.5)
    ax.set_ylabel(r"Inertia $\sum ||z_i - \mu_k||^2$", fontsize=9.5)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(fontsize=8.5, loc='upper right')
    fig.tight_layout()
    return fig


def plot_meanshift_seeds_on_image(img_rgb: np.ndarray, seed_indices: np.ndarray) -> np.ndarray:
    """
    Draw initial seed points on the RGB image.
    """
    h, w = img_rgb.shape[:2]
    canvas = img_rgb.copy()
    if seed_indices is None or len(seed_indices) == 0:
        return canvas

    for idx in seed_indices:
        py = int(idx // w)
        px = int(idx % w)
        cv2.circle(canvas, (px, py), 2, (0, 255, 255), -1)

    return canvas


def plot_watershed_markers_display(img_rgb: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """
    Display markers: Foreground (Green), Background (Red), Unknown (Original image).
    """
    canvas = img_rgb.copy()
    fg_mask = (markers == 1)
    bg_mask = (markers == 2)

    overlay = canvas.copy()
    overlay[fg_mask] = (0, 230, 0)
    overlay[bg_mask] = (230, 30, 30)

    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)
    return canvas

