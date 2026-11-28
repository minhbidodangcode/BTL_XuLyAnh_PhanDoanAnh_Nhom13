"""
Quantitative Evaluation Metrics for Image Segmentation and Superpixels.
Includes:
- IoU (Intersection over Union) / Jaccard Index
- Dice Coefficient (F1-score)
- Probabilistic Rand Index (PRI)
- Variation of Information (VI)
- Boundary Recall (BR)
- Comprehensive Benchmark Suite
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, Union
from scipy import ndimage


def compute_iou(mask_pred: np.ndarray, mask_gt: np.ndarray) -> float:
    """
    Compute Intersection over Union (IoU) for binary masks.
    """
    p = (mask_pred > 0).astype(bool)
    g = (mask_gt > 0).astype(bool)

    intersection = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)


def compute_dice(mask_pred: np.ndarray, mask_gt: np.ndarray) -> float:
    """
    Compute Dice Coefficient for binary masks.
    Dice = 2 * |P & G| / (|P| + |G|)
    """
    p = (mask_pred > 0).astype(bool)
    g = (mask_gt > 0).astype(bool)

    intersection = np.logical_and(p, g).sum()
    total = p.sum() + g.sum()

    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(2.0 * intersection) / float(total)


def compute_contingency_matrix(labels_pred: np.ndarray, labels_gt: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Fast computation of contingency matrix C where C[i, j] = |S_i & G_j|.
    Returns (C, N) where N is total number of pixels.
    """
    p_flat = labels_pred.ravel()
    g_flat = labels_gt.ravel()
    n = len(p_flat)

    # Remap labels to 0..K-1
    _, p_idx = np.unique(p_flat, return_inverse=True)
    _, g_idx = np.unique(g_flat, return_inverse=True)

    n_p = int(p_idx.max() + 1)
    n_g = int(g_idx.max() + 1)

    # Use bincount with 2D stride
    flat_indices = p_idx * n_g + g_idx
    contingency = np.bincount(flat_indices, minlength=n_p * n_g).reshape(n_p, n_g)
    return contingency, n


def compute_pri(labels_pred: np.ndarray, labels_gt: np.ndarray) -> float:
    """
    Probabilistic Rand Index (PRI) between predicted segmentation and ground truth.
    Evaluates pairwise label agreement in O(K_p * K_g) using contingency table:
    PRI = 1 - (sum a_i(a_i-1) + sum b_j(b_j-1) - 2 * sum C_ij(C_ij-1)) / (2 * (N choose 2))
    """
    c, n = compute_contingency_matrix(labels_pred, labels_gt)
    if n <= 1:
        return 1.0

    n_pairs = n * (n - 1) / 2.0

    sum_c = np.sum(c * (c - 1)) / 2.0
    a = np.sum(c, axis=1)
    b = np.sum(c, axis=0)

    sum_a = np.sum(a * (a - 1)) / 2.0
    sum_b = np.sum(b * (b - 1)) / 2.0

    # Agreed pairs = same_in_both + diff_in_both
    # diff_in_both = n_pairs - sum_a - sum_b + sum_c
    # pri = (sum_c + diff_in_both) / n_pairs
    agreed_pairs = sum_c + (n_pairs - sum_a - sum_b + sum_c)
    pri = agreed_pairs / n_pairs
    return float(np.clip(pri, 0.0, 1.0))


def compute_vi(labels_pred: np.ndarray, labels_gt: np.ndarray) -> float:
    """
    Variation of Information (VI) between predicted labels and ground truth.
    VI(S, G) = H(S) + H(G) - 2 * I(S, G)
    Lower values indicate higher similarity (0 = identical).
    """
    c, n = compute_contingency_matrix(labels_pred, labels_gt)
    if n == 0:
        return 0.0

    p_xy = c / float(n)
    p_x = np.sum(p_xy, axis=1)
    p_y = np.sum(p_xy, axis=0)

    # Entropy H(X)
    eps = 1e-12
    p_x_nz = p_x[p_x > 0]
    h_x = -np.sum(p_x_nz * np.log2(p_x_nz + eps))

    # Entropy H(Y)
    p_y_nz = p_y[p_y > 0]
    h_y = -np.sum(p_y_nz * np.log2(p_y_nz + eps))

    # Mutual Information I(X, Y)
    nz_mask = p_xy > 0
    p_xy_nz = p_xy[nz_mask]
    px_outer_py = np.outer(p_x, p_y)[nz_mask]
    i_xy = np.sum(p_xy_nz * np.log2((p_xy_nz + eps) / (px_outer_py + eps)))

    vi = h_x + h_y - 2.0 * i_xy
    return float(max(vi, 0.0))


def extract_boundary_mask(labels: np.ndarray) -> np.ndarray:
    """Extract 1-pixel boundary mask from a 2D label array."""
    h, w = labels.shape
    boundaries = np.zeros((h, w), dtype=bool)
    boundaries[:-1, :] |= (labels[:-1, :] != labels[1:, :])
    boundaries[:, :-1] |= (labels[:, :-1] != labels[:, 1:])
    return boundaries


def compute_boundary_recall(labels_pred: np.ndarray, labels_gt: np.ndarray,
                            tolerance: int = 2) -> float:
    """
    Boundary Recall (BR) for superpixel / region evaluation.
    Fraction of ground truth boundary pixels that fall within a distance 'tolerance'
    of predicted superpixel boundaries:
    BR = |B_gt & dilate(B_pred, tolerance)| / |B_gt|
    """
    b_pred = extract_boundary_mask(labels_pred)
    b_gt = extract_boundary_mask(labels_gt)

    num_gt_boundaries = np.sum(b_gt)
    if num_gt_boundaries == 0:
        return 1.0

    # Dilate predicted boundaries by tolerance
    kernel_size = 2 * tolerance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    b_pred_dilated = cv2.dilate(b_pred.astype(np.uint8), kernel).astype(bool)

    overlap = np.logical_and(b_gt, b_pred_dilated).sum()
    br = float(overlap) / float(num_gt_boundaries)
    return float(np.clip(br, 0.0, 1.0))


def evaluate_segmentation(labels_pred: np.ndarray, labels_gt: np.ndarray,
                          is_binary_task: bool = False) -> Dict[str, float]:
    """
    Compute comprehensive suite of segmentation metrics.
    """
    pri = compute_pri(labels_pred, labels_gt)
    vi = compute_vi(labels_pred, labels_gt)
    br = compute_boundary_recall(labels_pred, labels_gt)

    results = {
        "Probabilistic_Rand_Index": pri,
        "Variation_of_Information": vi,
        "Boundary_Recall": br,
    }

    if is_binary_task:
        iou = compute_iou(labels_pred, labels_gt)
        dice = compute_dice(labels_pred, labels_gt)
        results["IoU"] = iou
        results["Dice"] = dice

    return results
