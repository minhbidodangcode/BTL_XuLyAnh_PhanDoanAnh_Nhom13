"""
Image Processing Utilities for Segmentation Studio
Provides color space conversions, feature vector construction,
gradient computation, and distance transform helpers.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional


def load_image(image_path_or_file, max_size: int = 400) -> np.ndarray:
    """
    Load an image from path or file-like object and convert to RGB.
    Optionally resize preserving aspect ratio if dimensions exceed max_size.
    """
    if isinstance(image_path_or_file, str):
        img_bgr = cv2.imread(image_path_or_file)
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot load image from {image_path_or_file}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        # File-like object (e.g. Streamlit UploadedFile)
        pil_img = Image.open(image_path_or_file).convert("RGB")
        img_rgb = np.array(pil_img)

    if max_size is not None:
        h, w = img_rgb.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / float(max(h, w))
            new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return img_rgb


def rgb_to_lab(img_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB [0..255] uint8 to CIELAB float32 image."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    return lab


def create_labxy_features(img_rgb: np.ndarray, spatial_weight: float = 1.0) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Construct 5D feature space (L, a, b, x, y) for clustering.
    L, a, b are in CIELAB range (L: 0-255, a,b: 0-255 in uint8 mapping).
    x, y are normalized to match the scale of Lab color values using spatial_weight.
    
    Returns:
        features: (H*W, 5) float32 array
        shape: (H, W) original spatial dimensions
    """
    h, w = img_rgb.shape[:2]
    lab = rgb_to_lab(img_rgb)  # (H, W, 3)

    # Grid of coordinates
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Normalize coordinates so max coordinate has scale comparable to color space
    norm_x = (xx / max(w - 1, 1)) * 255.0 * spatial_weight
    norm_y = (yy / max(h - 1, 1)) * 255.0 * spatial_weight

    features = np.dstack([lab, norm_x, norm_y]).reshape(-1, 5)
    return features, (h, w)


def compute_gradient_magnitude(img_rgb: np.ndarray) -> np.ndarray:
    """
    Compute gradient magnitude of image using Sobel operators across color channels.
    Returns: (H, W) float32 gradient normalized to [0, 255].
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = (mag / mag.max()) * 255.0
    return mag


def compute_distance_transform(binary_mask: np.ndarray) -> np.ndarray:
    """
    Compute Euclidean Distance Transform on a binary mask (foreground > 0).
    Returns distance map with float32 values.
    """
    mask_uint8 = (binary_mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    return dist
