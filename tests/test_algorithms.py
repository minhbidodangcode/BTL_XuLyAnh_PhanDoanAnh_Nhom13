"""
Unit tests for Custom Segmentation Algorithms & Metrics.
Verifies mathematical properties and execution stability.
"""

import unittest
import numpy as np
import cv2

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from algorithms.kmeans import CustomKMeans, compute_silhouette
from algorithms.meanshift import CustomMeanShift
from algorithms.watershed import (
    custom_watershed_flooding,
    naive_watershed_without_markers,
    extract_markers_from_distance_transform,
)
from algorithms.slic import CustomSLIC
from metrics.evaluation import (
    compute_iou,
    compute_dice,
    compute_pri,
    compute_vi,
    compute_boundary_recall,
)
from applications.background_remover import remove_product_background


class TestSegmentationStudio(unittest.TestCase):

    def setUp(self):
        # Create a synthetic 80x80 test image with 3 distinct color regions
        np.random.seed(42)
        self.img = np.zeros((80, 80, 3), dtype=np.uint8)
        self.img[:40, :40] = [230, 20, 20]     # Red
        self.img[:40, 40:] = [20, 220, 20]     # Green
        self.img[40:, :] = [20, 20, 230]       # Blue

        # Add small Gaussian noise
        noise = np.random.normal(0, 3, self.img.shape).astype(np.int16)
        self.img = np.clip(self.img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def test_kmeans_convergence_and_shapes(self):
        X = self.img.reshape(-1, 3).astype(np.float32)
        kmeans = CustomKMeans(n_clusters=3, init="k-means++", max_iter=20, random_state=42)
        kmeans.fit(X)

        self.assertEqual(len(kmeans.labels_), len(X))
        self.assertEqual(len(kmeans.cluster_centers_), 3)
        self.assertGreater(len(kmeans.inertia_history_), 0)
        # Inertia should be non-increasing in general
        self.assertLessEqual(kmeans.inertia_history_[-1], kmeans.inertia_history_[0])

        # Test silhouette score
        sil = compute_silhouette(X, kmeans.labels_, sample_size=500)
        self.assertGreater(sil, 0.4)  # 3 distinct blocks should yield high silhouette

    def test_meanshift_flat_and_gaussian(self):
        X = self.img[::2, ::2].reshape(-1, 3).astype(np.float32)
        # 1. Flat kernel
        ms_flat = CustomMeanShift(bandwidth=35.0, kernel="flat", max_iter=20)
        ms_flat.fit(X, track_trajectories=True)
        self.assertGreater(len(ms_flat.cluster_centers_), 1)
        self.assertEqual(len(ms_flat.labels_), len(X))
        self.assertGreater(len(ms_flat.trajectories_), 0)

        # 2. Gaussian kernel
        ms_gauss = CustomMeanShift(bandwidth=35.0, kernel="gaussian", max_iter=20)
        ms_gauss.fit(X, track_trajectories=False)
        self.assertGreater(len(ms_gauss.cluster_centers_), 1)

    def test_watershed_marker_control(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1) ** 2

        # 1. Naive watershed should create many basins due to noise
        labels_naive, num_naive = naive_watershed_without_markers(grad)
        self.assertGreater(num_naive, 5)

        # 2. Marker-controlled watershed with 2 explicit markers
        markers = np.zeros((80, 80), dtype=np.int32)
        markers[10, 10] = 1  # Region 1
        markers[60, 60] = 2  # Region 2

        labels_marker = custom_watershed_flooding(grad, markers)
        unique_labels = np.unique(labels_marker)
        # Basins should be bounded strictly by the 2 markers
        self.assertEqual(set(unique_labels), {1, 2})

    def test_slic_superpixels(self):
        slic = CustomSLIC(n_segments=16, compactness=10.0, max_iter=5)
        slic.fit(self.img)

        self.assertEqual(slic.labels_.shape, (80, 80))
        num_sp = len(np.unique(slic.labels_))
        # Superpixel count should be close to 16
        self.assertGreaterEqual(num_sp, 8)
        self.assertLessEqual(num_sp, 25)

    def test_metrics_consistency(self):
        mask1 = np.zeros((50, 50), dtype=np.uint8)
        mask1[10:40, 10:40] = 1

        # Identical masks test
        self.assertAlmostEqual(compute_iou(mask1, mask1), 1.0)
        self.assertAlmostEqual(compute_dice(mask1, mask1), 1.0)
        self.assertAlmostEqual(compute_pri(mask1, mask1), 1.0)
        self.assertAlmostEqual(compute_vi(mask1, mask1), 0.0)

        # Partial overlap test
        mask2 = np.zeros((50, 50), dtype=np.uint8)
        mask2[20:50, 10:40] = 1
        iou = compute_iou(mask1, mask2)
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)

        # Boundary recall test
        br = compute_boundary_recall(mask1, mask1, tolerance=1)
        self.assertAlmostEqual(br, 1.0)

    def test_product_background_remover(self):
        # Center object is blue (40:, :)
        res = remove_product_background(self.img, fg_clicks=[(40, 60)], marker_radius=3)
        self.assertIn("rgba", res)
        self.assertIn("cutout_white", res)
        self.assertEqual(res["rgba"].shape, (80, 80, 4))
        self.assertEqual(res["binary_mask"].shape, (80, 80))


if __name__ == "__main__":
    unittest.main()
