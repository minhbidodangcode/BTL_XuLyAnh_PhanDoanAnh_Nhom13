"""Core segmentation algorithms implemented from scratch in pure NumPy."""

from .kmeans import (
    CustomKMeans,
    segment_image_kmeans,
    auto_select_k_kmeans,
    compute_silhouette,
    compare_kmeans_implementations,
)
from .meanshift import (
    CustomMeanShift,
    segment_image_meanshift,
    survey_meanshift_bandwidth,
    compare_meanshift_implementations,
)
from .watershed import (
    custom_watershed_flooding,
    naive_watershed_without_markers,
    extract_markers_from_distance_transform,
    create_interactive_markers,
    segment_image_watershed,
    compare_watershed_implementations,
)
from .slic import (
    CustomSLIC,
    segment_image_slic,
    compare_slic_implementations,
)
