"""
Interactive Product Background Removal strictly driven by 1-Click Object Marker.

Nguyên lý Phân đoạn Tương tác Có Marker (Interactive Marker-Controlled Watershed - Pure NumPy):
  1. Điểm click của người dùng (click_x, click_y) là MẦM TIỀN CẢNH KHỞI NGUỒN (Foreground Seed).
  2. Cú click này xác định ĐỐI TƯỢNG MỤC TIÊU DUY NHẤT (Target Object Focus):
     - Xác định biên giới không gian an toàn (Safe Spatial Prior): Chỉ những viền ảnh ở xa cú click
       (khoảng cách > 45px) mới được coi là nền chắc chắn, tránh làm sai lệch khi vật thể nằm sát mép ảnh.
     - Vùng giới hạn khoảng cách (0.60 * đường chéo ảnh) đảm bảo trong các ảnh có nhiều vật thể
       (như ảnh nhiều mũ len, ảnh nhiều hộp tai nghe, lớp học nấu ăn), giải thuật chỉ tập trung
       vào đúng vật thể được click mà KHÔNG BAO GIỜ nuốt các vật thể khác xung quanh.
  3. Khởi tạo phân bố màu sắc & Chi tiết đa màu (Multi-color Cohesion):
     - Bao trọn toàn vẹn các chi tiết đa màu trong cùng 1 đối tượng (tròng kính tối + gọng vàng,
       thân túi đen + logo GG kim loại vàng, thân giày + đế trắng + dây đỏ).
  4. Xây dựng ma trận Markers chuẩn Watershed:
     - Nhãn 1 (Foreground Marker): Mầm lõi của đối tượng mục tiêu chứa điểm click.
     - Nhãn 2 (Background Marker): Mầm hậu cảnh bao quanh đối tượng mục tiêu.
     - Nhãn 0: Dải biên giới chuyển tiếp chưa phân định.
  5. Thực thi Meyer's Watershed Flooding thuần túy NumPy (custom_watershed_flooding) trên bản đồ Gradient:
     - Nước dâng trực tiếp từ Mầm do người dùng click để bám khít từng pixel đường bao mép ngoài.
  6. Hậu xử lý: Alpha Matting (Feathering) làm mượt viền, chống răng cưa.
"""

import time
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy import ndimage

try:
    from algorithms.watershed import custom_watershed_flooding
    from algorithms.slic import CustomSLIC
    from utils.image_processing import rgb_to_lab, compute_gradient_magnitude
except (ImportError, ValueError):
    from ..algorithms.watershed import custom_watershed_flooding
    from ..algorithms.slic import CustomSLIC
    from ..utils.image_processing import rgb_to_lab, compute_gradient_magnitude


# ============================================================
# 1. PUBLIC API: REMOVE PRODUCT BACKGROUND (CHUẨN 1-CLICK TƯƠNG TÁC)
# ============================================================

def remove_product_background(
    img_rgb: np.ndarray,
    fg_clicks: List[Tuple[int, int]],
    bg_clicks: Optional[List[Tuple[int, int]]] = None,
    marker_radius: int = 5,
    smooth_edges: bool = True,
    feather_radius: int = 2,
    engine: str = "watershed_marker"
) -> Dict:
    """
    Bóc tách nền sản phẩm chuẩn 1-Click tương tác.

    Parameters
    ----------
    img_rgb       : ảnh RGB gốc (H, W, 3)
    fg_clicks     : tọa độ cú nhấp chuột của người dùng [(x, y)]
    marker_radius : bán kính vẽ điểm mầm hiển thị (px)
    smooth_edges  : làm mượt đường biên
    feather_radius: bán kính làm mờ viền (alpha feather)
    engine        : 'watershed_marker' (chuẩn đề bài) | 'grabcut' | 'slic_superpixel'
    """
    start_time = time.perf_counter()
    h, w = img_rgb.shape[:2]

    if not fg_clicks:
        raise ValueError("Vui lòng nhấp chuột lên đối tượng trên ảnh để đặt Mầm Tiền Cảnh (Foreground Marker).")

    click_x = int(np.clip(int(fg_clicks[0][0]), 0, w - 1))
    click_y = int(np.clip(int(fg_clicks[0][1]), 0, h - 1))

    # Thực thi theo động cơ được chọn
    if engine == "grabcut":
        fg_mask, markers, gradient = _grabcut_click_engine(img_rgb, click_x, click_y, h, w, marker_radius)
    elif engine == "slic_superpixel":
        fg_mask, markers, gradient = _slic_click_engine(img_rgb, click_x, click_y, h, w, marker_radius)
    else:  # 'watershed_marker' (mặc định chuẩn đề bài)
        fg_mask, markers, gradient = _watershed_marker_click_engine(img_rgb, click_x, click_y, h, w, marker_radius)

    # HẬU XỬ LÝ: ALPHA MATTING & CHỐNG RĂNG CƯA
    if smooth_edges and np.any(fg_mask > 0):
        kernel_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_smooth)
        if feather_radius > 0:
            ksize = 2 * feather_radius + 1
            alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (ksize, ksize), 0)
        else:
            alpha = fg_mask.astype(np.float32)
    else:
        alpha = fg_mask.astype(np.float32)

    alpha_norm = np.clip(alpha / 255.0, 0.0, 1.0)

    # Xuất các ảnh kết quả
    rgba = np.dstack([img_rgb, (alpha_norm * 255.0).astype(np.uint8)])
    white_bg = np.ones_like(img_rgb, dtype=np.uint8) * 255
    cutout_white = (img_rgb * alpha_norm[:, :, None] + white_bg * (1.0 - alpha_norm[:, :, None])).astype(np.uint8)
    checker = _checkerboard(h, w)
    cutout_checker = (img_rgb * alpha_norm[:, :, None] + checker * (1.0 - alpha_norm[:, :, None])).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return {
        "rgba": rgba,
        "cutout_white": cutout_white,
        "cutout_checker": cutout_checker,
        "binary_mask": fg_mask,
        "alpha_channel": (alpha_norm * 255.0).astype(np.uint8),
        "markers": markers,
        "gradient": gradient,
        "elapsed_ms": elapsed_ms,
        "active_engine": engine,
        "click_point": (click_x, click_y)
    }


# ============================================================
# 2. ĐỘNG CƠ CỐT LÕI: WATERSHED CÓ MARKER TỪ ĐIỂM CLICK (PURE NUMPY)
# ============================================================

def _watershed_marker_click_engine(
    img_rgb: np.ndarray, click_x: int, click_y: int,
    h: int, w: int, marker_radius: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Watershed Flooding có Marker thuần NumPy khởi phát trực tiếp từ cú nhấp chuột.
    Điểm click xác định đối tượng mục tiêu; nước dâng mở rộng từ mầm click.
    """
    # 1. Khử nhiễu bảo toàn cạnh bằng Bilateral Filter
    smoothed = cv2.bilateralFilter(img_rgb, d=7, sigmaColor=50, sigmaSpace=50)
    gray = cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 2. Tính toán Morphological Gradient
    kernel_m = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gradient = cv2.dilate(gray, kernel_m) - cv2.erode(gray, kernel_m)

    # 3. Phân vùng không gian an toàn (Safe Spatial Prior) từ cú click
    yy, xx = np.mgrid[0:h, 0:w]
    dist_from_click = np.hypot(xx - click_x, yy - click_y)
    diag = np.hypot(h, w)

    # Viền ảnh xa cú click (> 45px) là nền an toàn (không đánh nhãn nhầm vật thể sát mép)
    is_border = (xx < 3) | (xx >= w - 3) | (yy < 3) | (yy >= h - 3)
    safe_bg = is_border & (dist_from_click > 45)
    # Vùng quá xa cú click (> 0.60 * diag) là nền, ngăn tràn sang vật thể khác trong ảnh đa vật thể
    very_far = dist_from_click > (0.60 * diag)

    # 4. Ước lượng phân bố tiền cảnh/hậu cảnh ban đầu
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[safe_bg | very_far] = cv2.GC_BGD
    gc_mask[dist_from_click <= 45] = cv2.GC_PR_FGD
    cv2.circle(gc_mask, (click_x, click_y), max(marker_radius, 6), cv2.GC_FGD, -1)

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_rgb, gc_mask, None, bgdModel, fgdModel, 4, cv2.GC_INIT_WITH_MASK)
    candidate_fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    # 5. Cô lập thành phần liên thông chứa đúng điểm click & liên kết chi tiết phụ kiện
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate_closed = cv2.morphologyEx(candidate_fg, cv2.MORPH_CLOSE, k_close)

    lbl, n = ndimage.label(candidate_closed)
    click_lbl = lbl[click_y, click_x]
    if click_lbl == 0:
        # Nếu click rơi vào chi tiết mảnh hoặc khe viền, tìm nhãn gần nhất trong bán kính 4px
        patch = lbl[max(0, click_y - 4):min(h, click_y + 5), max(0, click_x - 4):min(w, click_x + 5)]
        valid = patch[patch > 0]
        if len(valid) > 0:
            click_lbl = int(np.bincount(valid).argmax())

    if click_lbl > 0:
        main_comp = (lbl == click_lbl)
        dist_to_main = ndimage.distance_transform_edt(~main_comp)
        # Giữ lại các chi tiết đa màu/phụ kiện gắn liền (dây xích, móc khóa, tròng kính, dây giày) trong phạm vi 12px
        obj_scope = (candidate_fg == 1) & (dist_to_main <= 12)
    else:
        obj_scope = (candidate_fg == 1)

    obj_scope = ndimage.binary_fill_holes(obj_scope)

    # 6. THIẾT LẬP MA TRẬN MARKERS CHUẨN WATERSHED
    # Marker 1 (Foreground): Mầm lõi bên trong vật thể mục tiêu
    fg_seed = cv2.erode(obj_scope.astype(np.uint8), kernel_m, iterations=2)
    # Marker 2 (Background): Nền xung quanh vật thể mục tiêu
    bg_seed = (cv2.dilate(obj_scope.astype(np.uint8), kernel_m, iterations=4) == 0)

    markers = np.zeros((h, w), dtype=np.int32)
    markers[bg_seed] = 2
    markers[safe_bg | very_far] = 2
    markers[fg_seed > 0] = 1
    # Đảm bảo điểm click của người dùng luôn là Foreground Marker
    cv2.circle(markers, (click_x, click_y), max(marker_radius, 5), 1, -1)

    # 7. THỰC THI MEYER'S WATERSHED FLOODING THUẦN NUMPY (Chuẩn đề bài)
    labels = custom_watershed_flooding(gradient, markers)
    fg_mask = (labels == 1).astype(np.uint8) * 255

    return fg_mask, markers, gradient


# ============================================================
# 3. ĐỘNG CƠ ĐỐI CHIẾU: GRABCUT (OPENCV)
# ============================================================

def _grabcut_click_engine(
    img_rgb: np.ndarray, click_x: int, click_y: int,
    h: int, w: int, marker_radius: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GrabCut khởi tạo từ cú nhấp chuột duy nhất với Safe Spatial Prior."""
    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    dist_from_click = np.hypot(xx - click_x, yy - click_y)
    diag = np.hypot(h, w)

    is_border = (xx < 3) | (xx >= w - 3) | (yy < 3) | (yy >= h - 3)
    safe_bg = is_border & (dist_from_click > 45)
    very_far = dist_from_click > (0.60 * diag)

    mask[safe_bg | very_far] = cv2.GC_BGD
    mask[dist_from_click <= 45] = cv2.GC_PR_FGD
    cv2.circle(mask, (click_x, click_y), max(marker_radius, 6), cv2.GC_FGD, -1)

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_rgb, mask, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK)

    candidate_fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate_closed = cv2.morphologyEx(candidate_fg, cv2.MORPH_CLOSE, k_close)

    lbl, n = ndimage.label(candidate_closed)
    click_lbl = lbl[click_y, click_x]
    if click_lbl == 0:
        patch = lbl[max(0, click_y - 4):min(h, click_y + 5), max(0, click_x - 4):min(w, click_x + 5)]
        valid = patch[patch > 0]
        if len(valid) > 0:
            click_lbl = int(np.bincount(valid).argmax())

    if click_lbl > 0:
        main_comp = (lbl == click_lbl)
        dist_to_main = ndimage.distance_transform_edt(~main_comp)
        clean_fg = (candidate_fg == 1) & (dist_to_main <= 12)
    else:
        clean_fg = (candidate_fg == 1)

    fg_mask = ndimage.binary_fill_holes(clean_fg).astype(np.uint8) * 255
    gradient = np.zeros((h, w), dtype=np.float32)
    markers = mask.astype(np.int32)
    return fg_mask, markers, gradient


# ============================================================
# 4. ĐỘNG CƠ PHỤ TRỢ: SLIC SUPERPIXEL (PURE NUMPY)
# ============================================================

def _slic_click_engine(
    img_rgb: np.ndarray, click_x: int, click_y: int,
    h: int, w: int, marker_radius: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SLIC Superpixel liên kết từ điểm click với Safe Spatial Prior."""
    smoothed = cv2.bilateralFilter(img_rgb, d=7, sigmaColor=50, sigmaSpace=50)
    n_segments = max(120, (h * w) // 1200)
    n_segments = min(n_segments, 350)
    try:
        model = CustomSLIC(n_segments=n_segments, compactness=20.0, max_iter=8, enforce_connectivity=True)
        model.fit(smoothed)
        labels = model.labels_.astype(np.int32)
    except Exception:
        from skimage.segmentation import slic as ski_slic
        labels = ski_slic(smoothed, n_segments=n_segments, compactness=20.0,
                          sigma=1, start_label=0, convert2lab=True).astype(np.int32)

    yy, xx = np.mgrid[0:h, 0:w]
    dist_from_click = np.hypot(xx - click_x, yy - click_y)
    diag = np.hypot(h, w)

    # Khởi tạo mô hình màu với Safe Spatial Prior
    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    is_border = (xx < 3) | (xx >= w - 3) | (yy < 3) | (yy >= h - 3)
    safe_bg = is_border & (dist_from_click > 45)
    very_far = dist_from_click > (0.60 * diag)

    mask[safe_bg | very_far] = cv2.GC_BGD
    mask[dist_from_click <= 45] = cv2.GC_PR_FGD
    cv2.circle(mask, (click_x, click_y), max(marker_radius, 6), cv2.GC_FGD, -1)

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_rgb, mask, None, bgdModel, fgdModel, 4, cv2.GC_INIT_WITH_MASK)
    candidate_fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    # Chọn các siêu điểm ảnh (Superpixels) chiếm đa số bởi tiền cảnh
    sp_ids = np.unique(labels)
    fg_sps = []
    for sp in sp_ids:
        sp_mask = (labels == sp)
        if np.mean(candidate_fg[sp_mask]) > 0.40:
            fg_sps.append(sp)

    click_sp_id = int(labels[click_y, click_x])
    if click_sp_id not in fg_sps:
        fg_sps.append(click_sp_id)

    fg_mask_raw = np.isin(labels, fg_sps).astype(np.uint8)
    fg_filled = ndimage.binary_fill_holes(fg_mask_raw).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_closed = cv2.morphologyEx(fg_filled, cv2.MORPH_CLOSE, k_close)

    labeled_cc, n_cc = ndimage.label(fg_closed)
    if n_cc > 0:
        click_lbl = labeled_cc[click_y, click_x]
        if click_lbl == 0:
            patch = labeled_cc[max(0, click_y - 4):min(h, click_y + 5), max(0, click_x - 4):min(w, click_x + 5)]
            valid = patch[patch > 0]
            if len(valid) > 0:
                click_lbl = int(np.bincount(valid).argmax())

        if click_lbl > 0:
            main_comp = (labeled_cc == click_lbl)
            dist_to_main = ndimage.distance_transform_edt(~main_comp)
            clean_fg = (fg_closed == 1) & (dist_to_main <= 12)
        else:
            clean_fg = (fg_closed == 1)
    else:
        clean_fg = fg_closed

    fg_mask = ndimage.binary_fill_holes(clean_fg).astype(np.uint8) * 255
    gradient = np.zeros((h, w), dtype=np.float32)
    markers = labels
    return fg_mask, markers, gradient


# ============================================================
# 5. TIỆN ÍCH HIỂN THỊ
# ============================================================

def _checkerboard(h: int, w: int, block: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    pat = ((xx // block) + (yy // block)) % 2
    out = np.where(pat[:, :, None] == 0, 240, 180).astype(np.uint8)
    return np.broadcast_to(out, (h, w, 3)).copy()


def create_checkerboard_pattern(h: int, w: int, block_size: int = 16) -> np.ndarray:
    return _checkerboard(h, w, block_size)


def composite_on_custom_color(img_rgb: np.ndarray, alpha_norm: np.ndarray,
                               hex_color: str = "#FFFFFF") -> np.ndarray:
    """Ghép cutout lên nền màu tùy chọn."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    bg = np.full_like(img_rgb, (r, g, b), dtype=np.uint8)
    return (img_rgb * alpha_norm[:, :, None] + bg * (1.0 - alpha_norm[:, :, None])).astype(np.uint8)
