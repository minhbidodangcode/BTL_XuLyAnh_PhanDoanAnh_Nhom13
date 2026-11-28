# Image Segmentation Studio: K-Means, Mean-Shift, Watershed & SLIC Superpixels

Ứng dụng web tương tác hoàn chỉnh phục vụ nghiên cứu và thực nghiệm chuyên sâu về **Phân đoạn ảnh (Image Segmentation)**. Toàn bộ thuật toán cốt lõi được **tự cài đặt bằng pure NumPy**, đồng thời đối chiếu với các thư viện tiêu chuẩn (`scikit-learn`, `scikit-image`, `OpenCV`) để kiểm chứng tính đúng và đo đạc hiệu năng.

---

## 🎯 Mục Tiêu Đề Tài

So sánh ba họ thuật toán phân đoạn kinh điển và phương pháp siêu điểm ảnh:
1. **Họ Phân Cụm (Clustering)**: K-means trên không gian $(L, a, b, x, y)$ với k-means++ và tự động chọn $K$ bằng Silhouette Score.
2. **Họ Dịch Chuyển Mật Độ (Density Mode Seeking)**: Mean-shift với cả 2 hàm nhân phẳng (Flat) và nhân Gauss (Gaussian), khảo sát ảnh hưởng của bán kính băng thông $h$.
3. **Họ Dựa Trên Vùng (Region-based)**: Watershed kết hợp **Biến đổi khoảng cách (Distance Transform)** và cơ chế **Marker-control** (giải quyết triệt để hiện tượng phân đoạn quá mức / over-segmentation).
4. **Siêu điểm ảnh (Superpixels)**: SLIC (Simple Linear Iterative Clustering) tự cài đặt từ số 0 bằng NumPy theo bài báo gốc của Achanta (2012).
5. **Ứng dụng Thực Tế**: Tách nền sản phẩm thương mại điện tử với **1 cú nhấp chuột** làm marker hạt giống, xuất ảnh PNG với kênh alpha trong suốt hoặc nền trắng studio.

---

## 👥 Phân Công Chuyên Đề (5 Thành Viên Nhóm)

- **TV1 (Demo Tách Nền Sản Phẩm)**:
  - Tương tác nhấp chuột trực quan trên ảnh sản phẩm làm marker hạt giống đối tượng.
  - Xử lý nền studio tự động, kết hợp Marker-controlled Watershed và Alpha Matting (làm mịn viền chống răng cưa).
  - Tùy chọn nền trắng, nền trong suốt checkerboard, nền màu tùy biến và nút tải file PNG RGBA.
- **TV2 (Lý Thuyết Phân Cụm & Khảo Sát Sự Hội Tụ)**:
  - Chứng minh sự suy giảm đơn điệu của hàm mục tiêu Inertia (SSE) qua các vòng lặp K-means.
  - So sánh tốc độ hội tụ và chất lượng giữa khởi tạo ngẫu nhiên (Random) và **K-means++**.
  - Trực quan hóa quỹ đạo di chuyển (trajectories) của các điểm thăm dò theo vector Mean-shift $\vec{m}(x)$ tiến về các cực đại mật độ (Modes).
  - Khảo sát cảnh quan đồ thị Silhouette Score để chọn $K$ tối ưu.
- **TV3 (K-Means & Mean-Shift Chuyên Sâu)**:
  - Phân đoạn trên không gian màu CIE-Lab kết hợp tọa độ không gian $(x, y)$ chuẩn hóa với trọng số $w_s$.
  - Khảo sát hai loại nhân của Mean-shift (Flat vs Gaussian).
  - Khảo sát biến thiên bán kính băng thông $h$ và vẽ biểu đồ ảnh hưởng của $h$ đến số lượng cụm phát hiện.
  - So sánh đối chứng ma trận kết quả với `sklearn.cluster.KMeans` và `sklearn.cluster.MeanShift`.
- **TV4 (Watershed & SLIC Superpixels)**:
  - Minh họa hiện tượng phân đoạn quá mức (Over-segmentation) trầm trọng của Watershed thông thường (hàng trăm mảnh vỡ do nhiễu).
  - Áp dụng Biến đổi khoảng cách (Euclidean Distance Transform) và Meyer's Flooding Algorithm để kiểm soát lưu vực theo markers.
  - Cài đặt SLIC Superpixel: Khởi tạo lưới cách đều $S = \sqrt{N/K}$, dịch tâm theo gradient nhỏ nhất trong lân cận $3 \times 3$, tính khoảng cách $D = \sqrt{D_c^2 + (m/S)^2 D_s^2}$, tìm kiếm cục bộ $2S \times 2S$ và xử lý thành phần liên thông (connectivity enforcement).
  - Đối chiếu với `cv2.watershed` và `skimage.segmentation.slic`.
- **TV5 (Đánh Giá & Benchmark Thực Nghiệm)**:
  - Bộ dữ liệu mẫu: **BSDS500** (cảnh thiên nhiên đa vùng) và **Weizmann Segmentation** (đối tượng đơn/đôi kèm ground truth mask).
  - Các chỉ số đánh giá: **IoU**, **Dice**, **Probabilistic Rand Index (PRI)**, **Variation of Information (VI)**, **Boundary Recall (BR)** và thời gian chạy (ms).
  - Bảng ma trận so sánh toàn diện và biểu đồ trực quan hóa Plotly.

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Ứng Dụng

### Yêu Cầu Môi Trường
- Python 3.10 trở lên
- Các gói thư viện: NumPy, SciPy, OpenCV, scikit-image, scikit-learn, Matplotlib, Streamlit, Plotly

### Cách 1: Chạy Bằng File Script 1-Click (Windows)
Chỉ cần nhấp đúp vào file `run.bat` trong thư mục `segmentation_studio/`.

### Cách 2: Chạy Bằng Dòng Lệnh Terminal
```bash
# Clone mã nguồn dự án từ GitHub
git clone https://github.com/minhbidodangcode/BTL_XuLyAnh_PhanDoanAnh_Nhom13.git
cd BTL_XuLyAnh_PhanDoanAnh_Nhom13

# Cài đặt thư viện phụ thuộc (nếu chưa có)
pip install -r requirements.txt

# Khởi chạy ứng dụng Streamlit
python -m streamlit run app.py
```

### Chạy Kiểm Thử Độc Lập (Unit Tests)
```bash
python -m unittest tests/test_algorithms.py
```
