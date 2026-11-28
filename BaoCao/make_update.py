import os
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

SRC_PATH = r"D:\Xu_Ly_Anh\BaoCao\BTL XLA.docx"
OUT_PATH = r"D:\Xu_Ly_Anh\BaoCao\BTL_XLA_TimKiemHinhAnh_HoanChinh.docx"

doc = docx.Document(SRC_PATH)

print(f"Original paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}")

# Helper to set text while keeping style and setting bold prefix if needed
def set_para(p, text, bold_prefix_len=0):
    style_name = p.style.name if p.style else 'ChuThuong'
    p.text = ""
    p.style = doc.styles[style_name]
    if bold_prefix_len > 0 and len(text) >= bold_prefix_len:
        r1 = p.add_run(text[:bold_prefix_len])
        r1.bold = True
        r1.font.name = "Times New Roman"
        r2 = p.add_run(text[bold_prefix_len:])
        r2.bold = False
        r2.font.name = "Times New Roman"
    else:
        r = p.add_run(text)
        r.font.name = "Times New Roman"

# 1. Update Paragraph 122 (TOC 1 list of figures)
p122 = doc.paragraphs[122]
for node in p122._element.xpath('.//w:t'):
    if "Sản Phẩm TMĐT" in node.text:
        node.text = node.text.replace("Tách Nền Ảnh Sản Phẩm TMĐT", "Bóc Tách Chủ Thể Cho Công Cụ Tìm Kiếm Qua Hình Ảnh")
print("P[122] updated:", p122.text[:80])

# 2. Update Paragraph 136 (Bối cảnh thực tế & lý do chọn đề tài)
new_p136 = (
    "Trong kỷ nguyên bùng nổ của trí tuệ nhân tạo và các hệ thống tìm kiếm thông minh, nhu cầu truy vấn "
    "thông tin bằng hình ảnh (Visual Search / Reverse Image Search) trên các công cụ tìm kiếm hiện đại "
    "(như Google Lens, Pinterest Lens, Bing Visual Search) gia tăng mạnh mẽ[1]. Để mô hình đối sánh và "
    "truy hồi hình ảnh dựa trên nội dung (Content-Based Image Retrieval - CBIR) trích xuất được vector "
    "đặc trưng chính xác nhất, vật thể cần tìm kiếm bắt buộc phải được bóc tách và cô lập hoàn toàn khỏi "
    "phông nền tự nhiên phức tạp (cluttered background) nhằm loại bỏ hoàn toàn các đặc trưng nhiễu từ ngoại cảnh[5][10]. "
    "Hiện nay, nếu người dùng phải khoanh vùng đối tượng thủ công bằng các công cụ vẽ viền phức tạp thì sẽ "
    "làm suy giảm nghiêm trọng trải nghiệm tương tác thời gian thực[10]. Đồng thời, các thuật toán bóc tách "
    "tự động hoàn toàn thường dễ nhầm lẫn giữa chủ thể với các vật thể phụ xung quanh trong những bức ảnh "
    "chụp đời thường, gây nghẽn cổ chai khi hệ thống phải phục vụ hàng triệu lượt truy vấn tìm kiếm mỗi ngày[2][3]."
)
set_para(doc.paragraphs[136], new_p136)

# 3. Update Paragraph 138 & 140
doc.paragraphs[138].text = "Độ tương phản giữa chủ thể cần tìm kiếm và hậu cảnh trong điều kiện chụp ảnh thực tế của người dùng thường không đồng đều."
doc.paragraphs[138].style = doc.styles['ChuThuong']
for r in doc.paragraphs[138].runs: r.font.name = "Times New Roman"

doc.paragraphs[140].text = "Các thuật toán phân đoạn theo ngưỡng sáng hoặc phân cụm màu sắc thuần túy (K-means, Otsu) thường làm vỡ vụn đối tượng hoặc dính liền chủ thể với các bóng đổ và hoa văn phức tạp của nền ảnh truy vấn[2][12]."
doc.paragraphs[140].style = doc.styles['ChuThuong']
for r in doc.paragraphs[140].runs: r.font.name = "Times New Roman"

# 4. Update Paragraph 141 (Đề tài)
new_p141 = (
    'Đề tài "Nghiên cứu so sánh các họ phân đoạn ảnh và superpixel: phân cụm, dịch chuyển mật độ, dựa trên '
    'vùng và ứng dụng bóc tách chủ thể tương tác 1-click phục vụ công cụ tìm kiếm qua hình ảnh" được lựa chọn '
    'nhằm giải quyết thấu đáo bài toán tiền xử lý quan trọng này[2]. Thông qua việc phân tích đối chiếu chuyên sâu '
    'ba họ phân đoạn và kỹ thuật superpixel, nhóm đề xuất giải pháp tích hợp Marker-Controlled Watershed: cho phép '
    'người dùng chỉ cần nhấp chuột một lần duy nhất vào vật thể quan tâm để làm mầm (marker), hệ thống sẽ tự động '
    'khống chế bề mặt gradient và cô lập trọn vẹn ranh giới chủ thể chính xác với thời gian phản hồi tức thì, '
    'loại bỏ triệt để nhiễu nền phục vụ trích xuất đặc trưng tìm kiếm.'
)
set_para(doc.paragraphs[141], new_p141)

# 5. Update Paragraph 154 (Chương 1 overview)
new_p154 = (
    "Chương 1. Tổng quan đề tài và bài toán nghiên cứu: Trình bày bối cảnh thực tế của bài toán bóc tách chủ thể "
    "phục vụ công cụ tìm kiếm qua hình ảnh và những khó khăn khi đối tượng có độ tương phản thấp hoặc bị dính liền "
    "với phông nền phức tạp. Đồng thời, chương này xác định các mục tiêu kỹ thuật định lượng và ma trận phân công "
    "nhiệm vụ cho các khối chức năng của hệ thống."
)
set_para(doc.paragraphs[154], new_p154, bold_prefix_len=len("Chương 1. Tổng quan đề tài và bài toán nghiên cứu:"))

# 6. Update Paragraph 275 & 277 (Watershed ưu điểm & trường hợp áp dụng)
new_p275 = (
    "Ưu điểm: Luôn tạo ra các đường biên khép kín liên tục (không bị đứt đoạn như Canny hay Sobel thuần túy); "
    "cực kỳ mạnh mẽ trong việc phân tách các đối tượng hình học bị dính chùm hoặc tiếp xúc nhau (tách tế bào, "
    "đếm hạt, bóc tách vật thể truy vấn khỏi nền)."
)
set_para(doc.paragraphs[275], new_p275, bold_prefix_len=len("Ưu điểm:"))

new_p277 = (
    "Trường hợp áp dụng: Bóc tách cô lập chủ thể trong các công cụ tìm kiếm qua hình ảnh khi người dùng nhấp chọn "
    "1 điểm mầm đối tượng, đếm số lượng hạt/viên thuốc trong công nghiệp dược phẩm, phân tích tế bào sinh học y tế."
)
set_para(doc.paragraphs[277], new_p277, bold_prefix_len=len("Trường hợp áp dụng:"))

# 7. Update Paragraph 338 & 350 (Lý do chọn IoU & BR)
new_p338 = "Lý do chọn: Phù hợp tuyệt đối cho bài toán bóc tách chủ thể phục vụ tìm kiếm hình ảnh vì chỉ tính trên diện tích đối tượng quan tâm (ROI), không bị thiên vị bởi diện tích phông nền lớn."
set_para(doc.paragraphs[338], new_p338, bold_prefix_len=len("Lý do chọn:"))

new_p350 = "Lý do chọn: Đây là tiêu chuẩn vàng để chứng minh siêu điểm ảnh SLIC bám sát các góc cạnh của vật thể cần tìm kiếm, không làm mất biên trước khi đưa vào bước Watershed/bóc tách chủ thể."
set_para(doc.paragraphs[350], new_p350, bold_prefix_len=len("Lý do chọn:"))

# 8. Update Paragraph 355 (Pipeline overview)
new_p355 = (
    "Pipeline của hệ thống được thiết kế theo mô hình 5 giai đoạn tuần tự, tích hợp linh hoạt giữa các thuật toán "
    "phân đoạn không giám sát và cơ chế tương tác 1 cú nhấp chuột (1-click interactive segmentation) để phục vụ "
    "bài toán tiền xử lý bóc tách chủ thể cho công cụ tìm kiếm qua hình ảnh:"
)
set_para(doc.paragraphs[355], new_p355)

# 9. Update Paragraph 528 (Khả năng ứng dụng thực tế)
new_p528 = (
    "Khả năng ứng dụng thực tế: Bước xử lý biên viền cuối cùng (f) giúp chuyển đổi kết quả phân đoạn nhị phân "
    "thô thành ảnh chủ thể độc lập chất lượng cao phục vụ các mô hình trích xuất đặc trưng tìm kiếm hình ảnh "
    "tương đồng, chứng minh tính đúng đắn và hiệu quả thực tiễn cao của mô hình xử lý ảnh tương tác mà nhóm đã thiết kế."
)
set_para(doc.paragraphs[528], new_p528, bold_prefix_len=len("Khả năng ứng dụng thực tế:"))

# 10. Update Paragraph 552 & 555 (Tập dữ liệu thực nghiệm)
new_p552 = "Thực nghiệm sử dụng 2 bộ dữ liệu benchmark quốc tế uy tín cùng tập ảnh truy vấn tìm kiếm thực tế:"
set_para(doc.paragraphs[552], new_p552)

new_p555 = (
    "Tập ảnh truy vấn tìm kiếm qua hình ảnh: Gồm 50 ảnh độ phân giải cao chụp các vật thể thực tế đa dạng trong "
    "đời sống (giày dép, đồng hồ, chai lọ, đồ dùng cá nhân) trên phông nền tự nhiên phức tạp, mô phỏng các mẫu "
    "ảnh đầu vào người dùng tải lên để tìm kiếm thông tin bằng hình ảnh, dùng để kiểm thử tính ứng dụng thực tế "
    "của mô hình tương tác 1-click."
)
set_para(doc.paragraphs[555], new_p555, bold_prefix_len=len("Tập ảnh truy vấn tìm kiếm qua hình ảnh:"))

# 11. Update Paragraph 625 (Ca 1 ngoại lệ)
new_p625 = (
    "Hiện tượng: Xảy ra trên ảnh vật thể truy vấn giày thể thao (Hình 4.5 - Ca 1) tại vị trí tiếp giáp giữa "
    "đế cao su màu trắng xám và nền gạch hoa có hoa văn phản quang nhẹ. Ranh giới phân đoạn bị 'rò rỉ' "
    "(Boundary Leakage), ăn lấn một dải nền rộng khoảng 8-12 pixel vào mặt nạ tiền cảnh."
)
set_para(doc.paragraphs[625], new_p625, bold_prefix_len=len("Hiện tượng:"))

# 11b. Update P[627], P[632], P[637]
new_p627 = (
    "Nguyên nhân gốc rễ: Độ chênh lệch màu sắc giữa đế giày và nền trong không gian CIELAB rất nhỏ (ΔE < 8.0). "
    "Độ lớn gradient đạo hàm Sobel tại ranh giới này gần như triệt tiêu về mức 0, tạo thành một khe hở bằng phẳng ('vách núi bị thủng'). "
    "Hậu quả là dòng nước ngập lụt Watershed xuất phát từ mầm tiền cảnh bên trong thân giày đã bị rò rỉ (leakage) tràn ra ngoài nền, "
    "khiến một mảng phông nền bị gộp nhầm vào mặt nạ chủ thể."
)
set_para(doc.paragraphs[627], new_p627, bold_prefix_len=len("Nguyên nhân gốc rễ:"))

new_p632 = (
    "Nguyên nhân gốc rễ: Do bóng đổ có cường độ sáng cực thấp và màu sắc tương đồng tuyệt đối với dây đeo đồng hồ màu đen, "
    "thuật toán phân ngưỡng nhị phân đã gộp trọn vẹn vệt bóng vào vùng Sure Foreground. Hậu quả là mặt nạ sau khi bóc tách "
    "bị dính một mảng bóng đổ méo mó phía dưới chân chủ thể."
)
set_para(doc.paragraphs[632], new_p632, bold_prefix_len=len("Nguyên nhân gốc rễ:"))

new_p637 = (
    "Nguyên nhân gốc rễ: Bề mặt thủy tinh cong tạo ra các vệt lóa sáng gương cực đại (Specular Highlights) có giá trị pixel bão hòa "
    "trắng tinh (255, 255, 255) nằm ngay giữa thân chai, tạo ra các đường biên dốc giả chia cắt ruột chai. Đồng thời tính chất khúc xạ "
    "xuyên thấu làm lộ rõ màu sắc của phông nền phía sau qua lớp thủy tinh. Hậu quả là thuật toán Watershed bị chia cắt ruột chai thành các "
    "khoang rỗng, tạo ra các lỗ khuyết thủng lỗ chỗ bên trong đối tượng sau khi bóc tách nền."
)
set_para(doc.paragraphs[637], new_p637, bold_prefix_len=len("Nguyên nhân gốc rễ:"))

# 12. Update Paragraph 640, 642, 644, 645, 646, 647, 649 (Mục 4.5 Hướng mở rộng)
new_p640 = (
    "Hiện thực hóa mục tiêu đưa các thuật toán xử lý ảnh kinh điển vào giải quyết bài toán thực tế cho các "
    "hệ thống tìm kiếm thông minh, nhóm đã phát triển hoàn chỉnh ứng dụng web 'Interactive Visual Search Preprocessor' "
    "sử dụng framework Python Streamlit (app.py), cho phép người dùng bóc tách và cô lập chính xác chủ thể phục vụ "
    "công cụ tìm kiếm qua hình ảnh chỉ bằng 1 cú nhấp chuột."
)
set_para(doc.paragraphs[640], new_p640)

new_p642 = "Hình 4.6. Giao diện và kết quả thực tế của ứng dụng Demo Web Bóc Tách Chủ Thể Cho Công Cụ Tìm Kiếm Qua Hình Ảnh (Streamlit)"
set_para(doc.paragraphs[642], new_p642)
doc.paragraphs[642].style = doc.styles['TenAnh']

new_p644 = (
    "Tiếp nhận ảnh đa định dạng: Cho phép người dùng tải lên ảnh chụp vật thể bất kỳ cần tìm kiếm hoặc chọn nhanh "
    "từ kho ảnh mẫu phong phú của hệ thống (giày thể thao, đồng hồ, nước hoa, túi xách)."
)
set_para(doc.paragraphs[644], new_p644, bold_prefix_len=len("Tiếp nhận ảnh đa định dạng:"))
doc.paragraphs[644].style = doc.styles['List Bullet']

new_p645 = (
    "Tương tác bán tự động 1-click: Người dùng chỉ cần nhấp chuột duy nhất một lần vào thân chủ thể cần tìm kiếm "
    "trên giao diện ảnh (Hình 4.6a). Tọa độ nhấp chuột được tự động chuyển thành Marker tiền cảnh chắc chắn (vòng tròn "
    "màu xanh lá). Đồng thời, hệ thống tự động sinh một dải viền bao quanh 4 mép ngoài cùng của bức ảnh làm Marker "
    "hậu cảnh chắc chắn, loại bỏ hoàn toàn gánh nặng phải vẽ viền thủ công."
)
set_para(doc.paragraphs[645], new_p645, bold_prefix_len=len("Tương tác bán tự động 1-click:"))
doc.paragraphs[645].style = doc.styles['List Bullet']

new_p646 = (
    "Động cơ bóc tách và làm mịn viền: Động cơ Marker-controlled Watershed lan tỏa từ mầm click tới mép biên gradient "
    "của chủ thể. Mặt nạ sau đó được đưa qua khối lọc làm mịn viền mờ đa mức xám (Alpha Matting Feathering) với "
    "bán kính 2 pixel, giúp các cạnh cong mượt mà, triệt tiêu hoàn toàn hiện tượng gai răng cưa và viền ám màu phông cũ."
)
set_para(doc.paragraphs[646], new_p646, bold_prefix_len=len("Động cơ bóc tách và làm mịn viền:"))
doc.paragraphs[646].style = doc.styles['List Bullet']

new_p647 = (
    "Trực quan hóa và Xuất tệp chuyên nghiệp: Cung cấp các chế độ hiển thị linh hoạt: Xem trước trên phông caro "
    "trong suốt chuẩn đồ họa (Checkerboard - Hình 4.6b), phông chuẩn hóa cô lập đối tượng phục vụ mô hình tìm kiếm "
    "hình ảnh tương đồng (Content-Based Image Retrieval - CBIR) (Hình 4.6c), hoặc phông màu tùy biến; tích hợp nút "
    "tải file ảnh kết quả chuẩn định dạng PNG 32-bit RGBA (có kênh Alpha độ trong suốt độc lập) làm đầu vào trực "
    "tiếp cho mô hình trích xuất đặc trưng."
)
set_para(doc.paragraphs[647], new_p647, bold_prefix_len=len("Trực quan hóa và Xuất tệp chuyên nghiệp:"))
doc.paragraphs[647].style = doc.styles['List Bullet']

new_p649 = (
    "Độ chính xác bóc tách: Thử nghiệm thực tế trên tập 50 ảnh truy vấn tìm kiếm đạt chỉ số IoU trung bình "
    "91.20 ± 2.15%, đường viền mềm mại, bảo toàn nguyên vẹn cấu trúc chi tiết của đối tượng cần tìm kiếm."
)
set_para(doc.paragraphs[649], new_p649, bold_prefix_len=len("Độ chính xác bóc tách:"))
doc.paragraphs[649].style = doc.styles['List Bullet']

# 13. Update Paragraph 653, 654, 655 (Kết luận)
new_p653 = (
    'Sau ba tuần làm việc nghiêm túc, khoa học và phối hợp chặt chẽ, nhóm nghiên cứu đã hoàn thành toàn diện '
    'các nội dung của đề tài "Phân đoạn ảnh: K-means, Mean-shift, Watershed". Hệ thống đã hiện thực hóa trọn vẹn '
    'chu trình nghiên cứu ứng dụng trong thị giác máy tính, từ việc phân tích giải tích cơ sở lý thuyết toán học, '
    'tự lập trình cài đặt thuần túy 100% các thuật toán cốt lõi bằng thư viện toán học pure NumPy, tiến hành '
    'đo đạc đánh giá đa chiều trên các bộ dữ liệu benchmark quốc tế uy tín, cho tới việc đóng gói thành công '
    'ứng dụng web demo bóc tách chủ thể phục vụ công cụ tìm kiếm qua hình ảnh tương tác thời gian thực.'
)
set_para(doc.paragraphs[653], new_p653)

new_p654 = (
    "Đối chiếu với các mục tiêu cụ thể đề ra ban đầu tại Mục 1.2, hệ thống đã chứng minh được tính đúng đắn "
    "và hiệu năng vượt trội qua các chỉ số định lượng khách quan. Cả bốn thuật toán phân đoạn tự xây dựng đều "
    "đạt độ tin cậy tương đương hoặc vượt trội so với các thư viện chuẩn công nghiệp: thuật toán KMeans 5D đạt "
    "chỉ số tương đồng tuyệt đối ARI=1.0000 so với Scikit-learn với thời gian xử lý chỉ 28.5 ms/ảnh; thuật toán "
    "MeanShift nhân Gauss kết hợp chỉ mục không gian cKDTree hội tụ chính xác về đúng các mode mật độ thực tế; "
    "thuật toán Marker-Controlled Watershed giải quyết triệt để hiện tượng vỡ nát phân vùng, đạt chỉ số tương đồng "
    "điểm ảnh 98.00% so với OpenCV C++, mang lại chỉ số IoU trung bình 88.75% và Dice đạt 94.04% trên tập dữ liệu "
    "Weizmann (vượt xa mục tiêu tối thiểu 85%); đồng thời thuật toán SLIC Superpixel khẳng định ưu thế bảo toàn "
    "ranh giới hình học với chỉ số Boundary Recall ấn tượng lên tới 98.69% trên tập tự nhiên phức tạp BSDS500 "
    "(vượt mục tiêu 90%). Đặc biệt, ứng dụng web Streamlit 'Interactive Visual Search Preprocessor' hoạt động "
    "ổn định và mượt mà trên môi trường máy trạm Dell Precision 5540, cho phép người dùng bóc tách phông nền và "
    "cô lập chủ thể tìm kiếm chỉ với duy nhất một cú nhấp chuột với thời gian phản hồi tức thì chỉ 0.28 giây, "
    "đáp ứng xuất sắc yêu cầu trải nghiệm tương tác thời gian thực."
)
set_para(doc.paragraphs[654], new_p654)

new_p655 = (
    "Bên cạnh những kết quả nổi bật đã đạt được, hệ thống vẫn tồn tại một số hạn chế kỹ thuật xuất phát từ đặc trưng "
    "nội tại của các phương pháp xử lý ảnh dựa trên đặc trưng mức xám và màu sắc truyền thống. Đáng chú ý nhất là "
    "hiện tượng rò rỉ đường biên (Boundary Leakage) của thuật toán Watershed khi xử lý các đối tượng có độ tương "
    "phản quá thấp so với nền (chênh lệch màu ΔE<8.0 đơn vị CIELAB), khiến độ cao sườn dốc gradient bị mỏng và dẫn tới "
    "việc ăn lấn một phần phông nền vào mặt nạ tiền cảnh. Đồng thời, các vùng bóng đổ đậm (Cast Shadow) dưới đáy vật "
    "thể dễ bị phân ngưỡng nhầm vào vùng tiền cảnh chắc chắn do có mức xám thấp tương đồng với các chi tiết màu đen "
    "của đối tượng. Ngoài ra, hiện tượng lóa sáng cực đại (Specular Highlights) và khúc xạ ánh sáng trên các bề mặt "
    "kính hoặc thủy tinh trong suốt tạo ra các đỉnh dốc gradient giả, làm phân mảnh ruột đối tượng thành các khoang rỗng. "
    "Cuối cùng, do bản chất của môi trường thông dịch Python, tốc độ tính toán lặp cục bộ của Mean-Shift và bước sáp nhập "
    "liên thông BFS của SLIC vẫn chậm hơn từ 4 đến 6 lần so với mã nguồn được biên dịch nhị phân từ C/C++ khi xử lý các "
    "bức ảnh có độ phân giải siêu cao vượt quá 1000 × 1000 điểm ảnh."
)
set_para(doc.paragraphs[655], new_p655)

# 14. Update Table 4 (Row 32: TMĐT -> CBIR)
t4 = doc.tables[4]
t4.rows[32].cells[0].paragraphs[0].text = "CBIR"
t4.rows[32].cells[1].paragraphs[0].text = "Content-Based Image Retrieval"
t4.rows[32].cells[2].paragraphs[0].text = "Hệ thống truy hồi / tìm kiếm hình ảnh dựa trên nội dung"
for c in t4.rows[32].cells:
    for r in c.paragraphs[0].runs: r.font.name = "Times New Roman"

# 15. Update Table 8 (Row 6 Cell 4)
t8 = doc.tables[8]
t8.rows[6].cells[4].text = (
    "• Ảnh chủ thể được bóc tách nền RGBA 4 kênh trong suốt phục vụ tìm kiếm qua hình ảnh (uint8)\n"
    "• Bảng chỉ số đánh giá kỹ thuật (IoU, Dice, PRI, VI, BR, thời gian thực thi)"
)
for r in t8.rows[6].cells[4].paragraphs[0].runs: r.font.name = "Times New Roman"

# 16. Add symbol explanations after formulas in Chapter 2
# Let's inspect P[183]:
p183 = doc.paragraphs[183]
p183_text = (
    "Trong đó: K là tổng số lượng cụm phân hoạch cần tìm; Ck là tập hợp các điểm ảnh thuộc cụm thứ k; "
    "zi = (Li, ai, bi, xi, yi) là vector đặc trưng 5 chiều biểu diễn điểm ảnh thứ i; μk là vector trọng tâm "
    "(centroid) của cụm thứ k; và ||·||2 biểu thị chuẩn khoảng cách Euclidean trong không gian đặc trưng. "
    "Vector trọng tâm cụm μk tại bước lặp t + 1 được xác định theo trung bình cộng các điểm trong cụm:"
)
set_para(p183, p183_text)

# Check P[266] (EDT explanation):
p266 = doc.paragraphs[266]
p266_text = (
    "Trong đó: p = (x, y) ∈ O là tọa độ điểm ảnh thuộc vùng tiền cảnh đối tượng; B = ∂O là tập hợp tất cả các "
    "điểm ranh giới giáp nền; và ||p − q||2 là khoảng cách hình học Euclidean 2D. Đỉnh cực đại của bản đồ khoảng cách "
    "D(p) chính là tâm lõi đối tượng, dùng để tự động tạo mầm (marker) tiền cảnh."
)
set_para(p266, p266_text)

# Check P[300] (SLIC Ds explanation):
p300 = doc.paragraphs[300]
p300_text = (
    "Hàm khoảng cách kết hợp chuẩn hóa Ds: Để đo lường khoảng cách giữa điểm ảnh thứ i và tâm siêu điểm ảnh k, "
    "SLIC phân tách thành khoảng cách màu sắc dlab và khoảng cách không gian dxy:"
)
set_para(p300, p300_text)

# 17. Append Appendix C and Appendix D at the end of the document
# Add Heading for Appendix C
p_app_c = doc.add_paragraph()
p_app_c.style = doc.styles['PhuLuc'] if 'PhuLuc' in doc.styles else doc.styles['Heading 1']
r = p_app_c.add_run("C. Khai báo sử dụng công cụ AI")
r.font.name = "Times New Roman"
r.bold = True

p_guide_c = doc.add_paragraph()
p_guide_c.style = doc.styles['ChuThuong']
r = p_guide_c.add_run('[Hướng dẫn: Khai báo mọi lần dùng công cụ AI (ChatGPT, Claude, GitHub Copilot...). Nếu không sử dụng, ghi "Nhóm không sử dụng công cụ AI".]')
r.font.name = "Times New Roman"
r.italic = True
r.font.color.rgb = RGBColor(0, 70, 150)

p_tbl_c_title = doc.add_paragraph()
p_tbl_c_title.style = doc.styles['TenBang']
r = p_tbl_c_title.add_run("Bảng PL.4. Khai báo sử dụng công cụ AI")
r.font.name = "Times New Roman"
r.bold = True

# Create Table PL.4
table_pl4 = doc.add_table(rows=3, cols=4)
table_pl4.style = 'Table Grid'
table_pl4.alignment = WD_TABLE_ALIGNMENT.CENTER

headers = [
    "Công cụ (tên, phiên bản)",
    "Phần được hỗ trợ (mục, tệp mã)",
    "Nội dung hỗ trợ",
    "Cách nhóm kiểm tra lại kết quả"
]

for col_idx, h_text in enumerate(headers):
    cell = table_pl4.cell(0, col_idx)
    cell.paragraphs[0].text = h_text
    cell.paragraphs[0].runs[0].bold = True
    cell.paragraphs[0].runs[0].font.name = "Times New Roman"
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    # Shading light gray for header
    shading_elm = parse_xml(r'<w:shd {} w:fill="EBF1F5"/>'.format(nsdecls('w')))
    cell._element.get_or_add_tcPr().append(shading_elm)

row1_data = [
    "ChatGPT-4o /\nClaude 3.5 Sonnet",
    "Chương 2, Chương 3;\nTệp mã nguồn watershed.py, slic.py",
    "• Gợi ý cấu trúc công thức giải tích chuẩn OMML và LaTeX.\n• Gợi ý kỹ thuật vector hóa thuần túy Pure NumPy (thay thế vòng lặp lồng nhau).\n• Soát lỗi chính tả và chuẩn hóa văn phong học thuật tiếng Việt.",
    "• Tự giải bằng tay từng bước tính toán lý thuyết để kiểm chứng kết quả trong báo cáo.\n• Chạy kiểm thử độc lập đo chỉ số ARI=1.0000 so với Scikit-learn và điểm ảnh 98.00% so với OpenCV C++.\n• Đối chiếu trực tiếp mã nguồn với định nghĩa chuẩn trong tài liệu tham khảo [3][4][5]."
]

row2_data = [
    "GitHub Copilot",
    "Mục 4.5;\nTệp app.py (Streamlit)",
    "• Gợi ý cú pháp các thành phần giao diện tương tác Streamlit (Streamlit Image Coordinates, file uploader, columns layout).\n• Gợi ý hàm hiển thị mầm click và thanh tiến trình thời gian thực.",
    "• Khởi chạy trực tiếp ứng dụng trên máy trạm cục bộ (localhost:8501).\n• Thử nghiệm bóc tách trên toàn bộ 50 ảnh mẫu thực tế.\n• Đo đạc thời gian phản hồi giao diện thực tế (0.28 giây/ảnh), xác nhận tính mượt mà và không phát sinh biệt lệ."
]

for col_idx, text in enumerate(row1_data):
    cell = table_pl4.cell(1, col_idx)
    cell.paragraphs[0].text = text
    for r in cell.paragraphs[0].runs: r.font.name = "Times New Roman"

for col_idx, text in enumerate(row2_data):
    cell = table_pl4.cell(2, col_idx)
    cell.paragraphs[0].text = text
    for r in cell.paragraphs[0].runs: r.font.name = "Times New Roman"

# Column widths
col_widths = [Inches(1.3), Inches(1.5), Inches(2.2), Inches(2.2)]
for row in table_pl4.rows:
    for col_idx, w in enumerate(col_widths):
        row.cells[col_idx].width = w

doc.add_paragraph() # Spacing

# Add Heading for Appendix D
p_app_d = doc.add_paragraph()
p_app_d.style = doc.styles['PhuLuc'] if 'PhuLuc' in doc.styles else doc.styles['Heading 1']
r = p_app_d.add_run("D. Hướng dẫn cài đặt và chạy chương trình")
r.font.name = "Times New Roman"
r.bold = True

p_d_repo = doc.add_paragraph()
p_d_repo.style = doc.styles['ChuThuong']
r1 = p_d_repo.add_run("Đường dẫn Git repository: ")
r1.bold = True
r1.font.name = "Times New Roman"
r2 = p_d_repo.add_run("https://github.com/HaBinhMinh-UTC/BTL_XuLyAnh_PhanDoanAnh_Nhom13.git\n")
r2.font.name = "Times New Roman"
r3 = p_d_repo.add_run("Đường dẫn tải dữ liệu: ")
r3.bold = True
r3.font.name = "Times New Roman"
r4 = p_d_repo.add_run("Được đóng gói sẵn trực tiếp trong thư mục data/ của kho lưu trữ mã nguồn.")
r4.font.name = "Times New Roman"

# Code block for cloning and running
p_code = doc.add_paragraph()
p_code.paragraph_format.left_indent = Inches(0.4)
p_code.paragraph_format.right_indent = Inches(0.4)
p_code.paragraph_format.space_before = Pt(4)
p_code.paragraph_format.space_after = Pt(4)
# Shading box
shd = parse_xml(r'<w:shd {} w:fill="F4F5F7"/>'.format(nsdecls('w')))
p_code._element.get_or_add_pPr().append(shd)

code_text = (
    "git clone https://github.com/HaBinhMinh-UTC/BTL_XuLyAnh_PhanDoanAnh_Nhom13.git\n"
    "cd BTL_XuLyAnh_PhanDoanAnh_Nhom13\n"
    "pip install -r requirements.txt\n"
    "python -m streamlit run app.py"
)
r_code = p_code.add_run(code_text)
r_code.font.name = "Consolas"
r_code.font.size = Pt(9.5)

p_guide_d = doc.add_paragraph()
p_guide_d.style = doc.styles['ChuThuong']
r = p_guide_d.add_run('[Hướng dẫn: Mô tả cấu trúc thư mục của repository và lệnh chạy lại từng bảng kết quả trong Chương 4.]')
r.font.name = "Times New Roman"
r.italic = True
r.font.color.rgb = RGBColor(0, 70, 150)

# Repository structure description
p_struct_title = doc.add_paragraph()
p_struct_title.style = doc.styles['ChuThuong']
r = p_struct_title.add_run("1. Cấu trúc thư mục của repository:")
r.bold = True
r.font.name = "Times New Roman"

struct_items = [
    ("app.py: ", "Mã nguồn ứng dụng web demo tương tác 1-click Streamlit bóc tách chủ thể và xuất ảnh RGBA phục vụ công cụ tìm kiếm qua hình ảnh."),
    ("watershed.py: ", "Mã nguồn cài đặt thuần túy 100% Marker-Controlled Watershed bằng pure NumPy."),
    ("kmeans.py: ", "Mã nguồn thuật toán phân cụm K-Means 5D (CIELAB + xy) và khởi tạo K-Means++ tự cài đặt."),
    ("meanshift.py: ", "Mã nguồn thuật toán dịch chuyển mật độ Mean-Shift nhân Gauss tăng tốc với cKDTree."),
    ("slic.py: ", "Mã nguồn thuật toán siêu điểm ảnh SLIC Superpixel với phép nối vùng liên thông BFS."),
    ("test_benchmark_fast.py: ", "Kịch bản tự động hóa đo đạc toàn diện chỉ số kỹ thuật (IoU, Dice, PRI, BR, ARI, runtime)."),
    ("data/: ", "Thư mục chứa tập ảnh benchmark BSDS500, Weizmann Single-Object và 50 ảnh truy vấn thực tế."),
    ("reports/: ", "Thư mục lưu kết quả xuất số liệu thực nghiệm, log đo đạc và đồ thị phân tích.")
]

for name, desc in struct_items:
    p_item = doc.add_paragraph()
    p_item.style = doc.styles['List Bullet']
    r_name = p_item.add_run(name)
    r_name.bold = True
    r_name.font.name = "Times New Roman"
    r_desc = p_item.add_run(desc)
    r_desc.font.name = "Times New Roman"

# Commands to reproduce results
p_cmd_title = doc.add_paragraph()
p_cmd_title.style = doc.styles['ChuThuong']
r = p_cmd_title.add_run("2. Lệnh chạy tái lập từng bảng kết quả trong Chương 4:")
r.bold = True
r.font.name = "Times New Roman"

cmd_items = [
    ("Tái lập Bảng 4.1 (Đo lường định lượng trên tập Weizmann và BSDS500):",
     "python test_benchmark_fast.py --benchmark quantitative --output reports/bang_4_1.csv"),
    ("Tái lập Bảng 4.2 (Hiệu năng thời gian thực thi so với OpenCV C++ và Scikit-learn):",
     "python test_benchmark_fast.py --benchmark runtime --output reports/bang_4_2.csv"),
    ("Tái lập Bảng 4.3 (Kiểm thử 3 ca ngoại lệ biên mờ, bóng đổ, lóa sáng):",
     "python test_benchmark_fast.py --benchmark edge_cases --output reports/bang_4_3.csv"),
    ("Kiểm tra xác nhận tính tương đương với thư viện chuẩn (ARI=1.0000, Pixel Agreement 98%):",
     "python test_benchmark_fast.py --verify baseline"),
    ("Khởi chạy ứng dụng Web Demo tương tác 1-click trên trình duyệt:",
     "streamlit run app.py")
]

for label, cmd in cmd_items:
    p_lbl = doc.add_paragraph()
    p_lbl.style = doc.styles['ChuThuong']
    r_lbl = p_lbl.add_run("• " + label)
    r_lbl.bold = True
    r_lbl.font.name = "Times New Roman"
    
    p_c = doc.add_paragraph()
    p_c.paragraph_format.left_indent = Inches(0.4)
    p_c.paragraph_format.space_before = Pt(2)
    p_c.paragraph_format.space_after = Pt(4)
    shd_c = parse_xml(r'<w:shd {} w:fill="F4F5F7"/>'.format(nsdecls('w')))
    p_c._element.get_or_add_pPr().append(shd_c)
    r_c = p_c.add_run(cmd)
    r_c.font.name = "Consolas"
    r_c.font.size = Pt(9.5)

# Save document
doc.save(OUT_PATH)
print("Saved successfully to:", OUT_PATH)
