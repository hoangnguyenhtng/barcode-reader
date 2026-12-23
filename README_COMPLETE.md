# CodeReader Studio — bản hoàn chỉnh

Mở **`dist/QRSub_Update/CodeReader_Studio/CodeReader_Studio.exe`** hoặc **`Mo_Giao_Dien.cmd`**. `Mo_Test_QR_SUB.cmd` mở bản cập nhật với folder Test QR SUB. Bản sửa này bổ sung đọc mã kim loại trong ROI `(1194, 1667) – (1474, 2087)` của `Image_20261222095503091.jpg`.

Để chuyển sang máy khác, giải nén **`CodeReader_Studio_Portable.zip`** rồi mở EXE trong thư mục vừa giải nén. Không cần cài Python. Trang tài liệu: [docs/index.html](docs/index.html).

- Chưa có ROI: tìm mã trên toàn ảnh, trả các mã đọc được.
- Có ROI: đọc trong ROI; tọa độ mẫu dùng chung theo thư mục.
- Kéo/đổi kích thước ROI trên canvas để chỉnh riêng ảnh đang xem.
- Chụp và đọc mã trên màn hình bằng nút Chụp màn hình.
- Mỗi lượt đọc tự lưu CSV theo folder tại `_CodeReader/ket_qua_*.csv`.
- Đọc nhanh trước; chỉ tăng tiền xử lý và khôi phục cho ảnh khó.
- Tự khoanh vùng mã đã đọc được, hiện tất cả kết quả trên cùng ảnh và lưu bốn góc mã trong CSV.
- Không cần key kích hoạt thư viện thương mại; không dùng mã đáp án để đoán kết quả.

Tài liệu trong thư mục `docs`:

- `TONG_QUAN.pdf`: tổng quan bài toán và kiến trúc.
- `BAI_GIANG.pdf`: bài giảng từ cơ bản đến nâng cao.
- `BAI_GIANG.pptx`: slide có ghi chú cho người giảng.
- `slides.html`: trình chiếu offline bằng trình duyệt.
- `HUONG_DAN_SU_DUNG.pdf`: hướng dẫn vận hành.
- `BAO_CAO_HIEU_NANG.pdf`: số đo và giới hạn thực tế.
- `NANG_CAP_DPM_NHO.pdf`: bước khử nền/chỉnh tỷ lệ cho mã nhỏ trên kim loại và phép đo trên ảnh mẫu mới.
- Các tệp Markdown và mã tạo tài liệu để chỉnh sửa về sau.

Giữ nguyên cả thư mục chương trình, gồm EXE và `_internal`. Dữ liệu ảnh của project không được đưa toàn bộ vào gói portable; người dùng chọn folder ảnh trên máy.

Mã nguồn và kiểm thử: `modern_reader`, `tests`, `read_code_gui.py`.
Đóng gói: `CodeReader_Studio.spec`, `requirements-build.txt`.
Chạy `Build_Program.cmd` để tạo lại tài liệu, EXE và ZIP từ môi trường đã cài phụ thuộc.
Giấy phép phụ thuộc được kèm trong thư mục `licenses` của bản portable.
