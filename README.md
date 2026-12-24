# CodeReader Studio

Ứng dụng desktop đọc QR Code, DataMatrix/DPM và barcode từ ảnh. Mã nguồn chính nằm trong `modern_reader/`; `read_code_gui.py` là điểm chạy giao diện.

## Cài đặt và chạy

Cần Python 3.11 với Tkinter. Trên Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints.txt
.venv\Scripts\python.exe read_code_gui.py
```

Hoặc mở `Mo_Giao_Dien.cmd`. Có thể nạp ảnh lúc chạy:

```powershell
.venv\Scripts\python.exe read_code_gui.py --open "D:\Anh can doc"
```

## Sử dụng

- **Mở thư mục** bắt đầu danh sách mới: bỏ ảnh, kết quả hiển thị, bộ lọc và tiến độ của thư mục trước. Ảnh gốc và kết quả đã lưu trên đĩa được giữ nguyên.
- **Thêm ảnh** bổ sung các tệp vào danh sách hiện tại. Hủy hộp chọn thư mục không đổi danh sách.
- **Đọc tất cả** xử lý danh sách; **Đọc chọn** xử lý các dòng được chọn. Chưa có ROI thì đọc toàn ảnh và trả các mã tìm được.
- **Chỉnh ROI**: kéo trong khung để di chuyển; kéo một trong 8 điểm hoặc kéo cạnh để đổi kích thước. Khung xem trước cập nhật ngay trong khi kéo.
- **Vẽ ROI**: tạo vùng mới, kể cả khi chồng lên ROI cũ. Kéo trên vùng ảnh trống cũng tạo được ROI. Mỗi ROI nên chứa một mã.
- **Phóng ROI** phóng lớn và căn giữa vùng đang chọn để chỉnh các mã nhỏ trên ảnh lớn. **Vừa ảnh** đặt lại góc nhìn.
- **Kéo ảnh**, chuột phải/chuột giữa hoặc **Space + kéo** để di chuyển ảnh khi phóng lớn. Cuộn chuột phóng ảnh tại con trỏ.
- Khi canvas đang có tiêu điểm, phím mũi tên dịch ROI **1 pixel**; **Shift + mũi tên** dịch **10 pixel**. **Esc** hủy thao tác đang vẽ/chỉnh.
- ROI mới dùng chung trong cùng thư mục. Chỉnh một ROI chỉ đổi ảnh đang xem; **Áp dụng cả thư mục** cập nhật mẫu chung. ROI lưu trong `_CodeReader/roi.json` và nạp lại khi mở lại đúng thư mục đó.
- Kết quả tự lưu thành `_CodeReader/ket_qua_*.csv` trong thư mục nguồn. **Xuất CSV** lưu toàn bộ danh sách hiện tại, mỗi mã một dòng, có tọa độ gốc và giữ số 0 đầu chuỗi. Nếu nguồn chỉ đọc, kết quả tự lưu vào thư mục dữ liệu ứng dụng.
- **F11** mở rộng khung ảnh. **Alt + ←/→** chuyển ảnh. **Ctrl + Enter** đọc tất cả; **Ctrl + S** xuất CSV.

Cấu hình có 3 chế độ: Nhanh (1,5 giây/vùng), Cân bằng (12 giây/vùng), Chuyên sâu (40 giây/vùng). Ảnh quá mờ, lóa hoặc ROI không chứa đủ mã vẫn có thể trả NG; không suy đoán phần mã bị thiếu.

## Dòng lệnh và API

```powershell
.venv\Scripts\python.exe -m modern_reader "D:\Anh can doc" --workers 2 --json --out ket_qua.jsonl
.venv\Scripts\python.exe -m modern_reader anh.png --roi 100 200 500 700 --mode maximum --json
```

```python
from modern_reader import CodeReader, ReaderConfig

reader = CodeReader(ReaderConfig(mode="balanced"))
result = reader.read_detailed("anh.png", roi=(100, 200, 500, 700))
print(result.ok, result.code, result.detections)
```

`read_code_modern.py` giữ điểm chạy/API tương thích cho mã đang sử dụng tên này. `read_code_final.py` và `config.py` vẫn là thành phần thực thi của bộ khôi phục DPM mờ, vì vậy cần đi cùng `modern_reader/`.

## Kiểm thử

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe read_code_gui.py --self-test selftest.json
```

Bộ kiểm thử bao gồm QR biến dạng/âm bản/nhiễu/JPEG, DataMatrix/DPM trên ảnh thật, đa mã, tọa độ ROI, CSV, chuyển thư mục, chỉnh 8 điểm, hủy thao tác, kéo ảnh và khóa chỉnh sửa khi đang đọc. Các ca cần ảnh camera trong `Image/` hoặc `Test QR SUB/` tự bỏ qua nếu không có dữ liệu gốc; các fixture hồi quy nhỏ nằm trong `tests/fixtures/`.

Kết quả kiểm tra ngày 24/12/2026:

- 75 bài kiểm thử đạt; 24/24 tổ hợp QR (8 dạng ảnh × 3 chế độ) đọc đúng nội dung, kể cả số 0 đầu chuỗi.
- Bộ `Test QR SUB` có 54 ảnh hợp lệ. Chạy chế độ `maximum`, giới hạn **8 giây/vùng**, 2 tiến trình, với ROI đã lưu: **14 đọc được, 35 hết thời gian, 5 không tìm thấy mã**. Đây là tỷ lệ đọc theo ROI hiện có; các ảnh này chứa DataMatrix và nhiều vị trí mã khác nhau.
- Có ROI lưu lệch vị trí mã. Ví dụ `Image_20261222101440890.jpg`: ROI mẫu `(1220, 1681, 1441, 2087)` hết thời gian; ROI `(2020, 1720, 2240, 2030)` đọc được `HVTH6N001007402` trong khoảng 0,21 giây. Cần chỉnh ROI riêng cho ảnh bị dịch vị trí, hoặc bỏ ROI để đọc toàn ảnh. Dữ liệu ROI gốc không bị thay đổi trong lần kiểm tra này.

## Đóng gói Windows

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\Build_Program.cmd
```

Chương trình nằm ở `dist/CodeReader_Studio/`, gói ZIP ở `CodeReader_Studio_Portable.zip`. Giữ EXE cùng thư mục `_internal`. `tools/package_portable.py` thu thập giấy phép phụ thuộc vào bản portable.
