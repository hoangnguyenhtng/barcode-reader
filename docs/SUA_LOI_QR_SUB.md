# Sửa lỗi đọc ROI kim loại trong Test QR SUB

Ảnh: `Image_20261222095503091.jpg`. ROI trong ảnh gốc: `(1194, 1667) – (1474, 2087)`, kích thước 280 × 420 pixel.

Bản cũ trả NG trên đúng ROI sau khoảng 22,7 giây. Kết quả toàn ảnh trước đó chỉ đọc được hai mã khác ở ngoài ROI; điều đó không xác nhận mã kim loại trong vùng này đã được đọc.

Bản sửa thêm một lượt CLAHE nhẹ, thu nhỏ bằng trung bình diện tích, chỉnh tỷ lệ ngang/dọc và đảo cực tính cho vùng đủ độ phân giải. Bộ đọc native giải mã hợp lệ `CVSKO4200297400`, ký tự sau `CVSK` là chữ O. Lượt API sau sửa mất khoảng 0,135 giây, gồm khoảng 0,102 giây nạp ảnh; số đo này không phải cam kết cho mọi ảnh.

Không gắn nội dung mã với tên file hoặc tọa độ ROI trong thuật toán. Mỗi lượt vẫn phải giải mã từ pixel trong ROI. Các nội dung mong đợi chỉ dùng trong kiểm thử.

![Pixel trong đúng ROI người dùng báo](assets/qr_sub_textured_roi.png)

57 kiểm thử đã qua, gồm kiểm tra đúng ảnh gốc và ROI, giao diện, khung mã, CSV, ảnh mẫu nhỏ và hai ảnh mờ cũ. Báo cáo trước/sau: `artifacts/qr_sub_95503091_before.jsonl`, `artifacts/qr_sub_95503091_after.jsonl`. Bản EXE được kiểm tra riêng bằng `--check-image` và `--check-roi`; báo cáo: `artifacts/portable_selftest_qr_sub_roi.json`.

Mở **`dist/QRSub_Update/CodeReader_Studio/CodeReader_Studio.exe`** hoặc **`Mo_Test_QR_SUB.cmd`**. Bản sửa được build ở thư mục riêng để giữ phiên EXE cũ đang mở của người dùng. Cửa sổ EXE cũ vẫn dùng thuật toán trước đó; mở cửa sổ từ đường dẫn mới để thử lại.

Chọn loại mã Tự động hoặc Data Matrix. Giữ nguyên ROI nêu trên; không cần vẽ lại cho ảnh mẫu. Thuật toán mới chạy được ở Nhanh, Cân bằng, Chuyên sâu và Tự động.

Chạy thêm cùng tọa độ trên 54 ảnh của folder ở chế độ Nhanh cho 8 kết quả native hợp lệ, gồm hai nội dung `CVSKO4100284986` và `CVSKO4200297400`. Đây không phải tỷ lệ chính xác trên toàn folder: chưa có nhãn tham chiếu, và cùng tọa độ không bảo đảm bao đúng mã trong mọi ảnh. Chi tiết: `artifacts/qr_sub_shared_roi_after.json`. Không suy ra mọi mã trong folder đã đọc được.
