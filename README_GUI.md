# CodeReader Studio — giao diện hoàn chỉnh

Mở `dist/CodeReader_Studio/CodeReader_Studio.exe` hoặc `Mo_Giao_Dien.cmd`.

Bản mới hỗ trợ đọc toàn ảnh khi chưa có ROI; ROI dùng chung theo thư mục,
kéo/đổi kích thước riêng từng ảnh, chụp màn hình, tự lưu CSV theo folder và
cascade từ đọc nhanh đến khôi phục mã mờ.

- [Hướng dẫn đầy đủ](docs/HUONG_DAN_SU_DUNG.md)
- [Hướng dẫn PDF](docs/HUONG_DAN_SU_DUNG.pdf)
- [Tổng quan và bài giảng](docs/index.html)
- [Thông tin bản hoàn chỉnh](README_COMPLETE.md)
- [Báo cáo hiệu năng](docs/BAO_CAO_HIEU_NANG.md)

Không có ROI thì đọc toàn ảnh; xóa hết ROI trong thư mục cũng trở về toàn ảnh.
Kết quả từng lượt được lưu ở `<folder>/_CodeReader/ket_qua_*.csv`.
Tọa độ và chỉnh sửa ROI được lưu tại `<folder>/_CodeReader/roi.json`.

Chạy mã nguồn:

```powershell
.\.venv\Scripts\python.exe read_code_gui.py --open "Test QR SUB"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
