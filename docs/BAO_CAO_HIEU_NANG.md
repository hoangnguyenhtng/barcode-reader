# Báo cáo kiểm thử và hiệu năng

## Điều kiện đo
Windows 64-bit, Python 3.11.9; NumPy 2.0.2, OpenCV 4.12.0, SciPy 1.13.1, ZXing-C++ 2.3.0.
Hai worker, chế độ maximum, ngân sách 40 giây. Thời gian giải mã trong benchmark không gồm nạp file.
Đây là phép đo trên máy của project, không phải cam kết chu kỳ cho phần cứng khác. Một số tác vụ build/kiểm thử có thể dùng chung tài nguyên.

## Bộ Image có CSV tham chiếu

| Chỉ số | Trước | Sau |
|---|---:|---:|
| Số ảnh | 68 | 68 |
| Khớp nhãn | 63 | 64 |
| Sai nội dung | 0 | 0 |
| Trung bình (giây) | 4.188 | 4.283 |
| Trung vị (giây) | 0.173 | 0.288 |
| p95 (giây) | 40.009 | 33.741 |
| Thời gian toàn lượt (giây) | 161.173 | 170.029 |

Độ trễ trung bình vẫn bị chi phối bởi ảnh NG dùng hết ngân sách. Không khẳng định mọi ảnh đều nhanh hơn sau thay đổi.

## Kiểm tra đường preview trên Test QR SUB
So sánh riêng việc thử preview trước định vị carrier, với các phần còn lại giữ cùng mã nguồn, cùng chế độ và chính sách trả nhiều mã.
- Trước: đọc được 54/54 ảnh; trung bình 1.045 s; trung vị 1.065 s; p95 1.224 s.
- Sau: đọc được 54/54 ảnh; trung bình 0.577 s; trung vị 0.434 s; p95 1.268 s.
- Hai đường trả cùng tập nội dung ở 54/54 ảnh. Folder này chưa có nhãn để xác định độ chính xác.
Khác tập nội dung cần được đối chiếu trước khi coi là cải thiện hay suy giảm; có thể do một đường đọc tìm thêm hoặc bỏ sót mã.

## Tối ưu vận hành đã xác minh
- Nhóm nhiều ROI của một ảnh: chỉ nạp ảnh một lần, kiểm tra bằng bộ đếm image_reads trong worker.
- Trả sớm ở preview; thử thêm preview 1280 pixel khi bản 720 pixel làm mất module nhỏ.
- Các ảnh khác nhau được xử lý song song; giới hạn luồng trong worker.
- Lưu CSV trên luồng nền, thay tệp nguyên tử; không chặn canvas để ghi cả danh sách.

## Kiểm tra tính đúng và bản portable
Bộ kiểm thử bao gồm đọc toàn ảnh nhiều mã, ROI tách biệt, ROI dùng chung, kéo/đổi kích thước, lưu lại cấu hình, chụp màn hình mô phỏng, hủy worker và CSV.
Bản portable có self-test kiểm tra thư viện native, worker spawn, ROI, CSV và tải bộ khôi phục. Khi chạy kèm ảnh FAIL, báo cáo chứa nội dung và phương pháp thực tế.
Chụp màn hình thật cần phiên desktop hoạt động; môi trường tự động có thể không cung cấp ảnh màn hình.

## Giới hạn
Chưa bảo đảm đọc được mọi mã DPM, mọi kích thước Data Matrix, mã bị che hoặc ảnh mất dữ liệu. Ngưỡng timeout là hợp tác. Mỗi ROI có thể cần chừa nền để định vị. Không diễn giải confidence của khôi phục lưới thành xác suất mã đúng.

## Dữ liệu gốc
- artifacts/complete_before.json
- artifacts/complete_after.json
- artifacts/preview_performance.json
- artifacts/portable_selftest_final.json
- artifacts/blurred_roi_after.json
