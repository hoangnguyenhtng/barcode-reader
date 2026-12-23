# Nâng cấp đọc mã nhỏ trên kim loại

Ngày kiểm tra: 23/12/2026. Trường hợp bổ sung là ảnh người dùng gửi, kích thước 95 × 126 pixel, chứa Data Matrix. Nội dung giải mã trực tiếp từ ảnh là `CVSKO4200297400`; ký tự sau `CVSK` là chữ O.

## Kết quả trước và sau

Đo trên cùng máy, một tiến trình, một luồng OpenCV, chế độ maximum với ngân sách 40 giây. Ảnh đã nạp vào bộ nhớ; có một lượt làm nóng thư viện trước phép đo. Mỗi trường hợp chạy ba lượt. Thời gian dưới đây là trung vị, chưa gồm khởi động ứng dụng, đọc file và cập nhật giao diện.

| Trường hợp | Trước nâng cấp | Sau nâng cấp | Khớp kết quả sau |
|---|---:|---:|---:|
| Ảnh mẫu, toàn ảnh | NG, 838,1 ms | 5,4 ms | 3/3 |
| Ảnh mẫu trong ROI của ảnh lớn hơn | NG, 1.853,0 ms | 6,7 ms | 3/3 |
| Ảnh mẫu xoay 90 độ | NG, 670,7 ms | 291,2 ms | 3/3 |
| QR rõ, tạo cho kiểm thử | 4,3 ms | 4,5 ms | 3/3 |
| Data Matrix rõ, tạo cho kiểm thử | 2,6 ms | 2,8 ms | 3/3 |
| Code128 rõ, tạo cho kiểm thử | 23,3 ms | 24,4 ms | 3/3 |

Đây là phép đo nhỏ trên một ảnh khó và các ảnh kiểm tra, chưa phải ước lượng cho mọi camera. Các ảnh rõ vẫn thành công ở bước `preview:gray`, trước khi chạy bước xử lý mới. Không suy ra rằng mọi ảnh khó sẽ đọc trong 5–7 ms.

Nguồn số đo: `artifacts/compact_dpm_before.json` và `artifacts/compact_dpm_after.json`. Có thể chạy lại bằng `tools/benchmark_compact_dpm.py`. Trong bản portable, bản sao báo cáo nằm trong `verification`.

## Các bước xử lý mới

1. Thử bộ đọc trực tiếp như trước và trả sớm khi thành công.
2. Khi chưa đọc được, ước lượng nền bằng Gaussian trên kênh xám; trừ nền để giảm biến thiên ánh sáng chậm.
3. Chuẩn hóa phần dư bằng percentile 1 và 99, đưa về ảnh 8 bit.
4. Thử một số tỷ lệ ngang/dọc và mức phóng lớn bằng nội suy cubic. Thử thêm đảo cực tính và các kênh màu khi cần.
5. Thêm quiet zone trắng 24 pixel sau khi xử lý cực tính. Đọc bằng ZXing với ngưỡng GlobalHistogram hoặc LocalAverage, giữ độ phân giải ảnh đã chuẩn bị.
6. Chỉ nhận kết quả hợp lệ do bộ giải mã trả về. Ánh xạ các góc mã về tọa độ ảnh gốc, rồi áp dụng bộ lọc nội dung và chính sách nhiều mã hiện có.

Trên ảnh mẫu gốc, biến thể thành công đầu tiên dùng kênh xám, Gaussian sigma 9 pixel trước khi phóng lớn, hệ số ngang 3 và dọc 1,5, ngưỡng GlobalHistogram. Ảnh xoay dùng một biến thể khác trong cùng chuỗi thử.

![Ảnh mẫu gốc](assets/compact_dpm_source.png)

![Biến thể đã giải mã được](assets/compact_dpm_processed.png)

Phóng lớn là nội suy từ pixel đo được. Chương trình không sinh thêm chi tiết hình ảnh hoặc thay ảnh bằng một mã tham chiếu.

## Giới hạn chi phí

Bước mới áp dụng cho ảnh/ROI nhỏ hoặc lõi carrier đã định vị có cạnh dài không quá 640 pixel. Các biến thể tạo lần lượt, dừng ngay khi đọc được. Ngân sách phụ tối đa cho cả bước là 0,15 giây ở Nhanh, 0,6 giây ở Cân bằng và 1,2 giây ở Chuyên sâu/Tự động; mọi lượt vẫn chịu ngân sách tổng của ảnh hoặc ROI.

Nếu bước này không thành công, chương trình tiếp tục chuỗi xử lý và khôi phục đã có khi còn thời gian. ROI vẫn giới hạn phạm vi đọc; kết quả của ảnh trước không được dùng làm nội dung cho ảnh sau. Khi bỏ chọn Data Matrix trong cấu hình, bước mới không được phép trả Data Matrix.

## Sử dụng

Mở bản EXE mới, chọn loại mã **Tự động** hoặc **Data Matrix**, rồi đọc như trước. Chưa vẽ ROI thì đọc toàn ảnh. Khi vẽ ROI, bao đủ mã và chừa một ít nền. Kết quả dùng bước mới hiển thị **Khử nền + chỉnh tỷ lệ ảnh**; CSV lưu cùng nhãn và tên phương pháp `compact_dpm:...`.

Các kiểm thử bổ sung bao gồm ảnh mẫu ở ba chế độ, ảnh xoay, ROI có độ lệch tọa độ, ROI không chứa mã, giới hạn loại mã, bộ lọc nội dung, hết ngân sách, giữ nguyên ảnh đầu vào và lưu CSV qua giao diện. Bộ kiểm thử hiện có cho QR, Data Matrix, mã 1D, nhiều mã và hai ảnh mờ cũ vẫn được chạy.

Tổng cộng 50 kiểm thử đã qua. Chạy lại bộ `Image` có CSV tham chiếu cho kết quả 64/68 ảnh khớp nhãn, không có nội dung đọc sai, bằng số ảnh khớp của bản trước. Bốn ảnh vẫn NG là `11_04_47`, `14_44_07`, `14_48_13` và `14_53_36` ngày 03/09/2026. Báo cáo: `artifacts/compact_dpm_regression.json`; phép đo toàn bộ có lúc chạy cùng tác vụ build, nên không dùng nó để khẳng định cải thiện tốc độ.

Ảnh có module bị mất, vùng lóe sáng bão hòa hoặc biên bị cắt vẫn có thể NG. Bước mới tăng khả năng đọc cho nhóm ảnh nhỏ, nền không đều và bị kéo giãn; không bảo đảm giải mã mọi ảnh khó.
