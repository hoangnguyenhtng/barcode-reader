# Tổng quan: đọc QR Code và Data Matrix trong thị giác máy

## 1. Mục tiêu và phạm vi

Hệ thống nhận ảnh hoặc ảnh chụp màn hình, xác định vùng chứa mã, giải mã và lưu kết quả theo thư mục. Nếu không vẽ ROI, hệ thống tìm mã trên toàn ảnh. Nếu có ROI, chỉ các vùng đó được đưa vào bộ đọc. Mỗi ROI của dự án được thiết kế để chứa một mã.

"Không dùng key" ở đây có hai ý: không cần key kích hoạt thư viện thương mại và không cần biết trước nội dung mã để đoán kết quả. Chương trình dùng OpenCV, NumPy, SciPy và ZXing-C++. QR thông thường là cách biểu diễn dữ liệu; lớp giải mã ảnh không cần khóa bí mật. Nếu dữ liệu bên trong đã được mã hóa riêng, việc đọc biểu tượng chỉ lấy ra dữ liệu đó; giải mã nội dung vẫn cần khóa hợp lệ.

Nhiều ảnh trong project là **Data Matrix**, không phải QR Code. Hai chuẩn có cấu trúc định vị và cách bố trí dữ liệu khác nhau. Cần chọn đúng loại mã khi đánh giá thuật toán.

## 2. Sơ đồ hệ thống

Mở thư mục / chụp màn hình → xác định toàn ảnh hay ROI → đọc nhanh → tiền xử lý khi cần → hiệu chỉnh hình học → khôi phục mã khó → kiểm chứng → hiển thị và tự lưu CSV.

![Luồng xử lý](assets/pipeline.png)

Chương trình không áp dụng toàn bộ bộ lọc cho mọi ảnh. Một mã rõ có thể được đọc ngay ở ảnh xem trước. Mã mờ mới cần thêm thời gian cho hiệu chỉnh tỷ lệ, kênh màu, khử mờ và khôi phục lưới.

## 3. Phân biệt các bước

| Bước | Câu hỏi cần trả lời | Đầu ra |
|---|---|---|
| Thu nhận | Ảnh có đủ nét, ánh sáng và độ phân giải không? | Ảnh gốc |
| Định vị | Mã nằm ở đâu? | Hộp hoặc tứ giác |
| Hiệu chỉnh | Góc chụp và tỷ lệ có làm méo lưới không? | Vùng mã đã chỉnh |
| Phân tách module | Ô nào sáng, ô nào tối? | Lưới quan sát |
| Giải mã | Các module biểu diễn dữ liệu gì? | Nội dung, loại mã |
| Kiểm chứng | Kết quả có vượt qua kiểm tra của bộ đọc không? | OK hoặc trạng thái lỗi |
| Vận hành | Kết quả thuộc ảnh và ROI nào? | CSV và tọa độ |

Đọc không được không đồng nghĩa với thiếu một bộ lọc. Nguyên nhân có thể là mất nét khi chụp, bão hòa do phản xạ, ROI cắt mất cạnh mã, định vị nhầm tam giác trên vật liệu, hoặc mã quá nhỏ sau khi thu ảnh.

## 4. Từ cơ bản đến nâng cao

| Nhóm | Kỹ thuật | Giá trị chính | Điểm cần kiểm soát |
|---|---|---|---|
| Đọc trực tiếp | ZXing trên ảnh xám, nhiều tỷ lệ | Độ trễ thấp | Mã nhỏ có thể mất khi thu nhỏ |
| Cân bằng sáng | Percentile, CLAHE, trừ/chia nền | Tăng khả năng phân biệt module | Có thể tăng cả nhiễu |
| Lọc nhiễu | Gaussian nhẹ, median, bilateral, Non-local Means | Giảm hạt và nền | Không làm mất module nhỏ |
| Nhị phân | Otsu, ngưỡng thích nghi, đảo sáng/tối | Tách vùng sáng/tối | Kích thước vùng lân cận |
| Hình thái | Erode, dilate, open, close | Hỗ trợ mã in chấm/đường đứt | Kernel quá lớn làm dính ô |
| Hình học | Xoay, phối cảnh, nén một trục | Trả lưới về tỷ lệ phù hợp | Không ép mọi mã thành hình vuông |
| Màu và vật liệu | Kênh RGB/HSV, hiệu màu, Mahalanobis | Tách vết khắc khỏi kim loại | Đánh giá trên vật liệu thực |
| Khôi phục | Wiener, mô hình PSF, lấy mẫu lưới | Đọc mã mờ khó | Tốn thời gian; vẫn phải kiểm chứng |

Các kỹ thuật không phải một thứ tự bắt buộc giống nhau cho mọi ảnh. Ngưỡng, tỷ lệ và kernel cần gắn với kích thước module và nguyên nhân ảnh xấu.

## 5. Kết quả đã kiểm tra trong project

Hai ảnh `FAIL_2026_09_03_10_40_11.png` và `FAIL_2026_09_03_10_43_28.png` được đọc ra `GH59-16016A+E6716A1131405`. Các ROI hợp lệ trên hai ảnh cũng đã được kiểm thử bằng luồng worker của giao diện. Một ảnh cần khôi phục lưới; ảnh còn lại cần thêm khử mờ ở một số vùng cắt.

Với `QR1.PNG` chỉ 50 × 93 pixel, nhiều phép xử lý làm đường nét rõ hơn nhưng chưa giải mã trực tiếp được. Chuỗi `CVSKO4200297400` chỉ được đọc từ các ảnh độ phân giải cao có hình dạng tương tự trong dự án; chưa đủ bằng chứng gán chuỗi này cho ảnh nhỏ đó. Đây là ví dụ về sự khác nhau giữa "ảnh nhìn rõ hơn" và "dữ liệu được xác nhận".

Số liệu đo mới nằm trong `artifacts/complete_before.json`, `artifacts/complete_after.json` và báo cáo hiệu năng. Không suy rộng kết quả vài ảnh thành bảo đảm đọc đúng mọi ảnh công nghiệp.

## 6. Thiết kế vận hành

- ROI mẫu dùng chung theo thư mục và giữ nguyên tọa độ pixel gốc.
- Di chuyển hoặc đổi kích thước ROI chỉ sửa ảnh đang chọn. Nút áp dụng cho thư mục cập nhật ROI mẫu khi người dùng chủ động chọn.
- ROI được lưu tại `_CodeReader/roi.json`. Mỗi lượt đọc có CSV riêng tại `_CodeReader/ket_qua_*.csv`.
- Toàn ảnh có thể trả nhiều mã đọc được. Mỗi mã được xuất một dòng CSV; ROI chứa nhiều nội dung khác nhau được báo để khoanh lại.
- Một ảnh được nạp một lần cho nhóm ROI; các ảnh khác nhau chạy song song. CSV được ghi nền và thay tệp theo cách nguyên tử.

## 7. Nguồn tham khảo

QR có cơ chế sửa lỗi và có thể được đọc theo nhiều hướng; không nên đồng nhất khả năng sửa lỗi với phục hồi được mọi vùng mất ảnh. [DENSO WAVE — giới thiệu QR](https://www.qrcode.com/en/about/).

Khả năng sửa lỗi QR được mô tả theo codeword, không phải cam kết rằng bất kỳ một phần diện tích nào bị che cũng đọc được. [DENSO WAVE — error correction](https://www.qrcode.com/en/about/error_correction.html).

Tài liệu các phép xử lý nền tảng: [OpenCV — thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html), [morphology](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html), [geometry](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html).

Bộ đọc dùng trong dự án: [ZXing-C++](https://github.com/zxing-cpp/zxing-cpp). Phiên bản đo trong project được ghi trong báo cáo môi trường; bài giảng không giả định một phiên bản mới hơn đã được cài.
