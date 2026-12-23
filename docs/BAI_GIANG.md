# Bài giảng: từ ảnh vật liệu đến nội dung QR/Data Matrix

## Mục tiêu học tập

Sau bài học, người học có thể phân biệt QR và Data Matrix; xây dựng luồng đọc tăng dần độ phức tạp; chọn xử lý theo nguyên nhân lỗi; quản lý ROI dùng chung và kết quả theo ảnh; đo tốc độ cùng tỷ lệ đọc đúng. Bài học dùng ảnh thật trong project và mã giả để giải thích kiến trúc, không dùng nội dung mã biết trước để tạo kết quả.

Gợi ý tổ chức: 45 phút nền tảng, 60 phút xử lý cơ bản, 60 phút nâng cao, 60 phút thực hành và 30 phút đánh giá. Có thể tách thành hai buổi.

## Phần 1 — Hiểu đúng bài toán

### 1.1. QR không phải mọi mã vuông

QR thường có ba vùng định vị lớn ở ba góc. Data Matrix có cấu trúc biên đặc và biên timing đặc trưng. Trong project, nhiều mẫu khắc trên kim loại là Data Matrix. Sử dụng bộ dò chỉ hỗ trợ QR cho các mẫu đó sẽ thất bại dù có tăng tương phản.

![Hai loại mã](assets/symbologies.png)

Ví dụ trên được tạo cho bài giảng; không phải ảnh khôi phục từ một mã bị hỏng. Mỗi module là một ô dữ liệu hình học; một module có thể chiếm nhiều pixel ảnh.

### 1.2. Ba nhiệm vụ phải tách rõ

Định vị quyết định vùng đọc; lấy mẫu quyết định giá trị các ô; giải mã diễn giải dữ liệu và kiểm tra sửa lỗi. Bộ giải mã có thể tốt nhưng không cứu được tình huống bộ định vị cắt mã thành hai phần. Lỗi này đã xuất hiện trong luồng ROI cũ của project.

### 1.3. Không dùng key

Đọc biểu tượng QR/Data Matrix thông thường không yêu cầu khóa bí mật. Dự án dùng thư viện mã nguồn mở, không yêu cầu key kích hoạt thương mại. Việc không cần biết trước chuỗi bên trong là yêu cầu kiểm thử quan trọng: thuật toán chỉ nhận ảnh và cấu hình loại mã. Các chuỗi đáp án được đặt ở bài kiểm thử, không nằm trong đường đọc sản phẩm.

## Phần 2 — Chất lượng ảnh trước thuật toán

### 2.1. Mô hình quan sát

Một mô hình hữu ích là `I = H(S) + B + N`: S là biểu tượng thật, H mô tả mờ và biến dạng, B là nền/ánh sáng, N là nhiễu. Với vật liệu phản xạ, tương tác có thể phức tạp hơn phép cộng; mô hình này giúp phân loại nguyên nhân, không phải mô tả vật lý đầy đủ.

- Ảnh không đều sáng: thử ước lượng và loại nền.
- Ảnh có hạt: thử lọc nhẹ, bảo toàn kích thước ô.
- Ảnh mất nét: cân nhắc mô hình mờ và độ tin cậy của lưới.
- Ảnh bị kéo giãn: hiệu chỉnh hình học trước khi kết luận các ô sai.
- Điểm sáng bão hòa: không thể suy ra chắc chắn chi tiết đã mất chỉ từ tăng tương phản.

### 2.2. Pixel trên module

Giả sử mã có N ô trên một trục và ảnh mã rộng P pixel, tỷ lệ quan sát xấp xỉ `p = P/N`. Khi thu ảnh quá nhỏ, các ô lân cận trộn lẫn. Phóng lớn sau đó chỉ nội suy dữ liệu đã có. Độ nét nhìn thấy trên ảnh phóng không chứng minh thông tin đã được phục hồi.

Không đặt một ngưỡng pixel/module cố định cho mọi camera: kết quả còn phụ thuộc tiêu cự, tương phản, nhiễu, hướng chuyển động và bộ đọc. Đo trên ảnh thực ở tỷ lệ gốc.

### 2.3. ROI và quiet zone

ROI phải bao đủ mã và một phần nền quanh cạnh. ROI chạm mất biên có thể làm sai định vị; ROI quá rộng có thể đưa thêm tam giác hoặc viền carrier vào bài toán. Quy trình tốt cho ảnh cố định là tạo ROI mẫu rồi kéo chỉnh riêng ảnh bị lệch.

## Phần 3 — Đường đọc cơ bản

### 3.1. Đọc trực tiếp trước

Mã rõ không cần CLAHE, morphology hoặc khử mờ. Thử ảnh xám xem trước và thoát sớm nếu bộ đọc có kết quả hợp lệ. Trên ảnh lớn, một lần đọc preview có thể tiết kiệm toàn bộ bước định vị carrier.

```python
from modern_reader import CodeReader, ReaderConfig

reader = CodeReader(ReaderConfig(mode="maximum"))
result = reader.read_detailed("image.png")
print(result.ok, result.code, result.method, result.elapsed_s)
```

`maximum` là ngân sách và các bước được phép thử, không có nghĩa mọi ảnh đều chờ hết 40 giây. Khi tích hợp máy, kiểm tra `ok` và `status`; một mã thật có thể chứa chuỗi ký tự `NG`.

### 3.2. Xám và kênh màu

Ảnh xám giảm chi phí nhưng có thể làm mất tương phản giữa hai màu gần độ sáng. DPM trên kim loại có thể nổi rõ hơn ở hiệu `R-B` hoặc `G-B`. Các phép chiếu màu cần được kiểm tra bằng việc giải mã, không chỉ bằng cảm giác nhìn.

### 3.3. Cân bằng tương phản

Chuẩn hóa percentile đặt vùng cường độ quan tâm vào dải 0–255. CLAHE tăng tương phản theo các ô cục bộ có giới hạn. Trừ nền dùng `F = I - Gaussian(I)` để giảm thay đổi sáng chậm; chia nền phù hợp với một số biến thiên dạng nhân.

Các phép này có thể làm nổi cả vết xước. Luôn giữ ảnh gốc và ghi lại tên biến thể thành công để có thể lặp lại.

Ca thực nghiệm bổ sung: ảnh Data Matrix trên kim loại 95 × 126 pixel đọc được bằng trừ nền Gaussian, chuẩn hóa percentile và chỉnh tỷ lệ trước khi đưa vào ZXing. Xem [báo cáo nâng cấp](NANG_CAP_DPM_NHO.pdf) để đối chiếu ảnh, tham số thành công, chi phí và giới hạn. Chương trình tạo biến thể lần lượt trong ngân sách riêng, sau khi bước đọc trực tiếp thất bại.

### 3.4. Lọc nhiễu

Gaussian nhẹ làm trơn nhiễu nhưng cũng làm mờ biên. Median hữu ích với một số hạt ngoại lai. Bilateral giữ biên theo khác biệt cường độ; Non-local Means có chi phí lớn hơn. Không chọn kernel 5×5 một cách máy móc khi module chỉ rộng hai pixel.

## Phần 4 — Ngưỡng và hình thái

### 4.1. Ngưỡng toàn cục và cục bộ

Ngưỡng cố định áp cùng một giá trị cho cả ảnh. Otsu chọn ngưỡng từ phân bố cường độ. Ngưỡng thích nghi thay đổi theo lân cận, có ích khi nền không đều. Đây là các giả thuyết phân tách, không phải cách tạo thêm dữ liệu. [OpenCV — thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html).

```python
import cv2

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
binary = cv2.adaptiveThreshold(
    clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 31, 3,
)
```

Đoạn mã minh họa chỉ tạo một biến thể; các số 31 và 3 không phải cấu hình tối ưu cho mọi ảnh.

### 4.2. Morphology có mục đích

Erode làm co vùng sáng, dilate làm nở; open hỗ trợ loại hạt nhỏ và close hỗ trợ nối khe nhỏ. Một kernel sai tỷ lệ có thể biến hai ô thành một. Với mã in chấm, thu nhỏ bằng trung bình diện tích đôi khi hiệu quả hơn một chuỗi morphology mạnh. [OpenCV — morphology](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html).

![Ví dụ xử lý](assets/processing_examples.png)

## Phần 5 — Hiệu chỉnh hình học

### 5.1. Xoay và phối cảnh

Xoay xử lý thay đổi góc trong mặt phẳng. Homography mô tả phép chiếu giữa hai mặt phẳng qua tứ giác. Hiệu chỉnh cần giữ lại đủ biên và ánh xạ kết quả về tọa độ ảnh gốc. [OpenCV — geometry](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html).

### 5.2. Kéo giãn một trục

Một số mẫu trong project bị kéo theo chiều dọc. Thử giảm tỷ lệ một trục có thể đưa module về hình dạng thuận lợi cho bộ đọc. Không ép mọi vùng về hình vuông: Data Matrix có biến thể chữ nhật hợp lệ.

### 5.3. Tọa độ trên canvas

Với độ phóng s và gốc hiển thị `(ox, oy)`, tọa độ ảnh có dạng `x = (canvas_x - ox)/s`. Cần tính cả cuộn canvas. Việc giữ ROI khi chuyển ảnh phải lưu tọa độ ảnh gốc, không lưu tọa độ trên cửa sổ. Nếu hai ảnh khác kích thước, cùng một tọa độ pixel có thể không còn bao được vật liệu.

## Phần 6 — DPM và khôi phục nâng cao

### 6.1. Tách nền vật liệu

Vết khắc có thể vừa tối vừa sáng do rãnh và phản xạ. Hệ thống dùng kênh màu, độ biến thiên cục bộ và đặc trưng gradient để tìm cấu trúc lưới. Mahalanobis được dùng như đặc trưng khác biệt màu trong vùng; đây không phải xác suất mã đúng.

### 6.2. Khử mờ

Wiener là cách khử mờ có điều chuẩn; nếu PSF không phù hợp hoặc điều chuẩn quá yếu, nhiễu và ringing tăng. Richardson–Lucy có thể hữu ích trong thử nghiệm nhưng không được mặc định xem là tốt hơn. Project dùng thêm mô hình PSF và nghiệm bị ràng buộc khi các bước nhẹ thất bại.

Trong miền tần số, dạng đơn giản của Wiener có thể viết `F_hat = conj(H) * G / (abs(H)^2 + K)`. H là đáp ứng mờ, G là ảnh quan sát và K điều tiết khuếch đại nhiễu. K quá nhỏ có thể khuếch đại những tần số H gần bằng không. Mục tiêu vận hành không phải làm ảnh sắc nhất mà là lấy mẫu module đủ ổn định để giải mã.

Tăng nét bằng unsharp mask chỉ tăng một phần thành phần tần số cao. Nó không tương đương với khử mờ có mô hình, và không khôi phục chắc chắn vùng đã bão hòa hay dữ liệu chưa được cảm biến ghi lại.

### 6.3. Lấy mẫu lưới và kiểm chứng

Định vị khung → ước lượng số module và hướng → tinh chỉnh vị trí lấy mẫu → phân loại ô → gọi giải mã và kiểm tra sửa lỗi. Cần ghi rõ đâu là ảnh quan sát, đâu là lưới suy ra. Các kết quả từ tìm kiếm sâu phải đi qua kiểm chứng của bộ đọc.

QR có sửa lỗi Reed–Solomon. Mức sửa lỗi gắn với codeword và cấu trúc chuẩn, không phải một quyền cho phép đoán tùy ý phần ảnh mất. [DENSO WAVE — error correction](https://www.qrcode.com/en/about/error_correction.html).

### 6.4. Hai tình huống của project

Hai ảnh `10_40_11` và `10_43_28` đều trả `GH59-16016A+E6716A1131405`. Trong kiểm tra ROI, ảnh đầu được đọc qua khôi phục lưới; ảnh sau có vùng cần khử mờ kết hợp lưới. Hệ thống đã được sửa để ưu tiên toàn ROI người dùng, thay vì tự chọn một mảnh nhỏ của mã.

Ngược lại, ảnh `QR1.PNG` 50×93 pixel chưa cho kết quả trực tiếp hợp lệ sau các thử nghiệm. Đường biên rõ hơn không đủ để xác nhận chuỗi bên trong. Một chuỗi đọc từ ảnh tương tự phải được ghi là ứng viên cho đến khi đối chiếu đúng nguồn.

## Phần 7 — Kiến trúc ưu tiên tốc độ

### 7.1. Cascade và early exit

Mã giả của bộ điều phối:

```text
nạp ảnh một lần
chọn toàn ảnh hoặc các ROI
thử đọc nhanh trên preview
nếu đọc được: kiểm chứng rồi trả
nếu chưa được: thử tỷ lệ, sáng/tối và các biến thể nhẹ
nếu có bằng chứng lưới và còn ngân sách: khôi phục sâu
ghi thời gian, phương pháp, trạng thái và kết quả
```

Nút Tự động dùng cascade này với ngân sách tối đa cho ảnh khó. Nhanh và Cân bằng là lựa chọn đánh đổi khi chu kỳ máy ngắn. Không có cấu hình vừa nhanh nhất tuyệt đối vừa đọc được mọi ảnh.

### 7.2. Chi phí cần tách

Đo riêng thời gian nạp file, giải mã, khởi tạo worker, vẽ giao diện và lưu CSV. Một phép lọc nhanh hơn chưa chắc làm cả ứng dụng nhanh hơn nếu ảnh 20MP bị nạp lại cho từng ROI.

Project nhóm các ROI của cùng ảnh vào một worker, nạp ảnh một lần và xử lý các ảnh khác nhau song song. Các luồng số học được giới hạn để tránh nhiều worker đồng thời tự tạo nhiều luồng CPU. Cache chỉ lưu tính toán trung gian hoặc ảnh trong nhóm, không trả lại mã của ảnh trước.

### 7.3. Đo kết quả đúng

Với nhãn tham chiếu, phân biệt đúng, sai nội dung và không đọc được. Báo trung vị, p95, trung bình và tổng thời gian, cùng ngân sách mỗi ảnh. Với thư mục chưa có nhãn, chỉ báo số ảnh/mã đọc được; không gọi đó là độ chính xác.

Benchmark mới của project được điền từ JSON đo thực tế vào báo cáo hiệu năng. Các trường hợp hết thời gian vẫn tính trong thống kê; không bỏ ảnh NG để làm đẹp số trung bình.

## Phần 8 — Thiết kế cho người vận hành

Không ROI: tìm các mã đọc được trên toàn ảnh. Có ROI: mỗi vùng là một tác vụ độc lập. Vẽ ROI mới tạo mẫu chung cho thư mục; kéo và đổi kích thước sửa ảnh đang xem. Nút áp dụng cho thư mục là hành động riêng để tránh làm lệch hàng loạt ảnh khi chỉ một ảnh lệch vị trí.

Mỗi lượt đọc tạo tệp CSV mới để giữ lịch sử. Các dòng có file, phạm vi, ROI, chỉ số mã, nội dung, trạng thái, thời gian và phương pháp. Kết quả dở dang được lưu khi dừng. File ROI chỉ chứa cấu hình hình học, không chứa mã đáp án.

## Phần 9 — Thực hành và kiểm tra kiến thức

1. Đọc cùng một ảnh ở ba chế độ. So sánh thời gian và phương pháp, không chỉ OK/NG.
2. Đặt hai mã trong cùng ảnh. So sánh toàn ảnh với hai ROI độc lập.
3. Tạo ROI chung, chuyển ảnh, kéo ROI trên ảnh lệch và mở lại thư mục. Kiểm tra cấu hình còn đúng.
4. Tạo ảnh không đều sáng và ảnh mờ từ cùng một mã sạch. Chọn hai nhóm xử lý khác nhau.
5. Đọc lại hai ảnh FAIL của project và kiểm tra chuỗi xuất CSV.
6. Trình bày vì sao một ảnh tăng nét không chứng minh rằng dữ liệu đã được khôi phục.

Gợi ý đánh giá: đúng quy trình và phạm vi ROI (30%), dữ liệu và trạng thái (30%), đo tốc độ có điều kiện rõ (25%), giải thích giới hạn và chọn xử lý phù hợp (15%).

### Đáp án thảo luận ngắn

- CLAHE không bảo đảm giải mã: có thể tăng cả nhiễu hoặc không khắc phục được hình học.
- ROI quá sát có thể bỏ biên; ROI quá rộng có thể thêm vật thể gây nhầm định vị.
- p95 mô tả đuôi độ trễ, quan trọng khi chu kỳ máy bị chi phối bởi ảnh khó.
- Cache hình học hoặc dữ liệu PSF khác với tái sử dụng nội dung mã của khung trước.
- Mã nhận từ ảnh tương tự không tự động trở thành đáp án của ảnh đang kiểm tra.

## Tài liệu đối chiếu

- [DENSO WAVE — QR overview](https://www.qrcode.com/en/about/)
- [DENSO WAVE — Error correction](https://www.qrcode.com/en/about/error_correction.html)
- [OpenCV — Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
- [OpenCV — Morphology](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)
- [OpenCV — Geometry](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html)
- [ZXing-C++ — implementation and license](https://github.com/zxing-cpp/zxing-cpp)
- Các tệp mã nguồn và báo cáo thực nghiệm trong project là cơ sở cho phần triển khai và tình huống thực tế.
