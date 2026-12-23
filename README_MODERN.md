# Bộ đọc mã công nghiệp phiên bản 2

**Giao diện desktop:** nhấp đúp `Mo_Giao_Dien.cmd`. Hướng dẫn tại [README_GUI.md](README_GUI.md).

Chương trình mới: `read_code_modern.py`; thư viện: `modern_reader/`.
Các file `read_code*.py`, `config.py` và tài liệu cũ được giữ nguyên.

## Cài đặt và chạy

Python 3.10 trở lên. Môi trường đã kiểm tra: Python 3.11.9, NumPy 2.0.2,
OpenCV 4.12.0, SciPy 1.13.1, zxing-cpp 2.3.0, Windows.

```powershell
pip install -r requirements-modern.txt
python read_code_modern.py Image/PASS_2026_09_03_15_03_29.png
python read_code_modern.py Image --workers 2 --out artifacts/results.csv
python read_code_modern.py Image --workers 2 --json --out artifacts/results.jsonl
```

Đọc một ảnh, giới hạn chuẩn mã và chọn chế độ:

```powershell
python read_code_modern.py Image/FAIL_2026_09_03_10_40_11.png --mode maximum --formats DataMatrix --json
python read_code_modern.py path/to/image.png --roi 100 200 900 1400 --max-time 3
```

`fast`: ngân sách 1,5 giây, không dùng khôi phục lưới sâu.
`balanced`: 12 giây; `maximum`: 40 giây và cho phép OSD bậc 3.
`--no-recovery` chỉ chạy cascade mới.
Các giới hạn thời gian là **hợp tác**: kiểm tra giữa các lượt đọc và trong các
vòng tối ưu; một lời gọi native đang chạy vẫn có thể vượt mốc. Thời gian của CLI
tính cả đọc file; benchmark tách thời gian đọc file khỏi thời gian giải mã.

Mã thoát CLI: `0` nếu mọi ảnh đọc thành công, `2` nếu có ảnh NG hoặc lỗi tham số.
ROI giới hạn phạm vi đọc; chương trình không đọc ra ngoài ROI đã chỉ định.
Với Data Matrix ở chế độ `balanced` hoặc `maximum`, ROI do người dùng chỉ định
được ưu tiên khi định vị lưới để tránh cắt mất các phần của mã mờ. Đường đọc
này dùng cùng bộ khử mờ, sửa lỗi và kiểm chứng kết quả đang có.

Các bảng benchmark bên dưới là số liệu trước thay đổi ngân sách 40 giây và
đường khôi phục ROI. Kiểm tra hai ảnh mờ cụ thể được lưu trong
`artifacts/blurred_roi_after.json` và `artifacts/blurred_roi_after.csv`.

## Dùng trong Python

```python
import cv2
from read_code_modern import CodeReader, ReaderConfig, read_code

image = cv2.imread("image.png")  # BGR mặc định
code = read_code(image)         # chuỗi nội dung hoặc "NG"

reader = CodeReader(ReaderConfig(
    mode="balanced",
    formats=("DataMatrix", "QRCode"),
    max_time_s=5.0,
    # expected_pattern=r"SN-\d{12}",  # chỉ bật nếu hệ thống có quy tắc dữ liệu này
))
detail = reader.read_detailed(image)
print(detail.ok, detail.status, detail.code, detail.method, detail.elapsed_s)
print(detail.timings_ms, detail.attempts, detail.diagnostics)
```

Tái sử dụng `CodeReader` cho nhiều ảnh để tránh khởi tạo cấu hình lặp.
Ảnh RGB dùng `ReaderConfig(input_color="RGB")`. Đầu vào còn hỗ trợ grayscale,
RGBA/BGRA (bỏ alpha), uint16, float [0,1]/[0,255], PIL, bytes và đường dẫn Unicode.
Không thay đổi mảng ảnh hoặc cờ writeable của bên gọi.

`status` phân biệt `ok`, `not_found`, `invalid_input`, `timeout`, `ambiguous`,
`rejected`, `error`. `expected_pattern`, `min_length`, `max_length` là kiểm tra
nội dung tùy chọn. Lỗi cấu hình được báo bằng `ValueError`; lỗi dữ liệu ảnh nằm
trong kết quả chi tiết. Nội dung hợp lệ thực sự có thể là chuỗi `"NG"`, vì vậy
khi tích hợp máy sản xuất nên kiểm tra `detail.ok`.

`confidence=None` ở đường đọc thư viện; không gán xác suất chính xác giả định.
Với khôi phục lưới, confidence là tỷ lệ khớp bit, không phải xác suất đúng mã.
`attempts` đếm các lượt đọc qua adapter; không bao gồm các lần kiểm chứng ma trận
nằm bên trong bộ khôi phục. Các timing có thể lồng nhau ở bước xác minh kết quả.

Nếu bật cả EAN13 và UPCA, kết quả tương đương UPC-A được biểu diễn thành EAN-13
13 chữ số để giữ số 0 đầu. Muốn UPC-A 12 chữ số, dùng `formats=("UPCA",)`.

Đọc nhiều file với số tác vụ chờ được giới hạn:

```python
from pathlib import Path
from read_code_modern import read_many, ReaderConfig

if __name__ == "__main__":  # cần có khi chạy đa tiến trình trên Windows
    for path, result in read_many(Path("Image").glob("*.png"),
                                  config=ReaderConfig(), workers=2):
        print(path, result.status, result.code)
```

## Những thay đổi chính

1. Adapter gọi đúng API zxing-cpp, hỗ trợ cả thuộc tính `valid` và `is_valid`.
   Bản cũ truyền `try_invert`/`try_denoise` không được zxing-cpp 2.3 hỗ trợ,
   làm mất các đường đọc nhanh. Bản mới đảo cực tính bằng xử lý ảnh rõ ràng.
2. Bộ điều phối theo loại ảnh: ảnh có pad công nghiệp đi thẳng vào đường ROI
   đã kiểm chứng, tránh lặp cascade trước đó; ảnh thông thường đi qua preview,
   các biến thể được tạo khi cần, tile chồng lấn và khôi phục chuyên sâu.
3. Tính Mahalanobis trước khi đổi tỷ lệ ngang/dọc; dùng lại kết quả định vị pad
   trong cùng lần đọc. Tile giữ lại độ phân giải cho mã nhỏ trong ảnh lớn.
4. Tái sử dụng bộ khôi phục Data Matrix hiện có qua module cách ly; không sửa
   các hàm toàn cục của module gốc. Kết quả khôi phục vẫn phải qua kiểm chứng.
5. Tính syndrome và khử Gauss–Jordan GF(256) bằng tra bảng vector hóa. Giải chập
   dùng phép giải hệ tam giác đúng cấu trúc, tái sử dụng tối đa 8 phân tích
   Cholesky. Các phép tính được đối chiếu với thuật toán gốc bằng kiểm thử.
   Cache RS giới hạn 4096 trạng thái và cache ma trận xóa 256 trạng thái **trong
   từng lần đọc**; cache PSF tối đa 96 MiB mỗi tiến trình, ngoài cache phân tích
   Cholesky nhỏ hơn 24 MiB. Không trả lại nội dung từ khung hình trước.
6. Từ chối nhiều nội dung khác nhau khi phát hiện được; kiểm tra bổ sung bằng
   binarizer khác và các pad ứng viên. Mã 1D yếu cần thêm xác nhận trên đường
   ảnh gốc; bộ khôi phục không nhận ITF/Codabar/Code39/DataBar từ các phép chiếu
   màu hay biến đổi hình thái mạnh, kể cả khi thư viện báo chúng hợp lệ.
7. Batch gửi đường dẫn thay vì sao chép ảnh lớn qua IPC; mỗi worker có reader
   riêng, giữ thứ tự đầu vào và chỉ nạp trước tối đa `2 × workers` tác vụ.

Không có mô hình học sâu hay dữ liệu mã mẫu hardcode. Tỷ lệ đọc cần được đánh
giá lại với camera, sản phẩm và ánh sáng thực tế. Không thể bảo đảm 0% sai mã.
Kiểm tra nhiều mã chỉ có thể xét các mã phát hiện và đọc được; không chứng minh
rằng ảnh hoàn toàn không có mã thứ hai. Bộ khôi phục lưới kế thừa vẫn chỉ xét
một số kích thước Data Matrix vuông; đường ZXing hỗ trợ rộng hơn.

## Kiểm chứng và benchmark

Kết quả đo trên cùng 68 ảnh có CSV tham chiếu, 2 worker; thời gian không gồm
đọc file. Đây là kết quả trên môi trường kiểm thử, không phải bảo đảm cho ảnh mới.

| Phiên bản/chế độ | Khớp CSV | Trung bình/ảnh | Lệch CSV |
|---|---:|---:|---:|
| Bản gốc `balanced` | 59/68 | 5,28 s | 0 |
| Bản gốc chỉ sửa adapter tương thích | 62/68 | 1,61 s | 0 |
| Bản mới `fast` | 55/68 | 0,45 s | 0 |
| Bản mới `balanced` | 63/68 | 1,60 s | 0 |
| Bản mới `maximum` | 64/68 | 3,15 s | 0 |

Bản mới `balanced` nhanh hơn bản gốc khoảng **3,3 lần**, đọc thêm 4 ảnh. So với
bản chỉ sửa tương thích, thời gian trung bình gần tương đương và đọc thêm 1 ảnh;
trung vị chậm hơn do các bước kiểm chứng bổ sung. `maximum` vẫn còn 4 ảnh NG.
Các kiểm thử tự động hiện tại: **21/21 đạt**.

```powershell
python -m unittest discover -s tests -v
python benchmark_modern.py --engines legacy compatible modern --labeled-only --workers 2 --out artifacts/comparison.json
python benchmark_modern.py --engines modern --workers 2 --out artifacts/all_images.json
```

`legacy` là bản gốc; `compatible` là engine gốc với adapter tương thích;
`modern` là cascade và bộ điều phối mới. So sánh thêm `compatible` giúp thấy rõ
phần lợi ích đến từ sửa tương thích và phần đến từ thuật toán.

Thư mục hiện có 125 ảnh: 68 PNG có kết quả tham chiếu trong CSV và 57 JPG chưa
có nhãn đối chiếu. Benchmark tách tỷ lệ đọc được, số đúng/sai trên ảnh có nhãn
và số ảnh chưa có nhãn. Việc khớp CSV là kiểm tra tính nhất quán với CSV, không
tự chứng minh CSV là ground truth độc lập. Xem số đo thực tế trong
`artifacts/UPGRADE_REPORT.md` và dữ liệu máy đọc được
`artifacts/upgrade_benchmark.json`.

