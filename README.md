# Hệ Thống Phát Hiện, Định Vị & Giải Mã Code 9 Cấp Độ (`read_code_final.py`)

> Bản giao diện hoàn chỉnh, ROI theo thư mục và tài liệu bài giảng: xem [README_COMPLETE.md](README_COMPLETE.md). Phần dưới giữ lại mô tả phiên bản thuật toán gốc.

Thuật toán Machine Vision bằng Python cho bài toán tự động phát hiện (Detect), định vị (Localization) và giải mã (Decode) mã 1D/2D trong môi trường sản xuất công nghiệp (bao gồm mã in, khắc laser, DPM, Dot-Peen, biến dạng kéo giãn anamorphic, mờ mất nét quang học, phản xạ kim loại và ánh sáng bất lợi).

## 1. Tính năng nổi bật

- **Kiến trúc 9 cấp độ thích nghi (Level 1 → Level 9)** kèm **Early Exit** và **ngân sách thời gian phân tầng** (không bao giờ làm đói các cấp giải mã chuyên sâu khi ảnh khó).
- **Hỗ trợ đa loại mã 1D & 2D**: Data Matrix (ECC200), QR Code, Micro QR, rMQR, Code 128, Code 39, Code 93, PDF417, EAN-13, EAN-8, UPC-A, UPC-E, ITF, Codabar, Aztec, DataBar.
- **3 chế độ vận hành linh hoạt**:
  - `FAST`: ưu tiên chu kỳ máy nhanh (trung bình ~0.76s trên ảnh 20MP, tối đa ≤ 1.5s).
  - `BALANCED`: cân bằng giữa tốc độ và tỷ lệ đọc (đạt **66/68 = 97.1%** trên tập thực tế, trung bình ~2.27s, trung vị ~1.31s).
  - `MAXIMUM`: ưu tiên tối đa khả năng đọc mã khó (đạt **68/68 = 100.0%** trên tập thực tế, trung bình ~2.58s, trung vị ~1.22s).
- **An toàn tuyệt đối cho sản xuất công nghiệp**:
  - **0% sai mã** (xác thực ECC chuẩn + kiểm chứng chéo độc lập bằng `zxing-cpp`, đồng thuận 2 biến thể với `pylibdmtx`).
  - Bảo toàn nguyên vẹn nội dung mã, bao gồm **số `0` ở đầu**.
  - Tự động trả về `"NG"` nếu ảnh không hợp lệ, không đủ bằng chứng giải mã, hoặc phát hiện **nhiều mã có nội dung khác nhau** trong cùng khung hình.
  - **Không bao giờ sửa đổi (mutate)** mảng ảnh đầu vào, không phát sinh ngoại lệ ra ngoài, không mở cửa sổ GUI.
- **Tối ưu & Kiểm thử đầy đủ**: đi kèm `benchmark.py` (so sánh thuật toán + bộ Stress Test 28 kịch bản tổng quát) và `optimize.py` (tìm kiếm tham số với tách tập Tuning/Holdout Validation chống Overfitting).

---

## 2. Cấu trúc thư mục bàn giao

| File | Chức năng |
|---|---|
| `read_code_final.py` | Thuật toán phát hiện, định vị và giải mã 9 cấp độ hoàn chỉnh |
| `config.py` | Cấu hình tham số tập trung (`DecoderConfig`) và 3 preset `FAST` / `BALANCED` / `MAXIMUM` |
| `benchmark.py` | Công cụ benchmark đối chiếu hiệu năng, độ chính xác và chạy Stress Test 28 trường hợp |
| `optimize.py` | Công cụ tự động tối ưu tham số với tách tập phân tầng Tuning / Holdout Validation |
| `requirements.txt` | Danh sách thư viện Python cần thiết |
| `README.md` | Hướng dẫn cài đặt và sử dụng |
| `report.md` | Báo cáo phân tích 4 file cũ, kiến trúc mới và toàn bộ kết quả thực nghiệm |
| `read_code.py`, `read_code_2.py`, `read_code_3.py`, `read_code_4.py` | 4 file mã nguồn gốc (giữ nguyên vẹn để đối chiếu) |

---

## 3. Cài đặt

Yêu cầu Python **3.10+** (đã kiểm thử trên Python 3.13.2, Windows).

```bash
pip install -r requirements.txt
```

Thư viện cốt lõi: `numpy`, `opencv-python`, `scipy`, `zxing-cpp`, `Pillow`, `pylibdmtx` (tùy chọn bổ trợ cho Level 6).

> **Lưu ý trên Windows khi chạy đa tiến trình (`ProcessPoolExecutor`):** nên đặt các biến môi trường `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` để tránh tranh chấp luồng OpenBLAS.

---

## 4. Hướng dẫn sử dụng nhanh

### 4.1. Giao diện chính đơn giản (khuyến nghị cho hệ thống sản xuất)

```python
import cv2
from read_code_final import read_code

image = cv2.imread("test.png")
result = read_code(image)
print(result)  # Trả về chuỗi mã đọc được hoặc "NG"
```

### 4.2. Chọn chế độ vận hành & tham số nâng cao

```python
import cv2
from read_code_final import read_code, read_code_detailed

image = cv2.imread("test.png")

# Chế độ FAST (ưu tiên tốc độ)
code_fast = read_code(image, mode="fast")

# Chế độ BALANCED (mặc định - cân bằng tốc độ & tỷ lệ đọc)
code_bal = read_code(image, mode="balanced")

# Chế độ MAXIMUM (tối đa khả năng đọc mã khó)
code_max = read_code(image, mode="maximum")

# Giới hạn loại mã cụ thể & timeout tùy chỉnh
code_qr = read_code(image, formats=("QRCode", "MicroQRCode"), max_time_s=3.0)

# Nếu truyền ảnh numpy dạng RGB (không phải BGR của OpenCV):
code_rgb = read_code(rgb_array, input_color="RGB")

# Lấy thông tin chẩn đoán chi tiết (cấp độ, phương pháp, thời gian, trace)
detail = read_code_detailed(image, mode="balanced")
print(detail.code, detail.ok, detail.level, detail.method, f"{detail.elapsed_s:.3f}s")
```

### 4.3. Chế độ Debug (lưu trace chẩn đoán, không mở cửa sổ GUI)

```python
code = read_code(image, mode="balanced", debug=True, debug_dir="./debug_logs")
```

Trace JSON chứa hồ sơ ảnh (`ImageProfile`), danh sách ROI phát hiện được, bước giải mã thành công và thời gian thực thi sẽ được ghi vào `debug_dir`.

---

## 5. Sử dụng qua dòng lệnh (CLI)

### 5.1. Đọc một ảnh đơn lẻ

```bash
python read_code_final.py path/to/image.png balanced
python read_code_final.py path/to/image.png maximum
```

### 5.2. Chạy Benchmark & Stress Test

```bash
# Chạy benchmark cả 3 chế độ trên thư mục hiện tại + Stress Test 28 trường hợp
python benchmark.py --modes fast balanced maximum --workers 2 --stress

# So sánh thêm với các thuật toán cũ (legacy)
python benchmark.py --modes fast balanced maximum --include-legacy --workers 2

# Chỉ chạy bộ Stress Test tổng quát & an toàn (28 kịch bản)
python benchmark.py --dir nonexistent_skip_real --stress

# Lưu kết quả benchmark chi tiết ra file JSON
python benchmark.py --modes fast balanced maximum --workers 2 --stress --out bench_report.json
```

### 5.3. Tự động tối ưu tham số (chống Overfitting)

```bash
# Tự động tách 60% Tuning / 40% Holdout Validation phân tầng
python optimize.py --dir . --mode fast --trials 6 --workers 2 --out best_fast_config.json

# Hoặc chỉ định riêng thư mục Validation độc lập
python optimize.py --dir ./train_images --val-dir ./val_images --mode balanced --trials 8 --workers 2
```

---

## 6. Bảng chọn nhanh chế độ vận hành

| Chế độ | Cấp độ kích hoạt | Timeout mặc định | Kết quả thực nghiệm (68 ảnh 20MP) | Khi nào nên dùng |
|---|---|---:|---|---|
| `FAST` | Level 1 → 5 | 1.5s | **55/68 (80.9%)**, avg **0.76s**, 0 sai lệch | Dây chuyền tốc độ cao, chu kỳ máy < 1.5s |
| `BALANCED` | Level 1 → 9 (OSD ≤ 2) | 12.0s | **66/68 (97.1%)**, avg **2.27s**, med **1.31s**, 0 sai lệch | Mặc định cho sản xuất công nghiệp (tối ưu tỷ lệ/tốc độ) |
| `MAXIMUM` | Level 1 → 9 đầy đủ (OSD ≤ 3) | 35.0s | **68/68 (100.0%)**, avg **2.58s**, med **1.22s**, 0 sai lệch | Trạm tái kiểm (re-inspection), ảnh khắc laser/mờ cực khó |

Xem chi tiết phân tích kỹ thuật và toàn bộ số liệu thực nghiệm trong [report.md](report.md).
