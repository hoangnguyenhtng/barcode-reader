# CodeReader Studio — hướng dẫn sử dụng bản hoàn chỉnh

## 1. Khởi động

Bản sửa ROI kim loại trong Test QR SUB nằm tại `dist/QRSub_Update/CodeReader_Studio/CodeReader_Studio.exe`; `Mo_Test_QR_SUB.cmd` và `Mo_Giao_Dien.cmd` ưu tiên bản này. Xem [ghi chú sửa lỗi](SUA_LOI_QR_SUB.md) để đối chiếu đúng ảnh và ROI. Cửa sổ bản cũ đang mở cần được mở lại từ bản cập nhật để dùng thuật toán mới.

Mở `dist/CodeReader_Studio/CodeReader_Studio.exe`. Bản portable gồm cả thư mục `_internal` bên cạnh EXE; giữ nguyên thư mục khi sao chép sang máy Windows 64-bit khác. Không cần cài Python hoặc nhập key kích hoạt. Tệp `Mo_Giao_Dien.cmd` trong project cũng mở bản chạy này.

Đọc ảnh và xử lý diễn ra trên máy. Các chức năng chính gồm mở folder, đọc toàn ảnh hoặc ROI, kéo/đổi kích thước ROI, đọc ảnh chụp màn hình và tự lưu CSV theo thư mục.

## 2. Mở folder và đọc toàn ảnh

1. Bấm **Mở thư mục** và chọn folder ảnh. Chương trình tìm cả các thư mục con.
2. Khi chưa có ROI, cột Vùng đọc ghi **Toàn ảnh**. Bấm **Đọc tất cả** để tự tìm mã.
3. Nếu đọc được nhiều mã trên toàn ảnh, phần nội dung hiển thị các chuỗi và CSV có một dòng cho mỗi mã đọc được.
4. Chọn hàng trong danh sách cột phải để xem ảnh và kết quả.

"Nhiều mã đọc được" không bảo đảm phát hiện được mọi mã khó hoặc bị che trong ảnh. Khi cần kiểm tra một vị trí cụ thể, dùng ROI quanh vị trí đó.

Chương trình tự vẽ **khung xanh quanh mã đã đọc được**, kèm số thứ tự và nội dung. Khi đọc nhiều ROI trên một ảnh, tất cả mã đã đọc được vẫn hiện cùng lúc; chuyển hàng đang chọn không làm mất khung của ROI khác. Khung bám theo ảnh khi zoom hoặc cuộn. ROI chỉnh sửa và khung kết quả là hai đối tượng riêng: kéo ROI để đổi vùng đọc, rồi đọc lại để cập nhật kết quả.

Mã cùng nội dung ở hai vị trí khác nhau có hai khung và hai dòng CSV. Khung nét đứt có nhãn **vùng đọc** là vùng ứng viên khi bước xử lý không cung cấp được bốn góc mã; khung liền lấy từ bộ giải mã hoặc khung mã do bước khôi phục định vị. Ảnh/ROI NG không có khung mã thành công màu xanh.

## 3. ROI dùng chung trong folder

- Bấm **＋ ROI**, kéo khung quanh đủ mã và chừa một ít nền. ROI mới được áp dụng ở đúng tọa độ pixel đó cho các ảnh trong cùng thư mục.
- Bấm **Ảnh trước/Ảnh sau**, hoặc Alt + mũi tên trái/phải. ROI vẫn giữ tọa độ, không cần vẽ lại.
- Muốn thêm vùng đọc thứ hai, bấm **＋ ROI** rồi vẽ tiếp.
- Mỗi thư mục vật lý có mẫu ROI riêng; thư mục con cũng được lưu riêng.

ROI lưu theo pixel ảnh gốc, không tự co giãn theo kích thước ảnh mới. Nếu folder chứa ảnh khác kích thước, cần kiểm tra lại vùng có nằm trong ảnh không. ROI không hợp lệ có thể được báo trong kết quả thay vì tự tìm mã ở vùng khác.

## 4. Khi ảnh bị lệch vị trí

Kéo bên trong ROI để di chuyển. Kéo ô vuông ở góc để đổi kích thước. Chỉnh như vậy chỉ áp dụng cho ảnh đang chọn; các ảnh khác giữ nguyên mẫu ROI.

Nếu muốn dùng vị trí vừa sửa làm mẫu cho mọi ảnh, chọn **Áp dụng ROI cho thư mục**. Các kết quả bị ảnh hưởng được đưa về Chưa đọc để tránh gắn mã cũ với tọa độ mới.

**Xóa ROI** bỏ vùng đang chọn khỏi mẫu thư mục. **Bỏ ROI thư mục** xóa các vùng chung và đưa các ảnh trở về đọc Toàn ảnh.

ROI và các chỉnh sửa riêng từng ảnh được lưu tại `<folder>/_CodeReader/roi.json`, nên mở lại folder vẫn khôi phục được cấu hình. File này chỉ lưu tọa độ, không lưu nội dung mã để tái sử dụng kết quả.

## 5. Chọn tốc độ và độ sâu

Mặc định **Tự động** thử đọc nhẹ trước, chỉ tăng xử lý khi chưa đọc được. Ngân sách tối đa là 40 giây cho mỗi ảnh hoặc ROI; ảnh dễ trả sớm. Có thể mở **Cấu hình** để chọn:

| Chế độ | Mục đích | Ngân sách mặc định |
|---|---|---:|
| Tự động | Ưu tiên đọc nhanh, còn khả năng khôi phục ảnh khó | 40 giây/vùng |
| Nhanh | Kiểm tra chu kỳ ngắn, có thể bỏ qua mã rất khó | 1,5 giây/vùng |
| Cân bằng | Cân đối thời gian và khả năng đọc | 12 giây/vùng |
| Chuyên sâu | Cho phép đầy đủ bước khử mờ/khôi phục hiện có | 40 giây/vùng |

Giới hạn là hợp tác: lời gọi thư viện đang chạy có thể vượt mốc một ít. Với nhiều ROI, thời gian của một ảnh có thể cộng từ nhiều vùng. Nút **Dừng** kết thúc worker đang đọc và giữ những kết quả đã hoàn thành.

Để tăng tốc: chỉ bật loại mã cần dùng, khoanh ROI đủ nhỏ nhưng không cắt mất biên, chọn số worker phù hợp CPU và tránh chạy nhiều ứng dụng xử lý ảnh cùng lúc. Chương trình nhóm ROI của một ảnh để chỉ đọc file một lần.

Với mã nhỏ trên kim loại, bước khử nền và chỉnh tỷ lệ ảnh tự chạy khi đọc trực tiếp chưa thành công. Chọn loại mã **Tự động** hoặc **Data Matrix** cho ảnh mẫu Data Matrix; không cần thao tác tăng nét thủ công. Kết quả và CSV ghi **Khử nền + chỉnh tỷ lệ ảnh** nếu bước này thành công. Xem [ca kiểm tra ảnh nhỏ](NANG_CAP_DPM_NHO.pdf) để biết số đo và phạm vi áp dụng.

Với Data Matrix **chữ nhật** khắc laser trên kim loại (ví dụ 12×26, module sáng/tối đảo theo góc chiếu sáng), chương trình có thêm bước **định vị viền + giải mã mềm RS**: khớp mẫu viền chữ L và cạnh timing ở mọi kích thước chữ nhật chuẩn (8×18 đến 16×48), cả hai cực tính, tinh chỉnh hình học rồi giải mã Reed–Solomon từ giá trị mềm của từng module. Kết quả chỉ được chấp nhận khi ma trận đã sửa khớp với ảnh đo được, dữ liệu/pad hợp lệ và ZXing đọc lại độc lập từ bản dựng sạch; không đủ bằng chứng thì trả `NG`, không đoán nội dung. Kết quả và CSV ghi **Định vị viền + giải mã mềm RS** nếu bước này thành công. Ảnh chụp lại qua màn hình/ảnh ghép đã thu nhỏ có thể mất quá nhiều tín hiệu — khi đó hãy dùng file ảnh gốc độ phân giải đầy đủ.

## 6. Đọc code trên màn hình

Bấm **Chụp màn hình**. Chương trình thu nhỏ cửa sổ của chính nó, chụp màn hình hiện tại, đưa ảnh vào danh sách và tự đọc. Đây là chụp từng lần theo thao tác người dùng, không phải ghi hình nền liên tục.

Ảnh chụp được giữ trong thư mục dữ liệu ứng dụng của người dùng: `%LOCALAPPDATA%/CodeReader/captures`. Chức năng chụp thật cần phiên desktop Windows đang hoạt động; khi hệ điều hành không cho chụp, giao diện hiển thị lỗi và trở lại cửa sổ bình thường. Kiểm thử tự động của project dùng ảnh màn hình mô phỏng để kiểm tra luồng xử lý.

## 7. CSV được lưu ở đâu?

Mỗi lượt đọc tạo CSV mới ở:

```text
<folder ảnh>/_CodeReader/ket_qua_YYYYMMDD_HHMMSS_microseconds.csv
```

Nếu đang đọc nhiều folder, mỗi folder có tệp riêng cho các tác vụ của lượt đó. Nếu thư mục nguồn chỉ đọc, chương trình lưu vào `%LOCALAPPDATA%/CodeReader/results` và thông báo. Dùng **Tệp → Mở thư mục kết quả** để đến vị trí thực tế.

CSV được cập nhật ở nền trong quá trình đọc và chốt lại khi hoàn thành hoặc dừng. Chức năng **Xuất CSV** cho phép lưu toàn bộ trạng thái đang hiển thị ra một tệp khác.

Các cột quan trọng:

| Cột | Ý nghĩa |
|---|---|
| file, folder | Ảnh nguồn và thư mục |
| scope | `full_image` hoặc `roi` |
| roi_id, roi | Số vùng và tọa độ x0,y0,x1,y1 |
| code_index, code_count | Vị trí và tổng số mã đọc được trong tác vụ |
| code, symbology | Nội dung và loại mã |
| code_x0, code_y0, code_x1, code_y1 | Khung bao mã trong tọa độ pixel ảnh gốc |
| code_polygon | Bốn góc vùng mã, dạng JSON; có thể là tứ giác xoay |
| position_source | `zxing`: bộ đọc trực tiếp; `recovery_box`: khung mã của bước khôi phục; `recovery_region`: vùng ứng viên ước lượng |
| ok, status | Trạng thái xác nhận và lý do NG |
| elapsed_s | Thời gian tác vụ; không cộng lặp khi nhiều dòng cùng ảnh/ROI |
| mode, max_time_s | Cấu hình dùng để đọc |
| recovered, processing, method | Đường xử lý đã thành công |
| read_at | Thời điểm nhận kết quả |
| diagnostics, trace | Dữ liệu để tái hiện lỗi |

`code_index` và `code_count` đếm các vị trí mã trong tác vụ. Với các mã có cùng nội dung ở các vị trí khác nhau, CSV giữ từng vị trí. Tọa độ trống khi chưa xác định được vùng mã.

Nội dung trong CSV giữ dạng chuỗi. Khi nhập bằng Excel, chọn kiểu Text cho cột code để giữ số 0 đầu. Một mã có nội dung thật `NG` được phân biệt với thất bại bằng cột `ok`.

## 8. Xử lý tình huống thường gặp

- **Không tìm thấy mã:** kiểm tra loại mã, độ nét và biên ROI; thử vùng có thêm nền.
- **Hết thời gian:** tăng thời gian hoặc đọc lại bằng Chuyên sâu; xem ảnh gốc có còn thông tin không.
- **Nhiều mã trong ROI:** khoanh lại để mỗi ROI chỉ chứa một mã.
- **Đổi ROI mất kết quả cũ trên giao diện:** đây là cơ chế tránh dùng kết quả với tọa độ khác; các CSV đã hoàn thành vẫn được giữ.
- **Không lưu được CSV:** đóng tệp đang mở trong Excel rồi dùng Xuất CSV; xem thông báo vị trí lưu dự phòng.
- **Ảnh quá mờ/nhỏ:** xử lý ảnh không bảo đảm phục hồi được dữ liệu đã mất; ưu tiên ảnh gốc và điều kiện chụp tốt hơn.

## 9. Chạy từ mã nguồn và đóng gói lại

```powershell
.\.venv\Scripts\python.exe read_code_gui.py --open "Test QR SUB"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm CodeReader_Studio.spec
```

Kiểm tra bản portable:

```powershell
.\dist\CodeReader_Studio\CodeReader_Studio.exe --self-test "artifacts\portable_selftest.json"
```

Các số liệu hiệu năng và giới hạn của phiên bản này nằm trong báo cáo đi kèm. Không xem tỷ lệ đọc trên một bộ ảnh là bảo đảm cho mọi vật liệu và camera.
