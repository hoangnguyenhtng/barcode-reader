"""Summarize native rechecks, keeping original and proposed ROI scopes separate."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT/'artifacts/ng_recheck'
    before = json.loads((folder/'baseline.json').read_text(encoding='utf-8'))
    after = json.loads((folder/'after_final.json').read_text(encoding='utf-8'))
    proposals = json.loads((folder/'roi_proposals_after.json').read_text(encoding='utf-8'))
    by_name = {Path(row['file']).name: row for row in proposals}
    output = []
    for row in after['rows']:
        name = Path(row['file']).name
        proposal = by_name.get(name)
        if row['ok']:
            final, status = row, 'decoded_same_roi'
            reason = 'Mã có trong ROI; cần thêm xử lý nhiễu/tỷ lệ hoặc kênh màu.'
            action = 'Giữ nguyên ROI, chạy lại bằng mã nguồn đã sửa.'
        elif proposal is not None and proposal['ok']:
            final, status = proposal, 'decoded_adjusted_roi'
            reason = 'ROI gốc nằm ngoài vị trí mã kim loại trên ảnh này.'
            action = 'Chỉnh ROI riêng ảnh này theo tọa độ đề xuất; giữ mẫu ROI thư mục hiện tại.'
        else:
            final, status = row, 'still_ng'
            reason = 'Mã có trong ROI nhưng tương phản yếu, vân kim loại mạnh; các lượt thử chưa giải mã được.'
            action = 'Thử ảnh chụp với ánh sáng tán xạ/góc chiếu khác; phần mềm cần thêm khôi phục lưới chữ nhật.'
        output.append(dict(file=str(ROOT/'Test QR SUB'/name),original_roi=','.join(map(str,row['roi'])),
                           same_roi_ok=row['ok'],same_roi_code=row['code'],same_roi_status=row['status'],
                           result=status,roi_to_use=','.join(map(str,final['roi'])),
                           decoded_code=final['code'] if final['ok'] else 'NG',
                           elapsed_s=round(final['elapsed_s'],6),method=final['method'],
                           reason=reason,recommended_action=action,
                           polygon=final.get('detections',[])[0]['polygon'] if final.get('detections') else []))
    csv_path = ROOT/'Test QR SUB/kiem_tra_lai_NG_20261223.csv'
    with csv_path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(output[0]));writer.writeheader()
        for row in output:
            writer.writerow({**row,'polygon':json.dumps(row['polygon'])})
    counts = {name:sum(row['result']==name for row in output) for name in
              ('decoded_same_roi','decoded_adjusted_roi','still_ng')}
    report = dict(source_counts=after['source_counts'],rechecked_original=before['selected'],
                  old_reader_decoded=before['decoded'],results=counts,rows=output,
                  note='Native validity is not a comparison against an independent payload reference. '
                       'No pending row was treated as a failed read; user CSV and saved ROIs are unchanged.')
    (folder/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines = [
        '# Kiểm tra lại các dòng NG trong ket_qua_giao_dien.csv', '',
        'CSV có 54 dòng: **8 OK, 9 NG, 37 chưa chạy (pending)**. Chỉ 9 dòng NG được đưa vào lượt kiểm tra này.', '',
        'Bản trước khi sửa đọc lại 0/9 tại ROI gốc. Sau sửa mã nguồn: **5/9 đọc được tại ROI gốc**. '
        '**2 ảnh có ROI lệch; cả 2 đọc được khi dùng ROI đề xuất**. Còn **2 ảnh chưa đọc được**. '
        'Như vậy 7/9 trường hợp có kết quả đọc sau khi kết hợp sửa thuật toán và chỉnh ROI riêng ảnh.', '',
        'Kết quả là native ZXing hợp lệ từ pixel của từng ảnh. Chưa có bộ nhãn độc lập để tính tỷ lệ chính xác. '
        'CSV gốc và roi.json của người dùng được giữ nguyên.', '',
        '| Ảnh | Kết quả | ROI sử dụng | Mã đọc được |', '|---|---|---|---|',
    ]
    labels={'decoded_same_roi':'Đọc được, giữ ROI','decoded_adjusted_roi':'Đọc được, chỉnh ROI riêng','still_ng':'Vẫn NG'}
    for row in output:
        name=Path(row['file']).name
        lines.append(f"| [{name}]({name}) | {labels[row['result']]} | `{row['roi_to_use']}` | `{row['decoded_code']}` |")
    lines += [
        '', '## Chạy mã nguồn để test', '',
        'Mở `Mo_Test_QR_SUB_Python.cmd` trong thư mục project, hoặc chạy từ PowerShell tại `E:\\Project\\BarcodeReader`:', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe read_code_gui.py --open "Test QR SUB"', '```', '',
        '5 ảnh đọc được tại ROI gốc dùng nguyên `(1194,1667,1474,2087)`. '
        'Với 2 ảnh có ROI lệch, kéo/chỉnh khung riêng cho từng ảnh theo bảng; giữ mẫu thư mục cho các ảnh còn lại. '
        'Các thay đổi lần này chỉ nằm trong mã nguồn, chưa build lại EXE.', '',
        'Có thể thử chính xác tọa độ của 2 ảnh bị lệch bằng CLI:', '',
        '```powershell',
        '.\\.venv\\Scripts\\python.exe read_code_modern.py "Test QR SUB/Image_20261222095550731.jpg" --mode maximum --roi 960 2340 1260 2800',
        '.\\.venv\\Scripts\\python.exe read_code_modern.py "Test QR SUB/Image_20261222101447339.jpg" --mode maximum --roi 1980 1690 2260 2150',
        '```', '',
        '## Hai ảnh vẫn NG', '',
        '- `Image_20261222095511003.jpg`', '- `Image_20261222095515147.jpg`', '',
        'Cả hai chứa mã trong ROI gốc. Đã thử CLAHE, chuẩn hóa, lọc Gaussian/median, trừ nền, kênh màu, '
        'đảo cực tính, nhiều tỷ lệ và vùng cắt sát hơn; chưa nhận được kết quả native hợp lệ. '
        'Không điền mã theo ảnh lân cận và chưa kết luận ảnh không thể phục hồi.', '',
        'Hướng xử lý ảnh: thử chiếu sáng tán xạ hoặc thay góc chiếu để giảm vân/phản xạ, giữ vùng mã nét và lưu ảnh gốc. '
        'Hướng phần mềm tiếp theo: định vị và khôi phục lưới Data Matrix chữ nhật. '
        'Kết quả native của nhóm đã đọc có lưới 12 × 26 module, trong khi nhánh khôi phục lưới hiện có chủ yếu xử lý mã vuông. '
        'Ưu tiên hai việc này trước khi chỉ tăng thêm timeout.', '',
        '## Mã nguồn đã sửa', '',
        '- Bổ sung thu nhỏ 0,5× và giữ cả tỷ lệ nguyên gốc cho mã dạng dài.',
        '- Thêm median, chuẩn hóa kênh đỏ/xanh và lọc vân theo trục.',
        '- Hiệu chỉnh góc carrier từ contour, đọc kênh màu, rồi ánh xạ bốn góc mã về ảnh gốc.',
        '- Giữ phạm vi ROI: không tự mở rộng hoặc tìm sang vùng khác khi đọc một ROI.', '',
        '59 kiểm thử đã qua, gồm các ảnh hồi quy mới và tọa độ sau chỉnh góc. '
        'Các ảnh dễ vẫn trả sớm ở bước đọc trực tiếp; các bước bổ sung chịu ngân sách thời gian hiện có.', '',
        '[CSV kết quả](kiem_tra_lai_NG_20261223.csv) · '
        '[Ảnh cắt theo ROI gốc](../artifacts/ng_recheck/contact_sheet.png) · '
        '[Báo cáo JSON](../artifacts/ng_recheck/review.json)',
    ]
    guide = ROOT/'Test QR SUB/huong_xu_ly_NG_20261223.md'
    guide.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(counts=counts,csv=str(csv_path),guide=str(guide)),ensure_ascii=True))


if __name__=='__main__':main()
