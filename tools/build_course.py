"""Build the Vietnamese course: original figures, PDF handouts, PPTX and offline slides."""
from __future__ import annotations

import html
from io import BytesIO
import json
from pathlib import Path
import re
import textwrap

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
ASSETS=DOCS/'assets'


def figures():
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    import numpy as np
    import zxingcpp
    ASSETS.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(12,4));ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off')
    labels=['Ảnh / màn hình','Toàn ảnh / ROI','Đọc preview','Xử lý nhẹ','Khôi phục sâu','Kiểm chứng + CSV']
    coords=[(.3,2.4),(4.3,2.4),(8.3,2.4),(8.3,.4),(4.3,.4),(.3,.4)]
    for i,((x,y),label) in enumerate(zip(coords,labels)):
        ax.add_patch(FancyBboxPatch((x,y),3.3,1.1,boxstyle='round,pad=.12',facecolor='#e4eefc',edgecolor='#3667aa'))
        ax.text(x+1.65,y+.55,label,ha='center',va='center',fontweight='bold')
        if i:
            px,py=coords[i-1]
            ax.annotate('',xy=(x+1.65,y+.55),xytext=(px+1.65,py+.55),arrowprops={'arrowstyle':'->','color':'#526681','lw':1.4},zorder=0)
    ax.text(6,3.85,'Thử nhẹ trước; chỉ tăng xử lý khi chưa đọc được',ha='center',fontweight='bold')
    fig.savefig(ASSETS/'pipeline.png',dpi=180,bbox_inches='tight');fig.savefig(ASSETS/'pipeline.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    for ax,fmt,text in zip(axes,['QRCode','DataMatrix'],['QR-000123','DM001']):
        barcode=zxingcpp.create_barcode(text,getattr(zxingcpp.BarcodeFormat,fmt))
        image=np.asarray(zxingcpp.write_barcode_to_image(barcode),np.uint8)
        ax.imshow(image,cmap='gray',interpolation='nearest');ax.set_title(fmt);ax.axis('off')
    fig.suptitle('Ví dụ tạo mới cho bài giảng, không phải ảnh khôi phục')
    fig.subplots_adjust(top=.80)
    fig.savefig(ASSETS/'symbologies.png',dpi=180,bbox_inches='tight');plt.close(fig)
    barcode=zxingcpp.create_barcode('COURSE-000123',zxingcpp.BarcodeFormat.QRCode)
    clean=np.asarray(zxingcpp.write_barcode_to_image(barcode),np.uint8)
    clean=cv2.resize(clean,(300,300),interpolation=cv2.INTER_NEAREST)
    yy,xx=np.indices(clean.shape);rng=np.random.default_rng(42)
    noisy=np.clip(clean*.65+35+55*xx/300+rng.normal(0,9,clean.shape),0,255).astype(np.uint8)
    smooth=cv2.GaussianBlur(noisy,(3,3),.6)
    clahe=cv2.createCLAHE(2,(8,8)).apply(smooth)
    adaptive=cv2.adaptiveThreshold(clahe,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,35,3)
    closed=cv2.morphologyEx(adaptive,cv2.MORPH_CLOSE,np.ones((2,2),np.uint8))
    fig,axes=plt.subplots(2,3,figsize=(9,6))
    for ax,title,im in zip(axes.flat,['Mã sạch','Nền không đều + nhiễu','Lọc nhẹ','CLAHE','Ngưỡng thích nghi','Close (cần kiểm tra)'],[clean,noisy,smooth,clahe,adaptive,closed]):
        ax.imshow(im,cmap='gray',vmin=0,vmax=255);ax.set_title(title);ax.axis('off')
    fig.tight_layout();fig.savefig(ASSETS/'processing_examples.png',dpi=170,bbox_inches='tight');plt.close(fig)
    image=cv2.imread(str(ROOT/'Image/FAIL_2026_09_03_10_40_11.png'))
    if image is not None:
        crop=image[1240:2000,3060:3500]
        geometry=cv2.resize(crop,None,fx=1,fy=.5,interpolation=cv2.INTER_AREA)
        channel=geometry[...,1].astype(np.float32)-geometry[...,0]
        channel=cv2.GaussianBlur(channel,(5,5),0)
        enhanced=cv2.normalize(channel,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
        fig,axes=plt.subplots(1,3,figsize=(9,4.7))
        for ax,title,im in zip(axes,['ROI ảnh gốc','Hiệu chỉnh tỷ lệ dọc','Kênh G-B, minh họa'],[crop,geometry,enhanced]):
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB) if im.ndim==3 else im,cmap='gray');ax.set_title(title);ax.axis('off')
        fig.tight_layout();fig.savefig(ASSETS/'real_case.png',dpi=180,bbox_inches='tight');plt.close(fig)


def performance():
    import matplotlib.pyplot as plt
    import numpy as np
    before=json.loads((ROOT/'artifacts/complete_before.json').read_text())['runs']['modern']['summary']
    after=json.loads((ROOT/'artifacts/complete_after.json').read_text())['runs']['modern']['summary']
    preview=json.loads((ROOT/'artifacts/preview_performance.json').read_text())
    lines=['# Báo cáo kiểm thử và hiệu năng','','## Điều kiện đo',
           'Windows 64-bit, Python 3.11.9; NumPy 2.0.2, OpenCV 4.12.0, SciPy 1.13.1, ZXing-C++ 2.3.0.',
           'Hai worker, chế độ maximum, ngân sách 40 giây. Thời gian giải mã trong benchmark không gồm nạp file.',
           'Đây là phép đo trên máy của project, không phải cam kết chu kỳ cho phần cứng khác. Một số tác vụ build/kiểm thử có thể dùng chung tài nguyên.',
           '', '## Bộ Image có CSV tham chiếu', '',
           '| Chỉ số | Trước | Sau |','|---|---:|---:|']
    for label,key in [('Số ảnh','total'),('Khớp nhãn','correct'),('Sai nội dung','wrong'),('Trung bình (giây)','avg_s'),('Trung vị (giây)','median_s'),('p95 (giây)','p95_s'),('Thời gian toàn lượt (giây)','wall_s')]:
        fmt=lambda v:f'{v:.3f}' if isinstance(v,float) else str(v)
        lines.append(f'| {label} | {fmt(before[key])} | {fmt(after[key])} |')
    lines+=['','Độ trễ trung bình vẫn bị chi phối bởi ảnh NG dùng hết ngân sách. Không khẳng định mọi ảnh đều nhanh hơn sau thay đổi.',
            '', '## Kiểm tra đường preview trên Test QR SUB',
            'So sánh riêng việc thử preview trước định vị carrier, với các phần còn lại giữ cùng mã nguồn, cùng chế độ và chính sách trả nhiều mã.']
    for key,label in [('before','Trước'),('after','Sau')]:
        value=preview[key]
        lines.append(f"- {label}: đọc được {value['decoded']}/{preview['total']} ảnh; trung bình {value['avg_s']:.3f} s; trung vị {value['median_s']:.3f} s; p95 {value['p95_s']:.3f} s.")
    lines += [f"- Hai đường trả cùng tập nội dung ở {preview['same_payload_sets']}/{preview['total']} ảnh. Folder này chưa có nhãn để xác định độ chính xác.",
              'Khác tập nội dung cần được đối chiếu trước khi coi là cải thiện hay suy giảm; có thể do một đường đọc tìm thêm hoặc bỏ sót mã.',
              '', '## Tối ưu vận hành đã xác minh',
              '- Nhóm nhiều ROI của một ảnh: chỉ nạp ảnh một lần, kiểm tra bằng bộ đếm image_reads trong worker.',
              '- Trả sớm ở preview; thử thêm preview 1280 pixel khi bản 720 pixel làm mất module nhỏ.',
              '- Các ảnh khác nhau được xử lý song song; giới hạn luồng trong worker.',
              '- Lưu CSV trên luồng nền, thay tệp nguyên tử; không chặn canvas để ghi cả danh sách.',
              '', '## Kiểm tra tính đúng và bản portable',
              'Bộ kiểm thử bao gồm đọc toàn ảnh nhiều mã, ROI tách biệt, ROI dùng chung, kéo/đổi kích thước, lưu lại cấu hình, chụp màn hình mô phỏng, hủy worker và CSV.',
              'Bản portable có self-test kiểm tra thư viện native, worker spawn, ROI, CSV và tải bộ khôi phục. Khi chạy kèm ảnh FAIL, báo cáo chứa nội dung và phương pháp thực tế.',
              'Chụp màn hình thật cần phiên desktop hoạt động; môi trường tự động có thể không cung cấp ảnh màn hình.',
              '', '## Giới hạn',
              'Chưa bảo đảm đọc được mọi mã DPM, mọi kích thước Data Matrix, mã bị che hoặc ảnh mất dữ liệu. Ngưỡng timeout là hợp tác. Mỗi ROI có thể cần chừa nền để định vị. Không diễn giải confidence của khôi phục lưới thành xác suất mã đúng.',
              '', '## Dữ liệu gốc',
              '- artifacts/complete_before.json', '- artifacts/complete_after.json', '- artifacts/preview_performance.json',
              '- artifacts/portable_selftest_final.json', '- artifacts/blurred_roi_after.json']
    (DOCS/'BAO_CAO_HIEU_NANG.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    x=np.arange(3);width=.35
    for i,(key,source) in enumerate([('Trước',before),('Sau',after)]):
        axes[0].bar(x+(i-.5)*width,[source[k] for k in ('median_s','avg_s','p95_s')],width,label=key,color=['#7898c5','#2563eb'][i])
    axes[0].set_xticks(x,['Trung vị','Trung bình','p95']);axes[0].set_ylabel('Giây');axes[0].set_title('68 ảnh có nhãn — gồm ảnh NG');axes[0].legend()
    axes[1].bar(['Trước','Sau'],[preview['before']['avg_s'],preview['after']['avg_s']],color=['#7898c5','#2563eb'])
    axes[1].set_title('54 ảnh — thử preview trước carrier');axes[1].set_ylabel('Giây trung bình / ảnh')
    fig.tight_layout();fig.savefig(ASSETS/'performance.png',dpi=180,bbox_inches='tight');plt.close(fig)
    return before,after,preview


def inline(text):
    value=html.escape(text)
    value=re.sub(r'\[([^]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',value)
    value=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',value)
    value=re.sub(r'`([^`]+)`',r'<font face="Consolas">\1</font>',value)
    return value


def pdf_from_markdown(path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Preformatted,Table,TableStyle,Image,KeepTogether
    for name,file in [('Arial','arial.ttf'),('Arial-Bold','arialbd.ttf'),('Consolas','consola.ttf')]:
        if name not in pdfmetrics.getRegisteredFontNames():pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/file)))
    pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='VN',fontName='Arial',fontSize=10.3,leading=15,spaceAfter=6,textColor=colors.HexColor('#1c2d46')))
    styles.add(ParagraphStyle(name='VNTitle',parent=styles['VN'],fontName='Arial-Bold',fontSize=24,leading=31,spaceAfter=18,keepWithNext=True))
    styles.add(ParagraphStyle(name='VNH2',parent=styles['VN'],fontName='Arial-Bold',fontSize=16,leading=22,spaceBefore=15,spaceAfter=9,keepWithNext=True))
    styles.add(ParagraphStyle(name='VNH3',parent=styles['VN'],fontName='Arial-Bold',fontSize=12,leading=17,spaceBefore=10,keepWithNext=True))
    styles.add(ParagraphStyle(name='CodeVN',fontName='Consolas',fontSize=8,leading=11,backColor=colors.HexColor('#f0f4fa'),borderPadding=7,spaceAfter=10))
    styles.add(ParagraphStyle(name='TableVN',parent=styles['VN'],fontSize=8.3,leading=11))
    story=[];lines=path.read_text(encoding='utf-8').splitlines();i=0
    while i<len(lines):
        line=lines[i]
        if line.startswith('```'):
            code=[];i+=1
            while i<len(lines) and not lines[i].startswith('```'):
                code.extend(textwrap.wrap(lines[i],width=91,replace_whitespace=False,drop_whitespace=False) or ['']);i+=1
            story.append(Preformatted('\n'.join(code),styles['CodeVN']))
        elif line.startswith('!['):
            match=re.match(r'!\[([^]]*)\]\(([^)]+)\)',line)
            if match:
                image_path=path.parent/match[2]
                if image_path.is_file():
                    iw,ih=ImageReader(str(image_path)).getSize();scale=min(490/iw,290/ih)
                    story.extend([Image(str(image_path),width=iw*scale,height=ih*scale),Spacer(1,8)])
        elif line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                parts=[part.strip() for part in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+',part or '-') for part in parts):
                    rows.append([Paragraph(inline(part),styles['TableVN']) for part in parts])
                i+=1
            if rows:
                table=Table(rows,colWidths=[490/len(rows[0])]*len(rows[0]),repeatRows=1,hAlign='LEFT')
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dbe8f8')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOX',(0,0),(-1,-1),.4,colors.HexColor('#cbd5e1')),('INNERGRID',(0,0),(-1,-1),.3,colors.HexColor('#d7dfeb')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
                story.extend([table,Spacer(1,10)])
            continue
        elif line.startswith('# '):story.append(Paragraph(inline(line[2:]),styles['VNTitle']))
        elif line.startswith('## '):story.append(Paragraph(inline(line[3:]),styles['VNH2']))
        elif line.startswith('### '):story.append(Paragraph(inline(line[4:]),styles['VNH3']))
        elif line.strip():
            if line.startswith('- '):line='• '+line[2:]
            story.append(Paragraph(inline(line),styles['VN']))
        # Paragraph styles supply spacing; blank spacers would defeat keepWithNext.
        i+=1
    def footer(canvas,doc):
        canvas.setFont('Arial',8);canvas.setFillColor(colors.HexColor('#6b7890'))
        canvas.drawString(47,24,'CodeReader Studio • Tài liệu dự án • 23/12/2026')
        canvas.drawRightString(548,24,f'Trang {doc.page}')
    buffer=BytesIO()
    doc=SimpleDocTemplate(buffer,pagesize=(595.28,841.89),rightMargin=48,leftMargin=48,topMargin=45,bottomMargin=45,title=lines[0].lstrip('# '),author='CodeReader Studio project')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    destination=path.with_suffix('.pdf')
    try:
        destination.write_bytes(buffer.getvalue())
    except PermissionError:
        # A reader may hold the previous PDF open on Windows. Preserve that file
        # and link the freshly rendered copy from the document index instead.
        destination=path.with_name(path.stem+'_updated.pdf')
        destination.write_bytes(buffer.getvalue())
    return destination


def slide_content():
    return [
      ('Đọc QR / Data Matrix không dùng key',['Từ ảnh vật liệu đến dữ liệu được kiểm chứng','Đọc nhẹ trước, khôi phục sâu khi cần','Bài giảng gắn với chương trình và ảnh thật của project'],'pipeline.png'),
      ('Mục tiêu học tập',['Phân biệt QR và Data Matrix','Chọn xử lý theo nguyên nhân ảnh xấu','Xây dựng cascade, ROI dùng chung và CSV','Đo tốc độ cùng tỷ lệ đọc đúng'],None),
      ('QR và Data Matrix khác nhau',['Không phải mọi mã 2D đều là QR','Bộ định vị, bố trí module và thư viện hỗ trợ phải phù hợp','Các mẫu khắc trong project chủ yếu là Data Matrix'],'symbologies.png'),
      ('Không dùng key nghĩa là gì?',['Không cần key kích hoạt thư viện thương mại','Không biết trước nội dung để đoán kết quả','Giải mã ảnh khác với giải mã dữ liệu đã được mã hóa riêng','Mã nguồn dùng OpenCV và ZXing-C++'],None),
      ('Ba nhiệm vụ của bộ đọc',['Định vị: vùng nào chứa biểu tượng?','Lấy mẫu: ô nào sáng, ô nào tối?','Giải mã và kiểm chứng: dữ liệu có hợp lệ không?','Định vị sai có thể làm bộ giải mã tốt cũng thất bại'],None),
      ('Chất lượng ảnh quyết định giới hạn',['Mờ, hạt, phản xạ và méo hình là các nguyên nhân khác nhau','Ưu tiên ảnh gốc và điều kiện chụp','Phóng ảnh không tự tạo lại dữ liệu đã mất'],'real_case.png'),
      ('Pixel trên module và ROI',['Tỷ lệ quan sát xấp xỉ: pixel trên trục / số module','ROI phải bao đủ mã và một ít nền','ROI quá sát mất biên; quá rộng có thể chứa vật thể gây nhầm','Tọa độ lưu theo pixel gốc'],None),
      ('Cascade: chỉ làm việc cần thiết',['Preview → biến thể nhẹ → hình học → khôi phục','Thoát sớm khi đọc được và vượt kiểm chứng','Không chạy mọi bộ lọc trên mọi ảnh'],'pipeline.png'),
      ('Đọc trực tiếp trước',['Mã sạch có thể đọc ngay từ ảnh xám','Ảnh lớn thử preview 720 rồi 1280 pixel','Mã nhỏ cần tránh bị xóa module khi giảm tỷ lệ','Ghi method để biết đường đọc thành công'],None),
      ('Cân bằng sáng và tương phản',['Percentile: chuẩn hóa vùng cường độ quan tâm','CLAHE: tăng tương phản cục bộ','Trừ/chia nền: giảm biến thiên sáng chậm','Kiểm tra cả nhiễu sau khi tăng tương phản'],'processing_examples.png'),
      ('Lọc nhiễu có kiểm soát',['Gaussian nhẹ, median, bilateral, Non-local Means','Kernel phải phù hợp kích thước module','Giảm nhiễu và bảo toàn biên là một đánh đổi','Thử giải mã trên từng biến thể thay vì chỉ nhìn đẹp'],None),
      ('Nhị phân và morphology',['Otsu hoặc ngưỡng thích nghi theo kiểu nền','Thử cả sáng/tối nếu vật liệu đảo tương phản','Open/close có thể giúp mã in chấm','Kernel quá lớn làm dính hoặc xóa module'],'processing_examples.png'),
      ('Hiệu chỉnh hình học',['Xoay và homography xử lý các loại biến dạng khác nhau','Một số mẫu cần thay đổi tỷ lệ một trục','Không ép mọi Data Matrix thành hình vuông','Ánh xạ kết quả về ảnh gốc'],'real_case.png'),
      ('Đặc trưng màu cho DPM',['Ảnh xám có thể làm mất khác biệt vật liệu','Thử hiệu R-B, G-B, độ bão hòa và gradient','Đặc trưng Mahalanobis mô tả khác biệt màu','Không coi độ nổi bật là xác suất mã đúng'],None),
      ('Khử mờ nâng cao',['Wiener: mô hình mờ và điều chuẩn','PSF không phù hợp có thể tạo ringing','Unsharp mask khác với khử mờ có mô hình','Chỉ dùng đường nặng khi các bước nhẹ chưa đủ'],None),
      ('Khôi phục lưới',['Ước lượng số module và hướng','Tinh chỉnh vị trí lấy mẫu từ ảnh quan sát','Giải mã và kiểm tra sửa lỗi bằng bộ đọc','Phân biệt ảnh gốc với lưới được suy ra'],None),
      ('Sửa lỗi không phải đoán tùy ý',['QR có cơ chế sửa lỗi theo cấu trúc chuẩn','Khả năng sửa lỗi gắn với codeword','Không suy ra mọi phần ảnh mất đều khôi phục được','Kết quả cần có nguồn và kiểm chứng'],None),
      ('Tình huống: hai ảnh FAIL',['Hai ảnh trả cùng chuỗi GH59-16016A+E6716A1131405','ROI mờ có thể cần lưới hoặc khử mờ + lưới','Sửa lỗi định vị: ưu tiên toàn ROI người dùng','Số liệu từng ROI có trong báo cáo project'],'real_case.png'),
      ('Tình huống: QR1.PNG',['Ảnh chỉ 50 × 93 pixel','Tăng nét làm rõ cả nhiễu trên kim loại','Chưa giải mã trực tiếp được ảnh này','Chuỗi từ ảnh tương tự chỉ là ứng viên'],None),
      ('Ứng dụng: không ROI / có ROI',['Không ROI: tìm các mã đọc được trên toàn ảnh','Có ROI: đọc trong các vùng đã chọn','Một ảnh có thể có nhiều ROI độc lập','Mỗi ROI được thiết kế chứa một mã'],None),
      ('ROI dùng chung theo thư mục',['Vẽ một lần, giữ nguyên tọa độ khi chuyển ảnh','Kéo/đổi kích thước: chỉ chỉnh ảnh đang xem','Áp dụng cho thư mục: cập nhật mẫu chung','Lưu lại cấu hình để mở folder lần sau'],None),
      ('CSV theo folder',['Mỗi lượt tạo tệp kết quả mới','Một dòng cho mỗi mã đọc được','File, ROI, trạng thái, thời gian và phương pháp','Giữ kết quả dở dang khi dừng'],None),
      ('Tối ưu I/O và CPU',['Nhiều ROI của một ảnh: nạp file một lần','Các ảnh khác nhau chạy song song','Giới hạn luồng số học trong worker','Ghi CSV nền, cập nhật canvas trên UI thread'],None),
      ('Đọc báo cáo hiệu năng',['Tách nạp file, giải mã và thời gian toàn lượt','Trung vị không mô tả hết đuôi độ trễ','Tính cả ảnh NG và timeout','Không gọi tỷ lệ đọc là độ chính xác khi chưa có nhãn'],'performance.png'),
      ('Thực hành 1: luồng vận hành',['Mở folder, không ROI và đọc toàn ảnh','Tạo ROI chung rồi chuyển ảnh','Kéo ROI trên ảnh lệch, mở lại folder','Kiểm tra CSV và tọa độ đã lưu'],None),
      ('Thực hành 2: xử lý ảnh',['Tạo hai lỗi khác nhau: mờ và không đều sáng','Chọn nhóm xử lý cho từng lỗi','Ghi lại biến thể thành công và thời gian','Giải thích vì sao một bộ lọc thất bại'],None),
      ('Thực hành 3: đánh giá',['Đối chiếu nội dung với nhãn tham chiếu','Tách đúng, sai nội dung và không đọc được','Đo ở các ngân sách thời gian khác nhau','Đề xuất cấu hình cho chu kỳ máy thực tế'],None),
      ('Giới hạn cần nhớ',['Không bảo đảm đọc được mọi mã công nghiệp','Ảnh nhỏ/mất dữ liệu không được cứu chỉ bằng phóng ảnh','Timeout là hợp tác, lời gọi native có thể vượt mốc','Ưu tiên bằng chứng và khả năng tái hiện'],None),
      ('Tài liệu và mã nguồn',['DENSO WAVE: cấu trúc và sửa lỗi QR','OpenCV: ngưỡng, hình thái, hình học','ZXing-C++: bộ đọc sử dụng trong project','PDF, mã nguồn, kiểm thử và báo cáo đi kèm'],None),
    ]


def slides():
    from pptx import Presentation
    from pptx.util import Inches,Pt
    from pptx.dml.color import RGBColor
    content=slide_content();prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    pages=[]
    for number,(title,bullets,asset) in enumerate(content,1):
        slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor.from_string('101E33')
        def textbox(x,y,w,h,text,size=24,bold=False,color='E6EEF9'):
            box=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));frame=box.text_frame;frame.word_wrap=True
            for i,line in enumerate(text.split('\n')):
                paragraph=frame.paragraphs[0] if i==0 else frame.add_paragraph()
                paragraph.text=line;paragraph.font.name='Arial';paragraph.font.size=Pt(size);paragraph.font.bold=bold;paragraph.font.color.rgb=RGBColor.from_string(color);paragraph.space_after=Pt(14)
            return box
        textbox(.55,.35,12.2,1.1,title,32,True)
        width=5.3 if asset else 11.8
        textbox(.6,1.65,width,5,'\n'.join('• '+item for item in bullets),22 if asset else 26)
        if asset:
            from PIL import Image
            path=ASSETS/asset
            with Image.open(path) as image:iw,ih=image.size
            scale=min(6.5/iw,4.7/ih)
            slide.shapes.add_picture(str(path),Inches(6.25),Inches(1.7),width=Inches(iw*scale),height=Inches(ih*scale))
        textbox(.6,7.05,12,.3,f'CodeReader Studio • Bài giảng dự án • {number:02d} / {len(content):02d}',11,color='94ACC9')
        notes='Mục tiêu: '+title+'.\n\n'+'\n'.join(bullets)+'\n\nGợi ý: đối chiếu mục tương ứng trong BAI_GIANG.pdf; cho học viên kiểm tra một ảnh thực tế và giải thích đường đọc method. Không xem ảnh tăng nét hoặc confidence lưới là bảo đảm dữ liệu đúng.'
        if number in (10,11,12,13):notes+='\nTham khảo OpenCV: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html và các tài liệu morphology/geometry trong PDF.'
        if number==17:notes+='\nNguồn: https://www.qrcode.com/en/about/error_correction.html'
        slide.notes_slide.notes_text_frame.text=notes
        image_html=f'<img src="assets/{asset}" alt="{html.escape(title)}">' if asset else ''
        pages.append(f'<section class="slide"><h1>{html.escape(title)}</h1><div class="content"><ul>'+''.join(f'<li>{html.escape(item)}</li>' for item in bullets)+f'</ul>{image_html}</div><footer>CodeReader Studio · {number}/{len(content)} · ← / → hoặc Space</footer></section>')
    prs.save(DOCS/'BAI_GIANG.pptx')
    template='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bài giảng QR/Data Matrix</title><style>
    *{box-sizing:border-box}body{margin:0;background:#101e33;color:#e6eef9;font:24px Arial,sans-serif}.slide{display:none;padding:4vh 4vw;height:100vh}.slide.active{display:flex;flex-direction:column}h1{font-size:clamp(28px,3.4vw,48px);margin:0 0 4vh}.content{display:flex;gap:3vw;align-items:center;flex:1;min-height:0}.content ul{flex:1;padding-left:28px}.content li{margin:0 0 3vh;line-height:1.4}.content img{width:49%;max-height:62vh;object-fit:contain;background:white}footer{font-size:14px;color:#94acc9;margin-top:2vh}nav{position:fixed;right:18px;bottom:12px}button{font:16px Arial;padding:7px 12px;border:1px solid #6883a6;background:#203853;color:white;cursor:pointer}@media print{.slide{display:flex!important;height:190mm;page-break-after:always}nav{display:none}body{font-size:20px}h1{font-size:32px}.content img{max-height:130mm}}
    </style><body>CONTENT<nav><button onclick="go(-1)">←</button><button onclick="go(1)">→</button><button onclick="document.documentElement.requestFullscreen?.()">Toàn màn hình</button></nav><script>const pages=[...document.querySelectorAll('.slide')];let index=0;function go(delta){index=Math.max(0,Math.min(pages.length-1,index+delta));pages.forEach((p,i)=>p.classList.toggle('active',i===index));location.hash=index+1}document.addEventListener('keydown',e=>{if(['ArrowRight',' ','PageDown'].includes(e.key)){e.preventDefault();go(1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();go(-1)}});index=Math.max(0,Math.min(pages.length-1,(parseInt(location.hash.slice(1))||1)-1));go(0)</script></body></html>'''
    (DOCS/'slides.html').write_text(template.replace('CONTENT',''.join(pages)),encoding='utf-8')
    return len(content)


def index(pdf_names=None):
    names=[('Tổng quan','TONG_QUAN.pdf'),('Bài giảng đầy đủ','BAI_GIANG.pdf'),('Slide PowerPoint + ghi chú','BAI_GIANG.pptx'),('Trình chiếu offline','slides.html'),('Hướng dẫn sử dụng','HUONG_DAN_SU_DUNG.pdf'),('Báo cáo hiệu năng','BAO_CAO_HIEU_NANG.pdf'),('Nâng cấp đọc mã nhỏ trên kim loại','NANG_CAP_DPM_NHO.pdf')]
    pdf_names=pdf_names or {}
    links=''.join(f'<a href="{pdf_names.get(path,path)}">{html.escape(title)}</a>' for title,path in names)
    (DOCS/'index.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Tài liệu CodeReader Studio</title><style>body{font:18px Arial;background:#101e33;color:white;max-width:900px;margin:70px auto;padding:20px}a{display:block;background:#203853;color:#c5e1ff;padding:20px;margin:12px 0;border-radius:8px;text-decoration:none}p{color:#a7bed9}</style><h1>CodeReader Studio</h1><p>Tổng quan, bài giảng và hướng dẫn vận hành · sử dụng offline</p>'+links+'</html>',encoding='utf-8')


def main():
    figures();performance()
    outputs={}
    for filename in ('TONG_QUAN.md','BAI_GIANG.md','HUONG_DAN_SU_DUNG.md','BAO_CAO_HIEU_NANG.md','NANG_CAP_DPM_NHO.md'):
        rendered=pdf_from_markdown(DOCS/filename)
        outputs[Path(filename).with_suffix('.pdf').name]=rendered.name
    count=slides();index(outputs)
    print(json.dumps({'pdf_count':5,'slides':count,'directory':str(DOCS),'pdf_files':outputs},ensure_ascii=False))


if __name__=='__main__':main()
