"""Collect the application and dependency notices in a portable ZIP."""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / 'dist' / 'CodeReader_Studio'
RUNTIME = ('numpy', 'scipy', 'opencv-python', 'Pillow', 'zxing-cpp')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--program-dir', type=Path, default=PACK,
                        help='Built portable folder, including an alternate release directory')
    args = parser.parse_args()
    pack = args.program_dir.resolve()
    executable = pack / 'CodeReader_Studio.exe'
    if not executable.is_file():
        raise SystemExit('Build CodeReader_Studio.spec before packaging.')
    (pack / 'README.md').write_text(
        '# CodeReader Studio — bản portable\n\n'
        'Mở **CodeReader_Studio.exe** trong thư mục này. Giữ nguyên thư mục **_internal** bên cạnh EXE. '
        'Không cần cài Python.\n\n'
        '- Mở thư mục ảnh, bấm Đọc tất cả. Chưa có ROI thì đọc toàn ảnh.\n'
        '- Vẽ ROI để giới hạn vùng đọc; mẫu ROI dùng chung theo thư mục.\n'
        '- Mở thư mục mới thay toàn bộ danh sách ảnh cũ; Thêm ảnh giữ các ảnh đang có.\n'
        '- Chỉnh ROI bằng 8 điểm hoặc kéo cạnh; dùng nút áp dụng nếu muốn cập nhật cả thư mục.\n'
        '- CSV tự lưu trong thư mục ảnh: `_CodeReader/ket_qua_*.csv`.\n'
        '- Nút Chụp màn hình hỗ trợ đọc mã trên desktop đang hoạt động.\n'
        '- F11 phóng khung ảnh; cuộn chuột để zoom tại con trỏ.\n'
        '- Chuột phải / Space + kéo: di chuyển ảnh. Esc: hủy chỉnh ROI.\n'
        '- Chọn ROI rồi dùng phím mũi tên để dịch 1 px, Shift + mũi tên để dịch 10 px.\n\n'
        '`build_info.json` ghi môi trường và mã kiểm tra EXE. '
        '`licenses` chứa thông báo giấy phép phụ thuộc.\n',
        encoding='utf-8')
    notices = pack / 'licenses'
    notices.mkdir(exist_ok=True)
    shutil.copytree(ROOT / 'tools' / 'vendor', notices / 'upstream', dirs_exist_ok=True)
    for name in (*RUNTIME, 'pyinstaller'):
        distribution = metadata.distribution(name)
        for entry in distribution.files or ():
            # Preserve vendor notices nested inside the installed distribution.
            if any(token in entry.name.lower() for token in ('license', 'copying', 'notice')):
                original = Path(distribution.locate_file(entry))
                if original.is_file():
                    destination = notices / name / str(entry).replace('../', '')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, destination)
    for name in ('LICENSE.txt', 'LICENSE'):
        source = Path(sys.base_prefix) / name
        if source.is_file():
            shutil.copyfile(source, notices / 'Python-LICENSE.txt')
            break
    # Tcl/Tk license files are normally collected by the PyInstaller Tk hook.
    for source in (pack / '_internal').rglob('license*'):
        if source.is_file() and ('tcl' in str(source).lower() or 'tk' in str(source).lower()):
            destination = notices / 'Tcl-Tk' / source.relative_to(pack / '_internal')
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    with executable.open('rb') as stream:
        executable_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = {
        'application': 'CodeReader Studio',
        'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'dependencies': {name: metadata.version(name) for name in RUNTIME},
        'exe_sha256': executable_digest,
        'instructions': 'Keep CodeReader_Studio.exe beside _internal. Read README.md for usage.',
    }
    (pack / 'build_info.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    archive = ROOT / 'CodeReader_Studio_Portable.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as stream:
        for path in sorted(pack.rglob('*')):
            if path.is_file():
                stream.write(path, Path('CodeReader_Studio') / path.relative_to(pack))
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n', encoding='ascii')
    print(json.dumps({'archive': str(archive), 'size_mb': round(archive.stat().st_size/1024**2, 1),
                      'sha256': digest, 'files': sum(path.is_file() for path in pack.rglob('*'))}))


if __name__ == '__main__':
    main()
