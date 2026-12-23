"""Desktop data and export helpers, independent of Tk and worker processes."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Iterable

from .models import DecodeResult, Detection, MODE_BUDGETS
from .localization import bounds, deduplicate_detections
from .folder_session import OUTPUT_DIRECTORY


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MODE_LABELS = {"Tự động": "maximum", "Nhanh": "fast", "Cân bằng": "balanced", "Chuyên sâu": "maximum"}
DEFAULT_MODE_LABEL = "Tự động"
FORMAT_OPTIONS = {
    "Tự động": None,
    "Data Matrix": ("DataMatrix",),
    "QR Code": ("QRCode", "MicroQRCode", "RMQRCode"),
    "Mã vạch 1D": ("Code128", "Code39", "Code93", "EAN13", "EAN8", "UPCA", "UPCE", "ITF", "Codabar", "DataBar"),
}
STATUS_LABELS = {
    "pending": "Chưa đọc", "running": "Đang đọc", "ok": "Đọc được",
    "not_found": "Không tìm thấy mã", "invalid_input": "Ảnh không hợp lệ",
    "timeout": "Hết thời gian", "ambiguous": "Nhiều mã khác nhau",
    "rejected": "Nội dung không hợp lệ", "error": "Lỗi xử lý",
}
FORMAT_LABELS = {"DataMatrix": "Data Matrix", "QRCode": "QR Code", "MicroQRCode": "Micro QR"}


def processing_label(result: DecodeResult | None) -> str:
    if result is None or not result.ok:
        return "—"
    if result.recovered:
        return "Khử mờ + khôi phục lưới" if "deconv" in result.method else "Khôi phục lưới mã"
    if result.method.startswith('rectangular_dpm:'):
        return "Định vị viền + giải mã mềm RS"
    if result.method.startswith('compact_dpm:'):
        if ':deskew_' in result.method:
            return 'Chỉnh góc + xử lý kênh màu'
        if ':clahe' in result.method:
            return 'Tăng tương phản + chỉnh tỷ lệ ảnh'
        return "Khử nền + chỉnh tỷ lệ ảnh"
    if result.method.startswith("preview:") or result.method == "tile:gray":
        return "Đọc trực tiếp"
    return "Tiền xử lý ảnh"


@dataclass
class ImageItem:
    """One read target; rows sharing a path represent separate ROIs of that image."""
    id: str
    path: Path
    roi: tuple[int, int, int, int] | None = None
    result: DecodeResult | None = None
    running: bool = False
    roi_number: int = 0
    configuration: dict = field(default_factory=dict)
    read_at: str = ""

    @property
    def status(self) -> str:
        if self.running:
            return "running"
        return self.result.status if self.result is not None else "pending"


def discover_images(paths: Iterable[str | Path]) -> list[Path]:
    output: dict[str, Path] = {}
    for value in paths:
        path = Path(value).expanduser()
        candidates = path.rglob("*") if path.is_dir() else (path,)
        for candidate in candidates:
            if OUTPUT_DIRECTORY not in candidate.parts and candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                resolved = candidate.resolve()
                output.setdefault(os.path.normcase(str(resolved)), resolved)
    return sorted(output.values(), key=lambda path: str(path).casefold())


def image_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def matches_filter(item: ImageItem, category: str, query: str) -> bool:
    if category == "Đọc được" and (item.result is None or not item.result.ok):
        return False
    if category == "NG" and (item.result is None or item.result.ok):
        return False
    if category == "Chưa đọc" and item.result is not None:
        return False
    needle = query.strip().casefold()
    return not needle or needle in item.path.name.casefold() or (
        item.result is not None and needle in item.result.code.casefold())


def normalize_roi(start, end, image_size, *, minimum: int = 8):
    width, height = image_size
    x0, x1 = sorted((round(start[0]), round(end[0])))
    y0, y1 = sorted((round(start[1]), round(end[1])))
    x0, y0 = max(0, min(width, x0)), max(0, min(height, y0))
    x1, y1 = max(0, min(width, x1)), max(0, min(height, y1))
    if x1 - x0 < minimum or y1 - y0 < minimum:
        return None
    return x0, y0, x1, y1


def export_csv(path: str | Path, items: Iterable[ImageItem]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("file", "folder", "scope", "roi_id", "code_index", "code_count", "code", "ok", "status", "symbology", "elapsed_s", "roi", "method",
              "mode", "max_time_s", "formats", "attempts", "recovered", "processing", "read_at", "diagnostics", "trace",
              "code_x0", "code_y0", "code_x1", "code_y1", "code_polygon", "position_source")
    import tempfile
    temporary = None
    try:
        stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=destination.parent,
                                              prefix=".codereader-", suffix=".tmp", delete=False)
        temporary = Path(stream.name)
        with stream:
            _write_csv(stream, fields, items)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_csv(stream, fields, items):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for item in items:
        result = item.result
        values = [Detection(result.code, result.symbology)] if result is not None else [Detection('', '')]
        if result is not None and result.ok and result.detections:
            values = deduplicate_detections(result.detections)
        for index, hit in enumerate(values, 1):
            position = bounds(hit.polygon)
            writer.writerow({
                "file": str(item.path), "folder": str(item.path.parent),
                "scope": "roi" if item.roi is not None else "full_image",
                "code": hit.text, "symbology": hit.symbology,
                "code_index": index if result is not None and result.ok else "",
                "code_count": len(values) if result is not None and result.ok else 0,
                "roi_id": item.roi_number if item.roi is not None else "",
                "ok": result.ok if result is not None else "", "status": item.status,
                "elapsed_s": f"{result.elapsed_s:.6f}" if result is not None else "",
                "roi": ",".join(map(str, item.roi)) if item.roi else "",
                "method": result.method if result is not None else "",
                "mode": item.configuration.get("mode", ""),
                "max_time_s": item.configuration.get("max_time_s", ""),
                "formats": ",".join(item.configuration.get("formats", ())),
                "attempts": result.attempts if result is not None else "",
                "recovered": result.recovered if result is not None else "",
                "processing": processing_label(result) if result is not None else "",
                "read_at": item.read_at,
                "diagnostics": json.dumps(result.diagnostics, ensure_ascii=False) if result is not None else "",
                "trace": json.dumps(result.trace, ensure_ascii=False) if result is not None else "",
                **{key: f'{value:.3f}' if position is not None else '' for key, value in
                   zip(('code_x0', 'code_y0', 'code_x1', 'code_y1'), position or (0, 0, 0, 0))},
                'code_polygon': json.dumps(hit.polygon, ensure_ascii=False) if hit.polygon else '',
                'position_source': hit.source if hit.polygon else '',
            })
