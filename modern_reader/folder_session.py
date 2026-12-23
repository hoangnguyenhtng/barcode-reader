"""Folder ROI templates, per-image edits, and durable automatic CSV reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import zlib


OUTPUT_DIRECTORY = "_CodeReader"


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=".codereader-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _bounds(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(type(v) is not int for v in value):
        raise ValueError("ROI phải có bốn tọa độ nguyên")
    x0, y0, x1, y1 = value
    if min(value) < 0 or max(value) > 10_000_000 or x1-x0 < 8 or y1-y0 < 8:
        raise ValueError("Tọa độ ROI không hợp lệ")
    return tuple(value)


@dataclass
class FolderRois:
    folder: Path
    templates: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    overrides: dict[str, dict[int, tuple[int, int, int, int]]] = field(default_factory=dict)
    next_number: int = 1

    @property
    def path(self):
        return self.folder / OUTPUT_DIRECTORY / "roi.json"

    @classmethod
    def load(cls, folder):
        book = cls(Path(folder).resolve())
        if not book.path.is_file():
            return book
        data = json.loads(book.path.read_text(encoding="utf-8"))
        if not isinstance(data,dict) or data.get("version") != 1 or not isinstance(data.get("templates"), dict):
            raise ValueError(f"Tệp ROI không đúng định dạng: {book.path}")
        if len(data["templates"]) > 256:
            raise ValueError("Tệp có quá nhiều ROI")
        for number, bounds in data["templates"].items():
            number = int(number)
            if number < 1:
                raise ValueError("Số ROI không hợp lệ")
            book.templates[number] = _bounds(bounds)
        overrides=data.get("overrides",{})
        if not isinstance(overrides,dict):
            raise ValueError("Danh sách chỉnh sửa ROI không hợp lệ")
        for filename, edits in overrides.items():
            if not isinstance(filename, str) or Path(filename).name != filename or not isinstance(edits,dict):
                raise ValueError("Tên ảnh trong tệp ROI không hợp lệ")
            book.overrides[filename] = {int(number): _bounds(bounds) for number,bounds in edits.items()
                                        if int(number) in book.templates}
        book.next_number = max(int(data.get("next_number", 1)), max(book.templates, default=0)+1)
        return book

    def save(self):
        atomic_text(self.path, json.dumps({"version": 1, "next_number": self.next_number,
                                          "templates": self.templates, "overrides": self.overrides},
                                         ensure_ascii=False, indent=2))

    def add(self, bounds):
        number = self.next_number
        self.next_number += 1
        self.templates[number] = _bounds(bounds)
        return number

    def edit(self, filename, number, bounds):
        if number not in self.templates:
            raise ValueError("ROI không còn tồn tại")
        self.overrides.setdefault(filename, {})[number] = _bounds(bounds)

    def apply_to_folder(self, number, bounds):
        if number not in self.templates:
            raise ValueError("ROI không còn tồn tại")
        self.templates[number] = _bounds(bounds)
        for edits in self.overrides.values():
            edits.pop(number, None)

    def remove(self, number):
        self.templates.pop(number, None)
        for edits in self.overrides.values():
            edits.pop(number, None)

    def reset(self):
        self.templates.clear()
        self.overrides.clear()

    def resolve(self, filename):
        edits = self.overrides.get(filename, {})
        return [(number, edits.get(number, bounds)) for number,bounds in sorted(self.templates.items())]


def application_data():
    root = Path(os.environ.get("LOCALAPPDATA", Path.home()/".local"/"share")) / "CodeReader"
    root.mkdir(parents=True, exist_ok=True)
    return root


def result_paths(folders):
    """Allocate a new report per source folder; never overwrite a previous run."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output, fallbacks = {}, []
    for folder in sorted(set(map(Path, folders))):
        directory = folder / OUTPUT_DIRECTORY
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass
        except OSError:
            fingerprint = f"{zlib.crc32(str(folder).encode('utf-8')):08x}"
            directory = application_data()/"results"/f"{folder.name}_{fingerprint}"
            directory.mkdir(parents=True, exist_ok=True)
            fallbacks.append(str(folder))
        output[folder] = directory/f"ket_qua_{stamp}.csv"
    return output, fallbacks
