"""Public configuration and results for the modern industrial barcode reader."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any


DEFAULT_FORMATS = (
    "DataMatrix", "QRCode", "MicroQRCode", "RMQRCode", "Code128", "Code39",
    "Code93", "PDF417", "EAN13", "EAN8", "UPCA", "UPCE", "ITF", "Codabar",
    "Aztec", "DataBar",
)

MODE_BUDGETS = {"fast": 1.5, "balanced": 12.0, "maximum": 40.0}


@dataclass(frozen=True, kw_only=True)
class ReaderConfig:
    mode: str = "balanced"
    formats: tuple[str, ...] = DEFAULT_FORMATS
    max_time_s: float | None = None
    input_color: str = "BGR"
    multi_code_policy: str = "reject_different"
    max_candidates: int = 4
    preview_max_side: int = 1280
    roi_max_side: int = 760
    enable_recovery: bool = True
    enable_tiles: bool = True
    expected_pattern: str | None = None
    min_length: int = 1
    max_length: int | None = None

    def __post_init__(self) -> None:
        mode = self.mode.lower().strip()
        if mode not in {"fast", "balanced", "maximum"}:
            raise ValueError("mode must be fast, balanced or maximum")
        object.__setattr__(self, "mode", mode)
        if isinstance(self.formats, str):
            raise ValueError("formats must be a sequence of format names, not a string")
        object.__setattr__(self, "formats", tuple(self.formats))
        if not self.formats:
            raise ValueError("formats cannot be empty")
        budget = MODE_BUDGETS[mode]
        if self.max_time_s is not None:
            budget = float(self.max_time_s)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("max_time_s must be finite and positive")
        object.__setattr__(self, "max_time_s", budget)
        if self.input_color.upper() not in {"BGR", "RGB"}:
            raise ValueError("input_color must be BGR or RGB")
        if self.multi_code_policy not in {"reject_different", "first", "all"}:
            raise ValueError("multi_code_policy must be reject_different, first or all")
        if not isinstance(self.max_candidates, int) or not 1 <= self.max_candidates <= 12:
            raise ValueError("max_candidates must be in [1, 12]")
        if not isinstance(self.preview_max_side, int) or not isinstance(self.roi_max_side, int):
            raise ValueError("preview/ROI dimensions must be integers")
        if self.preview_max_side < 256 or self.roi_max_side < 128:
            raise ValueError("preview/ROI dimensions are too small")
        if self.min_length < 1 or (self.max_length is not None and self.max_length < self.min_length):
            raise ValueError("invalid payload length limits")
        if self.expected_pattern is not None:
            re.compile(self.expected_pattern)


@dataclass(frozen=True)
class Detection:
    text: str
    symbology: str
    polygon: tuple[tuple[float, float], ...] = ()
    source: str = "zxing"


@dataclass
class DecodeResult:
    code: str = "NG"
    ok: bool = False
    status: str = "not_found"
    symbology: str = ""
    method: str = ""
    elapsed_s: float = 0.0
    detections: tuple[Detection, ...] = ()
    attempts: int = 0
    recovered: bool = False
    confidence: float | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    metrics: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
