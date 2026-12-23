"""Lazy, multiscale ROI cascade with a compatible, isolated recovery fallback."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator

import cv2
import numpy as np
import zxingcpp

from .compact_dpm import MAX_SIDE as COMPACT_MAX_SIDE, optical_views, read_deskewed
from .localization import deduplicate_detections
from .models import DecodeResult, Detection, ReaderConfig
from .recovery import get_engine, recover_user_roi
from .rectangular_dpm import read_rectangular_dpm
from .runtime import ACTIVE_CALL, BudgetExpired, CallState
from .zxing_adapter import WEAK_FORMATS, build_formats, read_symbols


_RECOVERY_LOCK = threading.Lock()
_LOCAL = zxingcpp.Binarizer.LocalAverage
_GLOBAL = zxingcpp.Binarizer.GlobalHistogram


def normalize_input(image: Any, color: str = "BGR") -> np.ndarray:
    """Accept OpenCV/PIL arrays, paths and encoded bytes without mutating input."""
    if image is None:
        raise ValueError("image is None")
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise ValueError(f"image file does not exist: {path}")
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cannot decode image file")
        return image
    if isinstance(image, (bytes, bytearray, memoryview)):
        image = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cannot decode image bytes")
        return image
    if not isinstance(image, np.ndarray):
        # Avoid importing Pillow for the common OpenCV path.
        from PIL import Image
        if not isinstance(image, Image.Image):
            raise ValueError("expected an ndarray, PIL image, file path or encoded bytes")
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("empty image or unsupported dimensions")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError("image must have 1, 3 or 4 channels")
    if min(image.shape[:2]) < 8:
        raise ValueError("image is too small")
    array = image
    if np.issubdtype(array.dtype, np.floating):
        finite = np.isfinite(array)
        if not finite.any():
            raise ValueError("image has no finite values")
        maximum = float(np.max(array[finite]))
        multiplier = 255.0 if maximum <= 1.05 else 1.0
        array = np.clip(np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
                        * multiplier, 0, 255).astype(np.uint8)
    elif array.dtype == np.uint16:
        array = (array >> 8).astype(np.uint8)
    elif array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    elif array.dtype != np.uint8:
        if not (np.issubdtype(array.dtype, np.integer) or array.dtype == np.bool_):
            raise ValueError("unsupported pixel type")
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2 or array.shape[2] == 1:
        return cv2.cvtColor(array if array.ndim == 2 else array[..., 0], cv2.COLOR_GRAY2BGR)
    array = array[..., :3]
    if color.upper() == "RGB":
        return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    # All operations below treat this array as read-only. Never change its flags.
    return array


def _resize(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _normalize(channel: np.ndarray, low: float = 1, high: float = 99) -> np.ndarray:
    sample = channel[::3, ::3] if min(channel.shape) >= 96 else channel
    lo, hi = np.percentile(sample, (low, high))
    return np.clip((channel.astype(np.float32) - lo) * (255.0 / max(1.0, hi - lo)),
                   0, 255).astype(np.uint8)


@contextmanager
def _timed(result: DecodeResult, name: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        result.timings_ms[name] = result.timings_ms.get(name, 0.0) + (time.perf_counter() - started) * 1000


def _translate(hits: list[Detection], source_shape, decoded_shape, origin, pad=0):
    source_h, source_w = source_shape[:2]
    decoded_h, decoded_w = decoded_shape[:2]
    sx, sy = source_w / decoded_w, source_h / decoded_h
    return [replace(hit, polygon=tuple(((x - pad) * sx + origin[0],
                                       (y - pad) * sy + origin[1]) for x, y in hit.polygon))
            for hit in hits]


class CodeReader:
    """Reusable reader. Results and RS caches belong to one call, never to a frame history.

    Numerical recovery is serialized in one process to protect its bounded caches.
    Use read_many(workers=N) for CPU parallelism across independent images.
    Time budgets are cooperative, not OS-enforced hard deadlines.
    """

    def __init__(self, config: ReaderConfig | None = None):
        self.config = config or ReaderConfig()
        self._formats = build_formats(self.config.formats)
        matrix_names = ('DataMatrix', 'QRCode', 'MicroQRCode', 'RMQRCode')
        matrix_requested = tuple(name for name in matrix_names if name in self.config.formats or
                                 any(value.upper() == 'ALL' for value in self.config.formats))
        self._matrix_formats = build_formats(matrix_requested) if matrix_requested else None
        self._pattern = re.compile(self.config.expected_pattern) if self.config.expected_pattern else None
        self._weak_only = all(name in WEAK_FORMATS for name in self.config.formats)
        self._datamatrix_requested = any(
            name == 'DataMatrix' or name.upper() == 'ALL' for name in self.config.formats)

    def read(self, image: Any, *, roi=None) -> str:
        result = self.read_detailed(image, roi=roi)
        return result.code if result.ok else "NG"

    def read_detailed(self, image: Any, *, roi=None) -> DecodeResult:
        started = time.perf_counter()
        state = CallState(started, started + float(self.config.max_time_s))
        token = ACTIVE_CALL.set(state)
        result = DecodeResult()
        try:
            with _timed(result, "input"):
                try:
                    bgr = normalize_input(image, self.config.input_color)
                    if min(bgr.shape[:2]) < 8:
                        raise ValueError("image is too small")
                    offset = (0, 0)
                    if roi is not None:
                        if len(roi) != 4 or not all(np.isfinite(v) for v in roi):
                            raise ValueError("ROI must contain four finite coordinates")
                        height, width = bgr.shape[:2]
                        x0, y0, x1, y1 = map(int, roi)
                        x0, y0 = max(0, x0), max(0, y0)
                        x1, y1 = min(width, x1), min(height, y1)
                        if x1 - x0 < 8 or y1 - y0 < 8:
                            raise ValueError("ROI is empty or too small")
                        offset = (x0, y0)
                        bgr = bgr[y0:y1, x0:x1]
                except (ValueError, OSError, TypeError, cv2.error) as exc:
                    result.status = "invalid_input"
                    result.diagnostics.append(str(exc))
                    return result
            state.image = bgr
            state.check()
            large_image = max(bgr.shape[:2]) >= 1800
            with _timed(result, "preview"):
                if large_image:
                    step = max(1, max(bgr.shape[:2]) // 720)
                    preview = _resize(np.ascontiguousarray(bgr[::step, ::step]), 720)
                else:
                    preview = _resize(bgr, self.config.preview_max_side)
                gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
                sample = preview[::max(1, preview.shape[0] // 160), ::max(1, preview.shape[1] // 160)]
                difference = np.ptp(sample.astype(np.int16), axis=2)
                is_color = float(np.mean(difference)) > 0.4
                if float(np.std(gray)) < 0.8 and not is_color:
                    result.method = "blank_image"
                    return result
                # Always try the small preview first. Clear labels must not wait
                # for industrial carrier detection or numerical recovery.
                hits = self._attempt(gray, bgr.shape, (0, 0), bins=(_LOCAL,))
                if hits:
                    return self._finish(result, hits, "preview:gray", bgr, gray, [], offset)

            if large_image and roi is None:
                with _timed(result, "preview_detail"):
                    # The 720px overview can erase small label modules. A single
                    # area-resampled 1280px pass is cheaper than carrier analysis.
                    detail = cv2.cvtColor(_resize(bgr, self.config.preview_max_side), cv2.COLOR_BGR2GRAY)
                    hits = self._attempt(detail, bgr.shape, (0, 0), bins=(_LOCAL,))
                    if hits:
                        return self._finish(result, hits, "preview:detail", bgr, detail, [], offset)

            state.check()
            # A user ROI may contain a large dot-printed symbol whose disconnected
            # dots become solid modules after area resampling. Keep every attempt
            # within the already-cropped ROI and map positions back through _finish.
            if roi is not None:
                with _timed(result, "roi_scales"):
                    for scale in (0.75, 0.50, 0.35):
                        state.check()
                        if min(gray.shape) * scale < 48:
                            continue
                        view = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        hits = self._attempt(view, bgr.shape, (0, 0), bins=(_LOCAL, _GLOBAL), invert=True)
                        if hits:
                            return self._finish(result, hits, f"user_roi:gray:s{scale}", bgr, gray, [], offset)

            fast_cap = {"fast": 0.85, "balanced": 1.25, "maximum": 1.8}[self.config.mode]
            fast_deadline = min(state.deadline, time.perf_counter() + fast_cap,
                                started + float(self.config.max_time_s) * 0.45)
            pads = []
            with _timed(result, "locate"):
                if max(bgr.shape[:2]) >= 900:
                    engine = get_engine()
                    pads = engine._fast_locate_pad_cores(bgr, is_color=is_color,
                                                         max_pads=self.config.max_candidates)
                    state.pads = pads
            # Small, stretched metal codes need different sampling from the raw
            # preview. Run a bounded optical pass before numerical recovery, on
            # the user crop or detected carrier cores only.
            if self.config.enable_recovery and self._matrix_formats is not None:
                with _timed(result, 'compact_dpm'):
                    rescue = self._compact_dpm(bgr, pads, is_color, state)
                    if rescue is not None:
                        hits, method = rescue
                        return self._finish(result, hits, method, bgr, gray, pads, offset)
            # Rectangular Data Matrix (e.g. 12x26 laser-etched on metal) is
            # invisible to the square grid-recovery engine and often to ZXing's
            # finder.  A direct border-template + soft RS stage covers it
            # before the expensive cascades below.
            rectangular_strong = False
            if self.config.enable_recovery and self._datamatrix_requested:
                with _timed(result, 'rectangular_dpm'):
                    rescue, rectangular_strong = self._rectangular_dpm(bgr, pads, state)
                    if rescue is not None:
                        hits, method = rescue
                        return self._finish(result, hits, method, bgr, gray, pads, offset)
            # Industrial carriers benefit from the proven fast ROI path. Avoid running
            # a second preprocessing cascade first; numeric kernels below are accelerated.
            if pads and self.config.enable_recovery and not self._weak_only:
                with _timed(result, "adaptive_engine"):
                    recovered = self._recover(bgr, state, result, include_fast_path=True, user_roi=roi is not None)
                    if result.status == "ambiguous":
                        return result
                    if recovered is not None:
                        hit = Detection(recovered.code, recovered.symbology,
                                        polygon=tuple(recovered.extra.get('polygon', ())),
                                        source=recovered.extra.get('position_source', 'recovery_engine'))
                        result.recovered = recovered.level >= 8
                        result.confidence = recovered.confidence if result.recovered else None
                        result.trace.extend(recovered.trace)
                        return self._finish(result, [hit], recovered.method, bgr, gray, pads, offset)
                state.check()
            if large_image and (not pads or self._weak_only):
                hits = self._attempt(gray, bgr.shape, (0, 0), bins=(_LOCAL,))
                if hits:
                    return self._finish(result, hits, "preview:gray", bgr, gray, pads, offset)
            with _timed(result, "roi_cascade"):
                for index, pad in enumerate(pads):
                    if time.perf_counter() >= fast_deadline:
                        break
                    x0, y0, x1, y1 = pad["core_bbox"]
                    crop = bgr[y0:y1, x0:x1]
                    for name, processed in self._roi_variants(crop, pad["orient"], is_color, fast_deadline):
                        if time.perf_counter() >= fast_deadline:
                            break
                        for scale in (0.72, 0.50):
                            if time.perf_counter() >= fast_deadline:
                                break
                            view = cv2.resize(processed, None, fx=scale, fy=scale,
                                              interpolation=cv2.INTER_AREA) if max(processed.shape) > 280 else processed
                            hits = self._attempt(view, crop.shape, (x0, y0),
                                                 bins=(_LOCAL, _GLOBAL), strict=name != "gray")
                            if hits:
                                return self._finish(result, hits, f"roi{index}:{name}:s{scale}",
                                                    bgr, gray, pads, offset)
            # Whole-frame photometric rescue covers labels and small non-metal images.
            with _timed(result, "photometric"):
                if time.perf_counter() < fast_deadline:
                    variants = [("percentile", _normalize(gray)),
                                ("clahe", cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray))]
                    for name, view in variants:
                        if time.perf_counter() >= fast_deadline:
                            break
                        hits = self._attempt(view, bgr.shape, (0, 0), bins=(_LOCAL, _GLOBAL), invert=True, strict=True)
                        if hits:
                            return self._finish(result, hits, f"full:{name}", bgr, gray, pads, offset)
            # Overlapping full-resolution tiles preserve tiny modules lost in a preview.
            with _timed(result, "tiles"):
                if self.config.enable_tiles and not pads and max(bgr.shape[:2]) > 1800:
                    for x0, y0, tile in self._tiles(bgr):
                        if time.perf_counter() >= fast_deadline:
                            break
                        tile_gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
                        hits = self._attempt(tile_gray, tile.shape, (x0, y0), bins=(_LOCAL,))
                        if hits:
                            return self._finish(result, hits, "tile:gray", bgr, gray, pads, offset)

            if self.config.enable_recovery:
                state.check()
                # Strong rectangular evidence that still did not verify means
                # the symbol is almost certainly rectangular; the square
                # recovery engine cannot read it, so do not burn the whole
                # balanced/fast budget there.  Maximum mode keeps the full
                # search in case a second, square code is present.
                recovery_deadline = state.deadline
                if rectangular_strong and self.config.mode != "maximum":
                    recovery_deadline = min(state.deadline, time.perf_counter() + 2.5)
                original_deadline, state.deadline = state.deadline, recovery_deadline
                try:
                    with _timed(result, "recovery"):
                        recovered = self._recover(bgr, state, result, user_roi=roi is not None)
                except BudgetExpired:
                    if time.perf_counter() >= original_deadline:
                        raise
                    recovered = None
                finally:
                    state.deadline = original_deadline
                    if result.status == "ambiguous":
                        return result
                    if recovered is not None:
                        hit = Detection(recovered.code, recovered.symbology,
                                        polygon=tuple(recovered.extra.get('polygon', ())),
                                        source=recovered.extra.get('position_source', 'recovery_engine'))
                        result.recovered = recovered.level >= 8
                        result.confidence = recovered.confidence if result.recovered else None
                        result.trace.extend(recovered.trace)
                        return self._finish(result, [hit], recovered.method, bgr, gray, pads, offset)
            if time.perf_counter() >= state.deadline:
                result.status = "timeout"
            return result
        except BudgetExpired:
            result.status = "timeout"
            return result
        except Exception as exc:
            result.status = "error"
            result.diagnostics.append(f"{type(exc).__name__}: {exc}")
            return result
        finally:
            result.elapsed_s = time.perf_counter() - started
            result.attempts = state.attempts
            result.metrics.update(state.metrics)
            result.diagnostics.extend(state.diagnostics)
            ACTIVE_CALL.reset(token)

    def _rectangular_dpm(self, bgr, pads, state):
        """Run the rectangular Data Matrix stage; return (rescue, strong)."""
        cap = {"fast": 0.85, "balanced": 2.0, "maximum": 4.5}[self.config.mode]
        remaining = state.deadline - time.perf_counter()
        if remaining <= 0.05:
            return None, False
        cap = min(cap, remaining * 0.65)
        started = time.perf_counter()
        if max(bgr.shape[:2]) <= 1100 or not pads:
            crops = [(0, 0, bgr, "full")]
        else:
            crops = []
            height, width = bgr.shape[:2]
            for index, pad in enumerate(pads):
                x0, y0, x1, y1 = pad["core_bbox"]
                margin_x, margin_y = int((x1 - x0) * 0.12), int((y1 - y0) * 0.12)
                x0, y0 = max(0, x0 - margin_x), max(0, y0 - margin_y)
                x1, y1 = min(width, x1 + margin_x), min(height, y1 + margin_y)
                crops.append((x0, y0, bgr[y0:y1, x0:x1], f"roi{index}"))
        strong = False
        for index, (x0, y0, crop, region) in enumerate(crops):
            deadline = min(state.deadline, started + cap * (index + 1) / len(crops))
            if time.perf_counter() >= deadline:
                break
            hits, method, metrics = read_rectangular_dpm(
                crop, deadline=deadline, mode=self.config.mode)
            state.metrics.update(metrics)
            if metrics.get("rectangular_evidence_x100", 0) >= 95:
                strong = True
            if hits:
                return (_translate(hits, crop.shape, crop.shape, (x0, y0)),
                        f"{method}:{region}"), strong
        return None, strong

    def _compact_dpm(self, bgr, pads, is_color, state):
        cap = {'fast': .15, 'balanced': .6, 'maximum': 1.2}[self.config.mode]
        deadline = min(state.deadline, time.perf_counter() + cap)
        if max(bgr.shape[:2]) <= COMPACT_MAX_SIDE:
            crops = [(0, 0, bgr, 'full')]
        else:
            crops = []
            for index, pad in enumerate(pads):
                x0, y0, x1, y1 = pad['core_bbox']
                if max(x1 - x0, y1 - y0) <= COMPACT_MAX_SIDE:
                    crops.append((x0, y0, bgr[y0:y1, x0:x1], f'roi{index}'))
        for x0, y0, crop, region in crops:
            oriented = read_deskewed(crop, self._matrix_formats, deadline)
            if oriented is not None:
                hits, name = oriented
                state.metrics['compact_dpm_hits'] = len(hits)
                return (_translate(hits, crop.shape, crop.shape, (x0, y0)),
                        f'compact_dpm:{region}:{name}')
            for name, view in optical_views(crop, is_color=is_color, deadline=deadline):
                state.check()
                if time.perf_counter() >= deadline:
                    return None
                # A white quiet zone is added after polarity correction. Keeping
                # the prepared resolution avoids ZXing downsampling away modules.
                padded = cv2.copyMakeBorder(view, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
                for binarizer in (_GLOBAL, _LOCAL):
                    if time.perf_counter() >= deadline:
                        break
                    hits = read_symbols(padded, self._matrix_formats, binarizer, downscale=False)
                    if hits:
                        state.metrics['compact_dpm_hits'] = len(hits)
                        return (_translate(hits, crop.shape, view.shape, (x0, y0), 24),
                                f'compact_dpm:{region}:{name}:{binarizer.name}')
        return None

    def _attempt(self, image, source_shape, origin, *, bins=(_LOCAL,), strict=False,
                 invert=False) -> list[Detection]:
        border = np.concatenate((image[0].ravel(), image[-1].ravel(),
                                 image[:, 0].ravel(), image[:, -1].ravel()))
        value = int(np.median(border))
        pad = 20
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=value)
        for binarizer in bins:
            hits = read_symbols(padded, self._formats, binarizer)
            if strict:
                hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS]
            if hits:
                if any(hit.symbology in WEAK_FORMATS for hit in hits):
                    confirmation = read_symbols(padded, self._formats, _GLOBAL if binarizer == _LOCAL else _LOCAL)
                    confirmed = {hit.text for hit in confirmation}
                    smoothed = read_symbols(cv2.GaussianBlur(padded, (3, 3), 0), self._formats, _LOCAL)
                    confirmed &= {hit.text for hit in smoothed}
                    hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS or hit.text in confirmed]
                if hits:
                    return _translate(hits, source_shape, image.shape, origin, pad)
        if invert:
            hits = read_symbols(padded, self._formats, bins[0], invert=True)
            if strict:
                hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS]
            elif any(hit.symbology in WEAK_FORMATS for hit in hits):
                confirmation = read_symbols(cv2.GaussianBlur(padded, (3, 3), 0), self._formats, _GLOBAL, invert=True)
                confirmed = {hit.text for hit in confirmation}
                hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS or hit.text in confirmed]
            return _translate(hits, source_shape, image.shape, origin, pad)
        return []

    def _roi_variants(self, crop, orientation, is_color, deadline) -> Iterator[tuple[str, np.ndarray]]:
        engine = get_engine()
        pre = _resize(crop, max(900, self.config.roi_max_side))
        height, width = pre.shape[:2]
        if orientation == "horiz":
            target = (max(1, width // 2), height)
        elif orientation == "vert":
            target = (width, max(1, height // 2))
        else:
            target = (width, height)

        def geometry(channel):
            if channel.shape[1::-1] != target:
                channel = cv2.resize(channel, target, interpolation=cv2.INTER_AREA)
            return _resize(channel, self.config.roi_max_side)

        gray = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)
        yield "gray", geometry(gray)
        if time.perf_counter() >= deadline:
            return
        yield "clip_dark", geometry(engine._clip_dark_u8(gray))
        if is_color and time.perf_counter() < deadline:
            saturation = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
            sat = geometry(_normalize(-cv2.GaussianBlur(saturation, (5, 5), 0)))
            yield "saturation_erode", cv2.erode(sat, np.ones((5, 5), np.uint8))
            yield "saturation", sat
            if time.perf_counter() >= deadline:
                return
            # Compute before the aspect change so blur and background statistics stay physical.
            _, log_mahal = engine._compute_mahalanobis_rgb(pre, blur_k=3)
            mahal = 255 - _normalize(cv2.GaussianBlur(geometry(log_mahal), (3, 3), 0), 5, 99)
            yield "mahalanobis", mahal
            _, binary = cv2.threshold(cv2.GaussianBlur(mahal, (5, 5), 0), 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            yield "mahalanobis_otsu", binary
            yield "mahalanobis_open", cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            yield "mahalanobis_close", cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if time.perf_counter() >= deadline:
                return
            blue, green, red = cv2.split(pre.astype(np.float32))
            for name, channel in (("green_blue", green - blue), ("red_blue", red - blue)):
                yield name, geometry(_normalize(-cv2.GaussianBlur(engine._detrend_plane(channel), (5, 5), 0)))
        if time.perf_counter() < deadline:
            yield "texture", geometry(255 - _normalize(engine._local_std_map(gray.astype(np.float32), 7), 5, 99))
        if orientation != "iso" and time.perf_counter() < deadline:
            yield "original_aspect", _resize(gray, self.config.roi_max_side)

    def _finish(self, result, hits, method, bgr, preview_gray, pads, offset):
        state = ACTIVE_CALL.get()
        with _timed(result, "verification"):
            if self.config.multi_code_policy in {"reject_different", "all"}:
                # A different binarizer can reveal another code hidden in the first pass.
                audit = self._attempt(preview_gray, bgr.shape, (0, 0), bins=(_GLOBAL,))
                hits.extend(audit)
                if self.config.multi_code_policy == "all" and max(bgr.shape[:2]) >= 1800:
                    # A second sampling scale can reveal another small symbol.
                    # Union both binarizers rather than stopping at the first hit.
                    detail = cv2.cvtColor(_resize(bgr, 1600), cv2.COLOR_BGR2GRAY)
                    for binarizer in (_LOCAL, _GLOBAL):
                        hits.extend(self._attempt(detail, bgr.shape, (0, 0), bins=(binarizer,)))
                for pad in pads:
                    state.check()
                    x0, y0, x1, y1 = pad["core_bbox"]
                    # A cheap audit of every carrier, including those not selected for recovery.
                    view = _resize(bgr[y0:y1, x0:x1], 620)
                    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
                    found = self._attempt(gray, (y1 - y0, x1 - x0), (x0, y0), bins=(_LOCAL,))
                    hits.extend(found)
            hits = deduplicate_detections(hits)
            result.detections = tuple(replace(hit, polygon=tuple((x + offset[0], y + offset[1])
                                                                  for x, y in hit.polygon)) for hit in hits)
            if len({hit.text for hit in hits}) > 1 and self.config.multi_code_policy == "reject_different":
                result.status, result.method = "ambiguous", "multiple_different_codes"
                return result
            first = hits[0]
            text = first.text
            if len(text) < self.config.min_length or (self.config.max_length is not None and len(text) > self.config.max_length):
                result.status, result.method = "rejected", "payload_length"
                return result
            if self._pattern is not None and self._pattern.fullmatch(text) is None:
                result.status, result.method = "rejected", "payload_pattern"
                return result
            state.check()
            if self.config.multi_code_policy == "all":
                texts = list(dict.fromkeys(hit.text for hit in hits))
                for candidate in texts:
                    if (len(candidate) < self.config.min_length or
                        (self.config.max_length is not None and len(candidate) > self.config.max_length) or
                        (self._pattern is not None and self._pattern.fullmatch(candidate) is None)):
                        result.status, result.method = "rejected", "payload_constraints"
                        return result
                text = "\n".join(texts)
            result.code, result.ok, result.status = text, True, "ok"
            result.symbology = first.symbology if len({hit.symbology for hit in hits}) == 1 else "Multiple"
            result.method = method
            return result

    def _recover(self, bgr, state, result, *, include_fast_path=False, user_roi=False):
        remaining = state.deadline - time.perf_counter()
        if remaining <= 0 or not _RECOVERY_LOCK.acquire(timeout=remaining):
            raise BudgetExpired()
        try:
            state.check()
            engine = get_engine()
            config = engine.get_mode_config(self.config.mode)
            config.formats = self.config.formats
            config.max_time_s = max(0.001, state.deadline - time.perf_counter())
            config.multi_code_policy = "first" if self.config.multi_code_policy == "all" else self.config.multi_code_policy
            config.roi_max_candidates = self.config.max_candidates
            # Front-end work has already run. Preserve most remaining time for the grid engine.
            if not include_fast_path:
                config.budget_l1_l2_ratio = 0.0
                config.budget_l4_l5_ratio = 1.0 if self.config.mode == "fast" else 0.07
                config.budget_l6_l7_ratio = 0.0 if self.config.mode == "fast" else 0.02
            config.enable_pylibdmtx = False
            config.verify_with_independent_decoder = True
            if user_roi:
                trace = []
                with _timed(result, "user_roi_recovery"):
                    recovered = recover_user_roi(engine, bgr, config, state, trace)
                if recovered is not None:
                    return recovered
                result.trace.extend(trace)
                state.check()
                config.max_time_s = max(0.001, state.deadline - time.perf_counter())
            recovered = engine.read_code_detailed(bgr, config=config)
            if recovered.ok:
                return recovered
            result.trace.extend(recovered.trace)
            for line in recovered.trace:
                if line.startswith("exception:") and not line.startswith("exception:BudgetExpired:"):
                    state.note(line)
            if recovered.method == "multi_code_rejected":
                result.status = "ambiguous"
            return None
        finally:
            _RECOVERY_LOCK.release()

    def _tiles(self, image):
        height, width = image.shape[:2]
        side, stride = 1100, 880
        xs = list(range(0, max(1, width - side + 1), stride))
        ys = list(range(0, max(1, height - side + 1), stride))
        xs.append(max(0, width - side))
        ys.append(max(0, height - side))
        # Center first; all tiles overlap, and the final row/column covers the edges.
        boxes = sorted({(x, y) for y in ys for x in xs},
                       key=lambda xy: (xy[0] + side / 2 - width / 2) ** 2 + (xy[1] + side / 2 - height / 2) ** 2)
        for x, y in boxes:
            yield x, y, image[y:y + side, x:x + side]


def read_code_detailed(image: Any, *, mode="balanced", config: ReaderConfig | None = None,
                       formats=None, max_time_s=None, roi=None, input_color="BGR", **options) -> DecodeResult:
    if config is None:
        values = dict(mode=mode, max_time_s=max_time_s, input_color=input_color, **options)
        if formats is not None:
            values["formats"] = tuple(formats)
        config = ReaderConfig(**values)
    elif formats is not None or max_time_s is not None or options:
        changes = dict(options)
        if formats is not None:
            changes["formats"] = tuple(formats)
        if max_time_s is not None:
            changes["max_time_s"] = max_time_s
        config = replace(config, **changes)
    return CodeReader(config).read_detailed(image, roi=roi)


def read_code(image: Any, **kwargs) -> str:
    result = read_code_detailed(image, **kwargs)
    return result.code if result.ok else "NG"
