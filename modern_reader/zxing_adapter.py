"""ZXing API adapter using supported public arguments (including zxing-cpp 2.3)."""
from __future__ import annotations

from typing import Any, Sequence
import cv2
import numpy as np
import zxingcpp

from .models import Detection
from .runtime import ACTIVE_CALL, check_budget


WEAK_FORMATS = {"ITF", "Codabar", "Code39", "Code39Std", "Code39Ext",
                "DataBar", "DataBarExp", "DataBarLtd"}


def build_formats(names: Sequence[str]):
    if any(name.upper() == "ALL" for name in names):
        if len(names) != 1:
            raise ValueError("ALL must be the only requested format")
        return zxingcpp.BarcodeFormat.AllReadable
    result = zxingcpp.BarcodeFormat.NONE
    for name in names:
        value = getattr(zxingcpp.BarcodeFormat, name, None)
        if value is None:
            raise ValueError(f"Unsupported barcode format: {name}")
        result = result | value
    return result


def read_symbols(image: np.ndarray, formats: Any, binarizer: Any, *,
                 invert: bool = False, pure: bool = False,
                 downscale: bool | None = None) -> list[Detection]:
    check_budget()
    state = ACTIVE_CALL.get()
    if state is not None:
        state.attempts += 1
    source = np.ascontiguousarray(255 - image if invert else image)
    try:
        results = zxingcpp.read_barcodes(
            source, formats=formats, binarizer=binarizer,
            try_rotate=True, try_downscale=not pure if downscale is None else downscale, is_pure=pure,
            return_errors=False,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        if state is not None:
            state.note(f"zxing:{type(exc).__name__}:{str(exc).splitlines()[0]}")
        return []
    output = []
    for result in results:
        if not getattr(result, "valid", getattr(result, "is_valid", False)) or not result.text:
            continue
        fmt = result.format.name
        text = result.text
        # UPC-A is physically identical to EAN-13 with a leading zero. Use the
        # longer EAN representation when both are enabled; UPCA-only stays 12 digits.
        if fmt == "UPCA" and str(formats | zxingcpp.BarcodeFormat.EAN13) == str(formats):
            text, fmt = "0" + text, "EAN13"
        if fmt in WEAK_FORMATS and len(result.text) < 4:
            continue
        polygon = ()
        position = getattr(result, "position", None)
        if position is not None:
            polygon = tuple(
                (float(point.x), float(point.y)) for point in
                (position.top_left, position.top_right, position.bottom_right, position.bottom_left)
            )
        output.append(Detection(text, fmt, polygon))
    return output


def decode_legacy_zxing(image: np.ndarray, formats: Any, binarizers: Sequence[Any], *,
                        pad: int = 24, try_denoise: bool = True,
                        strict_1d: bool = False):
    """Adapter for the retained recovery engine; no unsupported keyword arguments."""
    source_shape = image.shape[:2]
    def legacy_hits(hits, engine):
        return [(hit.text, hit.symbology, {'engine': engine, 'decoder_shape': source_shape,
                  'decoder_polygon': tuple((x - pad, y - pad) for x, y in hit.polygon)}) for hit in hits]
    if pad:
        value = int(np.median(np.concatenate((image[0].ravel(), image[-1].ravel()))))
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                   value=(value,) * 3 if image.ndim == 3 else value)
    for binarizer in binarizers:
        hits = read_symbols(image, formats, binarizer)
        state = ACTIVE_CALL.get()
        # Recovery receives arbitrary color projections and morphology, without a
        # mapping to raw evidence. Weak 1D symbols are accepted only by the new raw
        # image path, never from these aggressive transformations.
        if strict_1d or state is not None:
            if state is not None:
                rejected = sum(hit.symbology in WEAK_FORMATS for hit in hits)
                if rejected:
                    state.metrics["weak_candidates_rejected"] = state.metrics.get("weak_candidates_rejected", 0) + rejected
            hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS]
        elif any(hit.symbology in WEAK_FORMATS for hit in hits):
            blurred = cv2.GaussianBlur(image, (3, 3), 0)
            confirmed = {hit.text for hit in read_symbols(blurred, formats, zxingcpp.Binarizer.GlobalHistogram)}
            hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS or hit.text in confirmed]
        if hits:
            texts = {hit.text for hit in hits}
            return legacy_hits(hits, 'zxing_compatible'), len(texts) > 1
    # Polarity is handled explicitly instead of depending on a version-specific option.
    if try_denoise:
        for binarizer in binarizers[:1]:
            hits = read_symbols(image, formats, binarizer, invert=True)
            if strict_1d or ACTIVE_CALL.get() is not None:
                hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS]
            elif any(hit.symbology in WEAK_FORMATS for hit in hits):
                confirmed = {hit.text for hit in read_symbols(cv2.GaussianBlur(image, (3, 3), 0),
                                                              formats, zxingcpp.Binarizer.GlobalHistogram, invert=True)}
                hits = [hit for hit in hits if hit.symbology not in WEAK_FORMATS or hit.text in confirmed]
            if hits:
                return legacy_hits(hits, 'zxing_compatible_inverted'), len({h.text for h in hits}) > 1
    return [], False
