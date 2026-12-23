"""Lazy optical variants for small, unevenly lit matrix codes on metal.

The decoder still validates the symbol. No payload guesses or frame history are
used; background subtraction and resampling use only this crop's measured pixels.
"""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Iterator

import cv2
import numpy as np

from .runtime import check_budget
from .zxing_adapter import read_symbols


MAX_SIDE = 640


def read_deskewed(bgr, formats, deadline):
    """Try a tilted carrier using its measured contour, keeping source corners.

    This only uses pixels inside the supplied crop. The returned polygons are
    mapped back through the inverse affine transform before leaving this helper.
    """
    import zxingcpp
    height, width = bgr.shape[:2]
    if min(height, width) < 160 or max(height, width) > MAX_SIDE:
        return None
    check_budget()
    if time.perf_counter() >= deadline:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    center, (rw, rh), angle = cv2.minAreaRect(contour)
    if (area < height * width * .15 or min(rw, rh) <= 0 or
            max(rw, rh) / min(rw, rh) < 1.5 or area / (rw * rh) < .5):
        return None
    long_angle = angle if rw >= rh else angle + 90
    target = 90 if height >= width else 0
    correction = (long_angle - target + 90) % 180 - 90
    if not 3 <= abs(correction) <= 25:
        return None
    transform = cv2.getRotationMatrix2D(center, correction, 1)
    inverse = cv2.invertAffineTransform(transform)
    rotated = cv2.warpAffine(bgr, transform, (width, height), borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0, 0, 0))
    for name, channel in (('blue', rotated[..., 0]), ('gray', cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)),
                           ('green', rotated[..., 1]), ('red', rotated[..., 2])):
        check_budget()
        if time.perf_counter() >= deadline:
            return None
        low, high = np.percentile(channel, (1, 99))
        normalized = np.clip((channel.astype(np.float32) - low) * 255 / max(high - low, 1e-5),
                             0, 255).astype(np.uint8)
        for sx, sy in ((.5, .375), (.5, .5), (.75, .5625), (.5, .3125)):
            if width > height:
                sx, sy = sy, sx
            view = cv2.resize(normalized, None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
            for invert in (True, False):
                padded = cv2.copyMakeBorder(255 - view if invert else view, 24, 24, 24, 24,
                                            cv2.BORDER_CONSTANT, value=255)
                for binarizer in (zxingcpp.Binarizer.GlobalHistogram, zxingcpp.Binarizer.LocalAverage):
                    if time.perf_counter() >= deadline:
                        return None
                    hits = read_symbols(padded, formats, binarizer, downscale=False)
                    if hits:
                        mapped = []
                        for hit in hits:
                            points = np.array([[(x - 24) * width / view.shape[1],
                                                (y - 24) * height / view.shape[0], 1]
                                               for x, y in hit.polygon], dtype=float)
                            original = points @ inverse.T
                            polygon = tuple((float(np.clip(x, 0, width)), float(np.clip(y, 0, height)))
                                            for x, y in original)
                            mapped.append(replace(hit, polygon=polygon))
                        return mapped, f'deskew_{name}:angle{correction:.2f}:area{sx:g}x{sy:g}:invert{invert}:{binarizer.name}'
    return None


def optical_views(bgr: np.ndarray, *, is_color: bool,
                  deadline: float) -> Iterator[tuple[str, np.ndarray]]:
    """Prioritize a short flat-field/aspect cascade; stop at the local deadline.

    Sigma is measured before enlargement. Cubic interpolation and an independent
    scale per axis restore sampling for stretched, low-resolution DPM symbols.
    Only one processed view is retained at a time.
    """
    height, width = bgr.shape[:2]
    if min(height, width) < 24 or max(height, width) > MAX_SIDE:
        return
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if min(height, width) >= 160:
        # Well-sampled engravings can contain fine metal grain. Area averaging
        # suppresses that texture; enlarging it first makes the native detector
        # lock onto scratches instead of module boundaries. Try this short pass
        # before the low-resolution enlargement cascade.
        def sampled_views(channel, label, factors):
            for sx, sy in factors:
                check_budget()
                if time.perf_counter() >= deadline:
                    return
                if width > height:
                    sx, sy = sy, sx
                reduced = cv2.resize(channel, None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
                name = f'{label}:area{sx:g}x{sy:g}'
                yield name + ':inverted', 255 - reduced
                if time.perf_counter() >= deadline:
                    return
                yield name, reduced

        # Half-size averaging suppresses fine scratches more strongly. Include
        # isotropic sampling as well: long symbols need not be forced square.
        factors = ((.75, .46875), (.5, .3125), (.5, .25), (.5, .5),
                   (.75, .375), (.75, .5625), (.75, .75), (.5, .375))
        local_contrast = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)).apply(gray)
        yield from sampled_views(local_contrast, 'gray:clahe1.5', factors)
        yield from sampled_views(cv2.medianBlur(gray, 3), 'gray:median3',
                                 ((1, .75), (.75, .75), (.5, .5), (.75, .5625)))
        if is_color and time.perf_counter() < deadline:
            # Red can separate engraving from yellow/blue grain that merges in
            # luminance. Keep every channel choice independent of the payload.
            for name, index in (('red', 2), ('green', 1)):
                if time.perf_counter() >= deadline:
                    return
                channel = bgr[..., index]
                low, high = np.percentile(channel, (1, 99))
                normalized = np.clip((channel.astype(np.float32) - low) * 255 / max(high - low, 1e-5),
                                     0, 255).astype(np.uint8)
                contrast = cv2.createCLAHE(clipLimit=3, tileGridSize=(4, 4)).apply(normalized)
                yield from sampled_views(contrast, f'{name}:clahe3',
                                         ((.5, .25), (.5, .5), (.5, .3125), (.75, .46875)))
        if time.perf_counter() < deadline:
            source = gray.astype(np.float64)
            residual = source - cv2.GaussianBlur(source, (0, 0), 5)
            low, high = np.percentile(residual, (1, 99))
            if high - low >= 1e-5:
                flat = np.clip((residual.astype(np.float32) - low) * 255 / (high - low),
                               0, 255).astype(np.uint8)
                filtered = cv2.GaussianBlur(flat, (1, 5) if height >= width else (5, 1), 0)
                yield from sampled_views(filtered, 'gray:flat5:vertical',
                                         ((.75, .5625), (.75, .75), (.5, .5), (1, .75)))
    geometries = ((3.0, 1.5), (3.0, 3.0), (1.5, 3.0),
                  (3.0, 2.25), (2.25, 3.0), (4.0, 2.0), (2.0, 4.0))
    if width > height:
        geometries = tuple((sy, sx) for sx, sy in geometries)
    channels = [('gray', gray)]
    if is_color:
        channels.extend((name, bgr[..., index]) for name, index in
                        (('red', 2), ('green', 1), ('blue', 0)))
    sigmas = tuple(dict.fromkeys((9.0, 5.0, 13.0, round(min(height, width) * .1, 1))))
    for channel_name, channel in channels:
        source = channel.astype(np.float64)
        for sigma in sigmas:
            check_budget()
            if time.perf_counter() >= deadline:
                return
            residual = source - cv2.GaussianBlur(source, (0, 0), sigma)
            low, high = np.percentile(residual, (1, 99))
            if high - low < 1e-5:
                continue
            flat = np.clip((residual.astype(np.float32) - low) * 255 / (high - low),
                           0, 255).astype(np.uint8)
            for sx, sy in geometries:
                check_budget()
                if time.perf_counter() >= deadline:
                    return
                enlarged = cv2.resize(flat, None, fx=sx, fy=sy, interpolation=cv2.INTER_CUBIC)
                name = f'{channel_name}:flat{sigma:g}:scale{sx:g}x{sy:g}'
                yield name, enlarged
                if time.perf_counter() >= deadline:
                    return
                yield name + ':inverted', 255 - enlarged
