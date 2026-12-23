"""Coordinates and spatial deduplication shared by the reader, viewer and CSV."""
from __future__ import annotations

import math
import numpy as np

from .models import Detection


def bounds(polygon):
    if not polygon:
        return None
    xs, ys = zip(*polygon)
    return min(xs), min(ys), max(xs), max(ys)


def deduplicate_detections(detections):
    """Merge repeated reads of one position; retain identical codes elsewhere."""
    output = []
    for hit in detections:
        box = bounds(hit.polygon)
        duplicate = None
        for index, previous in enumerate(output):
            if (hit.text, hit.symbology) != (previous.text, previous.symbology):
                continue
            other = bounds(previous.polygon)
            if box is None or other is None:
                duplicate = index
                break
            overlap = max(0, min(box[2], other[2]) - max(box[0], other[0])) * max(
                0, min(box[3], other[3]) - max(box[1], other[1]))
            minimum_area = min((box[2] - box[0]) * (box[3] - box[1]),
                               (other[2] - other[0]) * (other[3] - other[1]))
            if minimum_area > 0 and overlap / minimum_area >= .65:
                duplicate = index
                break
        if duplicate is None:
            output.append(hit)
        elif (not output[duplicate].polygon and hit.polygon) or (
                output[duplicate].source == 'recovery_region' and hit.source != 'recovery_region'):
            output[duplicate] = hit
    return output


def view_origin(view, parent):
    """Locate a NumPy crop using strides, including flipped/noncontiguous input.

    Return None for an unrelated/resampled array; never invent a crop offset.
    """
    if parent is None or view.ndim != parent.ndim or view.strides != parent.strides:
        return None
    if not np.shares_memory(view, parent):
        return None
    row, column = parent.strides[:2]
    if not row or not column:
        return None
    delta = view.__array_interface__['data'][0] - parent.__array_interface__['data'][0]
    outer, inner = (row, column) if abs(row) >= abs(column) else (column, row)
    first = delta // outer
    for candidate in (first, first - 1, first + 1):
        remainder = delta - candidate * outer
        if remainder % inner:
            continue
        second = remainder // inner
        y, x = (candidate, second) if abs(row) >= abs(column) else (second, candidate)
        if 0 <= y <= parent.shape[0] - view.shape[0] and 0 <= x <= parent.shape[1] - view.shape[1]:
            return int(x), int(y)
    return None


def screen_polygon(screen, parent):
    """Map the fitted symbol box through padding, aspect change and crop offset."""
    original, prepared = screen['orig_roi_bgr'], screen['view_bgr']
    origin = view_origin(original, parent)
    if origin is None:
        return ()
    box = screen['box']
    half_w, half_h = box['sw'] / 2, box['sh'] / 2
    angle = math.radians(box['ang'])
    cosine, sine = math.cos(angle), math.sin(angle)
    left, top, _, _ = screen['pad_ltrb']
    sx, sy = original.shape[1] / prepared.shape[1], original.shape[0] / prepared.shape[0]
    height, width = parent.shape[:2]
    points = []
    for x, y in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)):
        px = (box['cx'] + x * cosine - y * sine - left) * sx + origin[0]
        py = (box['cy'] + x * sine + y * cosine - top) * sy + origin[1]
        points.append((float(np.clip(px, 0, width)), float(np.clip(py, 0, height))))
    return tuple(points)


def install_recovery_localization(engine):
    """Attach geometry to the isolated engine without additional decoding work."""
    from .runtime import ACTIVE_CALL

    run_grid = engine._run_level8_9_on_screened

    def located_grid(screen, *args, **kwargs):
        result = run_grid(screen, *args, **kwargs)
        state = ACTIVE_CALL.get()
        if result is not None and result.ok and state is not None:
            polygon = screen_polygon(screen, state.image)
            if polygon:
                result.extra.update(polygon=polygon, position_source='recovery_box')
        return result

    engine._run_level8_9_on_screened = located_grid

    run_roi = engine._try_roi_levels_4_to_7

    def located_roi(image, *args, **kwargs):
        result, conflict = run_roi(image, *args, **kwargs)
        state = ACTIVE_CALL.get()
        if result is not None and result.ok and state is not None:
            origin = view_origin(image, state.image)
            if origin is not None:
                x, y = origin
                height, width = image.shape[:2]
                result.extra.update(polygon=((x, y), (x + width, y),
                                             (x + width, y + height), (x, y + height)),
                                    position_source='recovery_region')
        return result, conflict

    engine._try_roi_levels_4_to_7 = located_roi

    run = engine.read_code_detailed

    def located_read(image, *args, **kwargs):
        result = run(image, *args, **kwargs)
        state = ACTIVE_CALL.get()
        if not result.ok or state is None or result.extra.get('polygon'):
            return result
        # Early legacy passes use only channel changes and independent x/y
        # resampling. The adapter retains native corners in that prepared image.
        polygon, shape = result.extra.get('decoder_polygon'), result.extra.get('decoder_shape')
        if not polygon or not shape:
            return result
        x0, y0, x1, y1 = 0, 0, image.shape[1], image.shape[0]
        import re
        match = next((re.match(r'L[12]_roi(\d+):', line) for line in result.trace
                      if re.match(r'L[12]_roi(\d+):', line)), None)
        if match is not None:
            pads = state.pads or []
            index = int(match[1])
            if index >= len(pads):
                return result
            x0, y0, x1, y1 = pads[index]['core_bbox']
        sx, sy = (x1 - x0) / shape[1], (y1 - y0) / shape[0]
        result.extra.update(polygon=tuple((x0 + x * sx, y0 + y * sy) for x, y in polygon),
                            position_source='zxing')
        return result

    engine.read_code_detailed = located_read
