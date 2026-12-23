"""Direct grid decoding for rectangular Data Matrix codes on metal (DPM).

ZXing is excellent once it can *find* a symbol, but on brushed / laser-etched
metal the finder stage is the weak link: polarity flips with the lighting
angle, the carrier texture looks like modules, and a rectangular symbol is
outside the square grid-recovery engine in ``read_code_final.py``.  This
module therefore does the three steps explicitly, using only pixels from the
current image (no payload history, no answer guessing):

1. Localise candidate symbols by correlating a generic Data Matrix border
   template (solid ``L`` finder + alternating timing edges + quiet ring)
   over the standard rectangular sizes, physical rotations, both polarities
   and a small set of anisotropic module pitches.
2. Refine each candidate's geometry (position, size, angle) against the
   measured border evidence and sample soft cell values (LLRs) from a
   locally-normalised ensemble of the grey / B / G / R channels.
3. Decode the sampled grid with Reed-Solomon error/erasure correction and
   accept a result only when the corrected matrix agrees with the measured
   cells, parses as valid Data Matrix data (including pad codewords) and
   re-decodes independently through ZXing from a clean rendering.

A candidate that cannot meet those checks is reported as no result, never
as a guessed payload.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import time

import cv2
import numpy as np

from .models import Detection
from .runtime import ACTIVE_CALL, check_budget


# (rows, cols) -> (data codewords, ECC codewords, horizontal data regions)
# ISO/IEC 16022 rectangular ECC 200 symbols (single RS block).
RECT_SPECS: dict[tuple[int, int], tuple[int, int, int]] = {
    (8, 18): (5, 7, 1),
    (8, 32): (10, 11, 2),
    (12, 26): (16, 14, 1),
    (12, 36): (22, 18, 2),
    (16, 36): (32, 24, 2),
    (16, 48): (49, 28, 2),
}

# Physical rotations of a canonical symbol (solid L on left + bottom).
# (transpose?, L-corner variant, np.rot90 turns back to canonical)
# variant: 0=left/bottom, 1=right/bottom, 2=right/top, 3=left/top
_ROTATIONS = ((False, 0, 0), (True, 3, 1), (False, 2, 2), (True, 1, 3))

_TEMPLATE_CACHE: dict[tuple, tuple[np.ndarray, float]] = {}
_LAYOUT_CACHE: dict[tuple[int, int], list] = {}


# --------------------------------------------------------------------------
# GF(256) Reed-Solomon (primitive polynomial 0x12D, generator 2)
# --------------------------------------------------------------------------
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x12D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_div(a: int, b: int) -> int:
    if a == 0:
        return 0
    return _GF_EXP[(_GF_LOG[a] - _GF_LOG[b]) % 255]


def _syndromes(message, nsym: int) -> list[int]:
    """Syndromes at generator roots alpha^1 .. alpha^nsym (ECC 200)."""
    out = []
    for j in range(nsym):
        value = 0
        root = _GF_EXP[j + 1]
        for word in message:
            value = _gf_mul(value, root) ^ int(word)
        out.append(value)
    return out


def _poly_mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= _gf_mul(a, b)
    return out


def _rs_correct(message, nsym: int, erase_pos=()):
    """Correct errors + erasures (2e + f <= nsym); return list or ``None``.

    Berlekamp-Massey + Chien search + Forney magnitudes, polynomials in
    ascending coefficient order, locator factors ``(1 + X_pos * x)``.
    """
    msg = [int(v) & 0xFF for v in message]
    n = len(msg)
    erased = sorted(set(int(p) for p in erase_pos))
    if len(erased) > nsym:
        return None
    synd = _syndromes(msg, nsym)
    if not any(synd):
        return msg
    erase_loc = [1]
    for pos in erased:
        erase_loc = _poly_mul(erase_loc, [1, _GF_EXP[(n - 1 - pos) % 255]])
    forney_synd = _poly_mul(synd, erase_loc)[:nsym]
    remaining = forney_synd[len(erased):]
    # Berlekamp-Massey on the Forney syndromes.
    locator, previous, degree, shift, last_disc = [1], [1], 0, 1, 1
    for index in range(len(remaining)):
        disc = remaining[index]
        for i in range(1, degree + 1):
            if i < len(locator):
                disc ^= _gf_mul(locator[i], remaining[index - i])
        if disc == 0:
            shift += 1
            continue
        saved = list(locator)
        coef = _gf_div(disc, last_disc)
        if len(locator) < len(previous) + shift:
            locator.extend([0] * (len(previous) + shift - len(locator)))
        for i in range(len(previous)):
            locator[i + shift] ^= _gf_mul(coef, previous[i])
        if 2 * degree <= index:
            degree = index + 1 - degree
            previous, last_disc, shift = saved, disc, 1
        else:
            shift += 1
    if 2 * degree + len(erased) > nsym:
        return None
    error_pos = []
    if degree:
        for pos in range(n):
            x_inv = _GF_EXP[(-(n - 1 - pos)) % 255]
            value, power = 0, 1
            for coeff in locator:
                value ^= _gf_mul(coeff, power)
                power = _gf_mul(power, x_inv)
            if value == 0:
                error_pos.append(pos)
        if len(error_pos) != degree:
            return None
    positions = sorted(set(erased) | set(error_pos))
    combined = [1]
    for pos in positions:
        combined = _poly_mul(combined, [1, _GF_EXP[(n - 1 - pos) % 255]])
    omega = _poly_mul(synd, combined)[:nsym]
    derivative = combined[1::2]  # formal derivative in characteristic 2
    corrected = list(msg)
    for pos in positions:
        x_inv = _GF_EXP[(-(n - 1 - pos)) % 255]
        numerator, power = 0, 1
        for coeff in omega:
            numerator ^= _gf_mul(coeff, power)
            power = _gf_mul(power, x_inv)
        denominator, power = 0, 1
        x_inv_sq = _gf_mul(x_inv, x_inv)
        for coeff in derivative:
            denominator ^= _gf_mul(coeff, power)
            power = _gf_mul(power, x_inv_sq)
        if denominator == 0:
            return None
        corrected[pos] ^= _gf_div(numerator, denominator)
    return corrected if not any(_syndromes(corrected, nsym)) else None


# --------------------------------------------------------------------------
# Data Matrix layout / data decoding
# --------------------------------------------------------------------------

def _utah_layout(nrow: int, ncol: int, n_cws: int):
    """ISO/IEC 16022 module placement for a mapping matrix."""
    key = (nrow, ncol)
    if key in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[key]
    array: list[list[tuple[int, int] | None]] = [[None] * ncol for _ in range(nrow)]

    def module(r, c, cw, bit):
        if r < 0:
            r += nrow
            c += 4 - ((nrow + 4) % 8)
        if c < 0:
            c += ncol
            r += 4 - ((ncol + 4) % 8)
        array[r][c] = (cw, bit)

    def utah(r, c, cw):
        module(r - 2, c - 2, cw, 0); module(r - 2, c - 1, cw, 1)
        module(r - 1, c - 2, cw, 2); module(r - 1, c - 1, cw, 3); module(r - 1, c, cw, 4)
        module(r, c - 2, cw, 5); module(r, c - 1, cw, 6); module(r, c, cw, 7)

    def corner1(cw):
        module(nrow - 1, 0, cw, 0); module(nrow - 1, 1, cw, 1); module(nrow - 1, 2, cw, 2)
        module(0, ncol - 2, cw, 3); module(0, ncol - 1, cw, 4); module(1, ncol - 1, cw, 5)
        module(2, ncol - 1, cw, 6); module(3, ncol - 1, cw, 7)

    def corner2(cw):
        module(nrow - 3, 0, cw, 0); module(nrow - 2, 0, cw, 1); module(nrow - 1, 0, cw, 2)
        module(0, ncol - 4, cw, 3); module(0, ncol - 3, cw, 4); module(0, ncol - 2, cw, 5)
        module(0, ncol - 1, cw, 6); module(1, ncol - 1, cw, 7)

    def corner3(cw):
        module(nrow - 3, 0, cw, 0); module(nrow - 2, 0, cw, 1); module(nrow - 1, 0, cw, 2)
        module(0, ncol - 2, cw, 3); module(0, ncol - 1, cw, 4); module(1, ncol - 1, cw, 5)
        module(2, ncol - 1, cw, 6); module(3, ncol - 1, cw, 7)

    def corner4(cw):
        module(nrow - 1, 0, cw, 0); module(nrow - 1, ncol - 1, cw, 1); module(0, ncol - 3, cw, 2)
        module(0, ncol - 2, cw, 3); module(0, ncol - 1, cw, 4); module(1, ncol - 3, cw, 5)
        module(1, ncol - 2, cw, 6); module(1, ncol - 1, cw, 7)

    cw, r, c = 0, 4, 0
    while True:
        if r == nrow and c == 0:
            corner1(cw); cw += 1
        elif r == nrow - 2 and c == 0 and ncol % 4 != 0:
            corner2(cw); cw += 1
        elif r == nrow - 2 and c == 0 and ncol % 8 == 4:
            corner3(cw); cw += 1
        elif r == nrow + 4 and c == 2 and ncol % 8 == 0:
            corner4(cw); cw += 1
        while True:
            if r < nrow and c >= 0 and array[r][c] is None:
                utah(r, c, cw); cw += 1
            r -= 2; c += 2
            if not (r >= 0 and c < ncol):
                break
        r += 1; c += 3
        while True:
            if r >= 0 and c < ncol and array[r][c] is None:
                utah(r, c, cw); cw += 1
            r += 2; c -= 2
            if not (r < nrow and c >= 0):
                break
        r += 3; c += 1
        if not (r < nrow or c < ncol):
            break
    _LAYOUT_CACHE[key] = array
    return array


def _mapping_matrix(canonical: np.ndarray, regions_x: int) -> np.ndarray:
    """Strip finder/timing borders and alignment patterns."""
    interior = canonical[1:-1, 1:-1]
    if regions_x == 1:
        return interior
    region_cols = (interior.shape[1] - 2 * (regions_x - 1)) // regions_x
    parts = []
    for i in range(regions_x):
        start = i * (region_cols + 2)
        parts.append(interior[:, start:start + region_cols])
    return np.hstack(parts)


def _symbol_matrix(codewords, rows: int, cols: int, regions_x: int) -> np.ndarray:
    """Rebuild a clean canonical symbol (for independent ZXing verification)."""
    mat = np.zeros((rows, cols), dtype=np.uint8)
    mat[:, 0] = 1
    mat[-1, :] = 1
    for c in range(cols):
        mat[0, c] = 1 if c % 2 == 0 else 0
    for r in range(rows):
        mat[r, -1] = 1 if r % 2 == 1 else 0
    interior_rows = rows - 2
    region_cols = (cols - 2 - 2 * (regions_x - 1)) // regions_x
    mapping_cols = region_cols * regions_x
    layout = _utah_layout(interior_rows, mapping_cols, len(codewords))
    mapping = np.zeros((interior_rows, mapping_cols), dtype=np.uint8)
    for r in range(interior_rows):
        for c in range(mapping_cols):
            cell = layout[r][c]
            if cell is not None and cell[0] < len(codewords):
                mapping[r, c] = (codewords[cell[0]] >> (7 - cell[1])) & 1
    # Fixed corner pattern when the mapping matrix is not fully filled.
    if interior_rows * mapping_cols > len(codewords) * 8:
        mapping[-1, -1] = 1
        mapping[-2, -2] = 1
    for i in range(regions_x):
        start = 1 + i * (region_cols + 2)
        mat[1:-1, start:start + region_cols] = mapping[:, i * region_cols:(i + 1) * region_cols]
        if i < regions_x - 1:
            align = start + region_cols
            # Alignment pattern: timing column + solid column.
            for r in range(rows):
                mat[r, align] = 1 if r % 2 == 1 else 0
            mat[:, align + 1] = 1
    return mat


_C40_BASIC = (None, None, None, " ", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
              "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
              "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z")
_C40_SHIFT2 = ("!", '"', "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
               ":", ";", "<", "=", ">", "?", "@", "[", "\\", "]", "^", "_")


def _expected_pad(position: int) -> int:
    """Randomised pad codeword at 1-based data position (ISO/IEC 16022)."""
    value = 129 + ((149 * position) % 253) + 1
    return value - 254 if value > 254 else value


def _decode_data(codewords) -> str | None:
    """Decode ASCII/C40/Text data codewords, validating pad codewords.

    Other encodings (Base 256, X12, EDIFACT) return ``None`` here and are
    recovered through the independent ZXing rendering check instead.
    """
    out: list[str] = []
    i, n, mode = 0, len(codewords), "ASCII"
    while i < n:
        cw = int(codewords[i])
        if mode == "ASCII":
            i += 1
            if cw == 129:  # pad: the rest must be randomised pads
                for pos in range(i, n):
                    if int(codewords[pos]) != _expected_pad(pos + 1):
                        return None
                break
            if 1 <= cw <= 128:
                out.append(chr(cw - 1))
            elif 130 <= cw <= 229:
                out.append(f"{cw - 130:02d}")
            elif cw == 230:
                mode = "C40"
            elif cw == 239:
                mode = "TEXT"
            elif cw == 235:  # upper shift
                if i >= n:
                    return None
                out.append(chr(int(codewords[i]) + 127))
                i += 1
            else:
                return None
        else:  # C40 / TEXT
            if cw == 254:
                mode = "ASCII"
                i += 1
                continue
            if i + 1 >= n:
                return None
            value = int(codewords[i]) * 256 + int(codewords[i + 1]) - 1
            i += 2
            if value < 0:
                return None
            shift = 0
            for t in (value // 1600, (value % 1600) // 40, value % 40):
                if shift == 0:
                    if t < 3:
                        shift = t + 1
                    elif t < 40:
                        ch = _C40_BASIC[t]
                        out.append(ch.lower() if mode == "TEXT" and "A" <= ch <= "Z" else ch)
                    else:
                        return None
                elif shift == 1:
                    if t >= 32:
                        return None
                    out.append(chr(t)); shift = 0
                elif shift == 2:
                    if t >= len(_C40_SHIFT2):
                        return None
                    out.append(_C40_SHIFT2[t]); shift = 0
                else:
                    if t == 0:
                        out.append("`")
                    elif 1 <= t <= 26:
                        out.append(chr((ord("a") if mode == "C40" else ord("A")) + t - 1))
                    elif 27 <= t <= 31:
                        out.append(chr(123 + t - 27))
                    else:
                        return None
                    shift = 0
    text = "".join(out)
    return text or None


def _zxing_verify(codewords, rows, cols, regions_x) -> str | None:
    import zxingcpp
    mat = _symbol_matrix(codewords, rows, cols, regions_x)
    img = np.kron(1 - mat, np.ones((12, 12), np.uint8)) * 255
    img = cv2.copyMakeBorder(img, 36, 36, 36, 36, cv2.BORDER_CONSTANT, value=255)
    try:
        results = zxingcpp.read_barcodes(
            img, formats=zxingcpp.BarcodeFormat.DataMatrix, try_downscale=False)
    except Exception:
        # zxing-cpp can raise on malformed payloads instead of returning [].
        return None
    for result in results:
        if getattr(result, "valid", getattr(result, "is_valid", False)) and result.text:
            return result.text
    return None


# --------------------------------------------------------------------------
# Candidate localisation
# --------------------------------------------------------------------------

@dataclass
class _Candidate:
    score: float
    rows: int          # as seen in the image
    cols: int
    variant: int
    rot_back: int
    polarity: int
    x: float
    y: float
    w: float
    h: float
    angle: float = 0.0


def _border_expected(rows: int, cols: int, variant: int) -> np.ndarray:
    vs, hs = (("L", "B"), ("R", "B"), ("R", "T"), ("L", "T"))[variant]
    exp = np.full((rows, cols), -1.0)
    vc = 0 if vs == "L" else cols - 1
    tc = cols - 1 - vc
    hr = rows - 1 if hs == "B" else 0
    tr = rows - 1 - hr
    exp[:, vc] = 1
    exp[hr, :] = 1
    for c in range(cols):
        exp[tr, c] = 1 if abs(c - vc) % 2 == 0 else 0
    for r in range(rows):
        exp[r, tc] = 1 if abs(r - hr) % 2 == 0 else 0
    return exp


def _template(rows, cols, variant, w, h):
    key = (rows, cols, variant, w, h)
    cached = _TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached
    exp = _border_expected(rows, cols, variant)
    px, py = w / cols, h / rows
    width, height = int(round(w + 2 * px)), int(round(h + 2 * py))
    templ = np.zeros((height, width), np.float32)
    radius = max(1, int(round(min(px, py) * 0.22)))
    # Quiet ring (bit 0) around the symbol: penalises one-module shifts.
    for c in range(-1, cols + 1):
        for r in (-1, rows):
            cv2.circle(templ, (int(round((c + 1.5) * px)), int(round((r + 1.5) * py))),
                       radius, -1.0, -1)
    for r in range(rows):
        for c in (-1, cols):
            cv2.circle(templ, (int(round((c + 1.5) * px)), int(round((r + 1.5) * py))),
                       radius, -1.0, -1)
    for r in range(rows):
        for c in range(cols):
            if exp[r, c] < 0:
                continue
            cv2.circle(templ, (int(round((c + 1.5) * px)), int(round((r + 1.5) * py))),
                       radius, float(2 * exp[r, c] - 1), -1)
    templ = cv2.GaussianBlur(templ, (0, 0), 0.8)
    result = (templ, float(np.sum(np.abs(templ))))
    if len(_TEMPLATE_CACHE) < 4096:
        _TEMPLATE_CACHE[key] = result
    return result


def _local_z(channel: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    """Locally normalised image: module contrast survives uneven lighting."""
    gray = channel.astype(np.float32)
    mean = cv2.GaussianBlur(gray, (0, 0), sigma)
    var = cv2.GaussianBlur((gray - mean) ** 2, (0, 0), sigma)
    return np.clip((gray - mean) / np.sqrt(var + 25.0), -3.0, 3.0).astype(np.float32)


def _candidates(z: np.ndarray, deadline: float, max_candidates: int) -> list[_Candidate]:
    height, width = z.shape
    pitches = []
    pitch = 5.0
    while pitch <= 22.0:
        pitches.append(pitch)
        pitch *= 1.12
    found: list[_Candidate] = []
    # Interleave pitch / size so a deadline stop still covers the search space.
    for pitch in pitches:
        for (rows0, cols0) in RECT_SPECS:
            for transpose, variant, rot_back in _ROTATIONS:
                rows, cols = (cols0, rows0) if transpose else (rows0, cols0)
                for aniso in (1.0, 1.08, 0.93):
                    if time.perf_counter() >= deadline:
                        return _nms(found, max_candidates)
                    w = int(round(cols * pitch))
                    h = int(round(rows * pitch * aniso))
                    if w < 24 or h < 24 or w >= width or h >= height:
                        continue
                    templ, norm = _template(rows, cols, variant, w, h)
                    if templ.shape[1] >= width or templ.shape[0] >= height:
                        continue
                    res = cv2.matchTemplate(z, templ, cv2.TM_CCORR) / norm
                    mn, mx, loc_mn, loc_mx = cv2.minMaxLoc(res)
                    px, py = w / cols, h / rows
                    found.append(_Candidate(float(mx), rows, cols, variant, rot_back, 1,
                                            loc_mx[0] + px, loc_mx[1] + py, float(w), float(h)))
                    found.append(_Candidate(float(-mn), rows, cols, variant, rot_back, -1,
                                            loc_mn[0] + px, loc_mn[1] + py, float(w), float(h)))
    return _nms(found, max_candidates)


def _nms(found: list[_Candidate], limit: int) -> list[_Candidate]:
    found.sort(key=lambda c: -c.score)
    kept: list[_Candidate] = []
    for cand in found:
        cx, cy = cand.x + cand.w / 2, cand.y + cand.h / 2
        duplicate = False
        for other in kept:
            # Same place but opposite polarity / different L-corner is a
            # genuinely different hypothesis; suppressing it once hid the
            # true candidate behind an anti-phase match.
            if (cand.polarity == other.polarity and cand.variant == other.variant
                    and abs(cx - (other.x + other.w / 2)) < 20
                    and abs(cy - (other.y + other.h / 2)) < 20
                    and abs(cand.w - other.w) < 25 and abs(cand.h - other.h) < 25):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
            if len(kept) >= limit:
                break
    return kept


# --------------------------------------------------------------------------
# Soft cell sampling + decoding
# --------------------------------------------------------------------------

def _sample(z: np.ndarray, cand: _Candidate, params=None) -> np.ndarray:
    x, y, w, h, angle = params if params is not None else (cand.x, cand.y, cand.w, cand.h, cand.angle)
    cc, rr = np.meshgrid(np.arange(cand.cols), np.arange(cand.rows))
    lx = (cc + 0.5) / cand.cols - 0.5
    ly = (rr + 0.5) / cand.rows - 0.5
    a = math.radians(angle)
    cx, cy = x + w / 2, y + h / 2
    xs = (cx + lx * w * math.cos(a) - ly * h * math.sin(a)).astype(np.float32)
    ys = (cy + lx * w * math.sin(a) + ly * h * math.cos(a)).astype(np.float32)
    return cv2.remap(z, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _border_score(cells: np.ndarray, cand: _Candidate) -> float:
    exp = _border_expected(cand.rows, cand.cols, cand.variant)
    mask = exp >= 0
    return float(np.mean(cells[mask] * (2 * exp[mask] - 1)))


def _refine(z: np.ndarray, cand: _Candidate, deadline: float) -> _Candidate:
    """Nelder-Mead geometry refinement against border + bimodality evidence."""
    from scipy.optimize import minimize

    exp = _border_expected(cand.rows, cand.cols, cand.variant)
    mask = exp >= 0
    sign = 2 * exp - 1
    start = np.array([cand.x, cand.y, cand.w, cand.h, 0.0])

    def objective(params):
        x, y, w, h, angle = params
        if not (0.55 * cand.w < w < 1.6 * cand.w and 0.55 * cand.h < h < 1.6 * cand.h
                and abs(angle) < 12):
            return 10.0
        cells = _sample(z, cand, params)
        border = np.mean(cells[mask] * sign[mask])
        interior = cells[1:-1, 1:-1]
        bimodal = np.mean(np.minimum(np.abs(interior), 2.0)) if interior.size else 0.0
        return -(border + 0.35 * bimodal)

    best = None
    # Explicit simplex: scipy's default step for a zero angle is ~0, which
    # would freeze rotation, and scale steps must span a module pitch.
    steps = np.array([2.0, 2.0, max(3.0, cand.w * 0.04), max(3.0, cand.h * 0.04), 1.2])
    simplex = [start]
    for i in range(len(start)):
        point = start.copy(); point[i] += steps[i]; simplex.append(point)
    for scale_h in (1.0, 1.09, 0.92):
        if time.perf_counter() >= deadline:
            break
        origin = start.copy(); origin[3] *= scale_h
        points = [origin]
        for i in range(len(origin)):
            point = origin.copy(); point[i] += steps[i]; points.append(point)
        result = minimize(objective, origin, method="Nelder-Mead",
                          options={"maxiter": 220, "xatol": 0.15, "fatol": 1e-4,
                                   "initial_simplex": np.array(points)})
        if best is None or result.fun < best.fun:
            best = result
    if best is None:
        return cand
    x, y, w, h, angle = (float(v) for v in best.x)
    return _Candidate(cand.score, cand.rows, cand.cols, cand.variant, cand.rot_back,
                      cand.polarity, x, y, w, h, angle)


def _soft_decode(cells: np.ndarray, cand: _Candidate, *, chase: bool):
    """Try RS hard/erasure/chase decoding; return (text, agreement, corr, desc)."""
    canonical = np.rot90(cells, cand.rot_back)
    rows, cols = canonical.shape
    spec = RECT_SPECS.get((rows, cols))
    if spec is None:
        return None
    n_data, n_ecc, regions_x = spec
    mapping = _mapping_matrix(canonical, regions_x)
    layout = _utah_layout(mapping.shape[0], mapping.shape[1], n_data + n_ecc)
    n_tot = n_data + n_ecc
    hard = [0] * n_tot
    confidence: list[list[float]] = [[] for _ in range(n_tot)]
    bit_llr: list[tuple[float, int, int]] = []
    for r in range(mapping.shape[0]):
        for c in range(mapping.shape[1]):
            cell = layout[r][c]
            if cell is None:
                continue
            cw, bit = cell
            value = float(mapping[r, c])
            confidence[cw].append(abs(value))
            bit_llr.append((abs(value), cw, bit))
            if value > 0:
                hard[cw] |= 1 << (7 - bit)
    cw_conf = np.array([min(v) + 0.25 * float(np.mean(v)) if v else 0.0 for v in confidence])
    order = np.argsort(cw_conf)
    border = _border_score(cells, cand)
    if border < 0.30:
        return None

    def verify(corrected, n_erased: int, desc: str):
        if corrected is None:
            return None
        # Cheap agreement checks first: during Chase decoding many trials
        # RS-correct to *some* codeword set, and an independent ZXing
        # re-decode of each one dominated the stage time.
        clean = _symbol_matrix(corrected, rows, cols, regions_x)
        clean_llr = np.rot90(clean.astype(np.float32) * 2 - 1, (4 - cand.rot_back) % 4)
        agree = float(np.mean((clean_llr > 0) == (cells > 0)))
        corr = float(np.corrcoef(clean_llr.ravel(), cells.ravel())[0, 1])
        n_diff = sum(1 for a, b in zip(hard, corrected) if a != b)
        if n_erased == 0:
            ok = agree >= 0.76 and corr >= 0.50 and n_diff <= n_ecc // 2
        elif n_erased <= max(2, n_ecc - 6):
            ok = agree >= 0.82 and corr >= 0.58
        else:
            ok = agree >= 0.86 and corr >= 0.65
        if not ok:
            return None
        text = _decode_data(corrected[:n_data])
        verified = _zxing_verify(corrected, rows, cols, regions_x)
        if verified is None or (text is not None and text != verified):
            return None
        text = verified
        if not text or not all(32 <= ord(ch) <= 126 for ch in text):
            return None
        if n_erased and len(text) < 4:
            return None
        return text, agree, corr, desc

    result = verify(_rs_correct(hard, n_ecc), 0, "rect_rs_hard")
    if result:
        return result
    max_erasure = max(0, n_ecc - 4)
    for n_erased in range(2, max_erasure + 1, 2):
        erase = sorted(int(p) for p in order[:n_erased])
        result = verify(_rs_correct(hard, n_ecc, erase), n_erased, f"rect_rs_e{n_erased}")
        if result:
            return result
    if chase and max_erasure >= 4:
        # Flip the least confident bits outside an erasure set (Chase decoding).
        bit_llr.sort()
        for n_erased in (4, min(8, max_erasure)):
            erase = sorted(int(p) for p in order[:n_erased])
            erase_set = set(erase)
            flips = [(cw, bit) for _, cw, bit in bit_llr if cw not in erase_set][:10]
            for count in (1, 2):
                for combo in itertools.combinations(flips, count):
                    trial = list(hard)
                    for cw, bit in combo:
                        trial[cw] ^= 1 << (7 - bit)
                    result = verify(_rs_correct(trial, n_ecc, erase), n_erased,
                                    f"rect_chase{count}_e{n_erased}")
                    if result:
                        return result
    return None


def _ensemble_cells(channels_z, cand: _Candidate) -> np.ndarray:
    """Weighted soft cells; channel weights come from measured border evidence."""
    sampled = []
    weights = []
    for z in channels_z:  # channels are pre-blurred by the caller
        cells = cand.polarity * _sample(z, cand)
        score = _border_score(cells, cand)
        sampled.append(cells)
        weights.append(max(score, 0.0) ** 2)
    if not any(weights):
        return sampled[0]
    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()
    return np.tensordot(weights, np.stack(sampled), axes=1).astype(np.float32)


def read_rectangular_dpm(bgr: np.ndarray, *, deadline: float, mode: str):
    """Search one image/crop for a rectangular Data Matrix symbol.

    Returns ``(detections, method, metrics)``; detections is empty when no
    symbol verified (metrics still describe the evidence found).  ``deadline`` is a
    ``time.perf_counter`` timestamp for this stage (the caller's overall
    budget still applies through :func:`check_budget`).
    """
    check_budget()
    if min(bgr.shape[:2]) < 48:
        return [], "", {}
    # Localise on a bounded-size copy; refine/sample at native resolution.
    # A smaller copy is much faster and still ranks the true border first
    # for typical module pitches; maximum mode keeps more detail.
    locate_side = {"fast": 380.0, "balanced": 460.0, "maximum": 460.0}[mode]
    scale = min(1.0, locate_side / max(bgr.shape[:2]))
    if scale < 1.0:
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    z_small = _local_z(gray_small, sigma=max(4.0, 8.0 * scale))
    max_candidates = {"fast": 12, "balanced": 20, "maximum": 36}[mode]
    # Reserve part of the stage budget for refinement/decoding.  A larger
    # pool is re-ranked by measured border/interior evidence below, because
    # raw template correlation favours small symbols on carrier edges.
    locate_deadline = min(deadline, time.perf_counter() + max(0.15, (deadline - time.perf_counter()) * 0.62))
    candidates = _candidates(z_small, locate_deadline, max_candidates * 3)
    if scale < 1.0:
        for cand in candidates:
            cand.x /= scale; cand.y /= scale; cand.w /= scale; cand.h /= scale
    if not candidates:
        return [], "", {"rectangular_candidates": 0}

    channels = [cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr[..., 0], bgr[..., 1], bgr[..., 2]]
    channels_z = [cv2.GaussianBlur(_local_z(channel), (0, 0), 1.0) for channel in channels]
    ranked = []
    for cand in candidates:
        cells = _ensemble_cells(channels_z, cand)
        border = _border_score(cells, cand)
        interior = cells[1:-1, 1:-1]
        bimodal = float(np.mean(np.minimum(np.abs(interior), 2.0))) if interior.size else 0.0
        transitions = float(np.mean((cells[:, :-1] > 0) != (cells[:, 1:] > 0))
                            + np.mean((cells[:-1, :] > 0) != (cells[1:, :] > 0))) / 2
        ranked.append((border + 0.35 * bimodal + 0.3 * transitions, cand))
    ranked.sort(key=lambda item: -item[0])
    candidates = [cand for _, cand in ranked[:max_candidates]]
    metrics = {"rectangular_candidates": len(candidates)}
    if ranked:
        metrics["rectangular_evidence_x100"] = int(round(ranked[0][0] * 100))
    if candidates:
        metrics["rectangular_best_score_x100"] = int(round(candidates[0].score * 100))
    chase = True  # cheap now that agreement checks precede ZXing

    # Cheap pass first: many candidates decode at template geometry.
    refined: list[_Candidate] = []
    for cand in candidates:
        if time.perf_counter() >= deadline:
            break
        check_budget()
        cells = _ensemble_cells(channels_z, cand)
        decoded = _soft_decode(cells, cand, chase=False)
        if decoded:
            return _result(cand, decoded, metrics)
        refined.append(cand)
    # Refined pass in candidate-score order.
    for cand in refined:
        if time.perf_counter() >= deadline:
            break
        check_budget()
        # Refine on the grey channel (polarity applied), sample the ensemble.
        z_grey = cand.polarity * channels_z[0]
        better = _refine(z_grey, cand, deadline)  # already blurred
        cells = _ensemble_cells(channels_z, better)
        decoded = _soft_decode(cells, better, chase=chase)
        if decoded:
            return _result(better, decoded, metrics)
    return [], "", metrics


def _result(cand: _Candidate, decoded, metrics):
    text, agree, corr, desc = decoded
    a = math.radians(cand.angle)
    cx, cy = cand.x + cand.w / 2, cand.y + cand.h / 2
    polygon = []
    for lx, ly in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
        polygon.append((float(cx + lx * cand.w * math.cos(a) - ly * cand.h * math.sin(a)),
                        float(cy + lx * cand.w * math.sin(a) + ly * cand.h * math.cos(a))))
    detection = Detection(text, "DataMatrix", tuple(polygon), source="rectangular_dpm")
    method = f"rectangular_dpm:{cand.rows}x{cand.cols}:{desc}"
    metrics = dict(metrics)
    metrics["rectangular_agree_x100"] = int(round(agree * 100))
    return [detection], method, metrics
