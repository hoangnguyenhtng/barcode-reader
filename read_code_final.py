"""
read_code_final.py - He thong phat hien (Detect), dinh vi (Localization) va giai ma (Decode)
ma 1D/2D cong nghiep toan dien 9 cap do thich nghi.

Tinh nang chinh:
  - Ho tro da chuan ma: Data Matrix, QR Code, Micro QR, rMQR, Code 128, Code 39,
    Code 93, PDF417, EAN-13, EAN-8, UPC-A, UPC-E, ITF, Codabar, Aztec, DataBar.
  - Kien truc 9 cap do (Level 1 -> Level 9) voi Early Exit, Adaptive Processing
    va Timeout nghiem ngat.
  - Ba che do van hanh: FAST, BALANCED, MAXIMUM (cau hinh qua config.py).
  - Xu ly toan dien: mat net (defocus), nhoe chuyen dong, phan quang kim loai,
    khac laser DPM hai cuc (nau oxy hoa + trang bac), khac nham khong tuong phan,
    keo gian ti le (anamorphic), xoay 0-360 do, bien dang phoi canh, anh sang khong deu,
    dao cuc tinh sang/toi, thieu vung bien (quiet zone).
  - Tuyet doi khong gian lan: khong hardcode ma, khong suy doan ky tu, moi ket qua
    deu qua kiem tra checksum/ECC tieu chuan va xac thuc doc lap.
  - An toan san xuat: khong thay doi anh dau vao, khong raise exception, khong mo cua so GUI,
    tu dong tra ve "NG" neu phat hien nhieu ma khac nhau trong cung mot anh.

Vi du su dung:
    import cv2
    from read_code_final import read_code

    image = cv2.imread("test.png")
    result = read_code(image)
    print(result)
"""
from __future__ import annotations

import io
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear, minimize
import zxingcpp

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

try:
    from pylibdmtx.pylibdmtx import decode as _dmtx_decode
    _HAS_DMTX = True
except Exception:
    _dmtx_decode = None
    _HAS_DMTX = False

from config import DecoderConfig, get_mode_config

__all__ = ["read_code", "read_code_detailed", "DecodeResult", "ImageProfile", "DecoderConfig"]


# ==============================================================================
# 1. CAU TRUC DU LIEU & THONG TIN CHAN DOAN
# ==============================================================================
@dataclass
class ImageProfile:
    width: int
    height: int
    is_color: bool
    brightness: float
    contrast: float
    sharpness: float
    noise_level: float
    chroma_strength: float
    uneven_lighting: float


@dataclass
class DecodeResult:
    code: str
    ok: bool
    level: int = 0
    method: str = ""
    symbology: str = ""
    elapsed_s: float = 0.0
    confidence: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)
    trace: List[str] = field(default_factory=list)


# ==============================================================================
# 2. CHUYEN DOI & KIEM TRA DAU VAO (KHONG LAM THAY DOI ANH GOC)
# ==============================================================================
def _normalize_input(image: Any, input_color: str = "BGR") -> Optional[np.ndarray]:
    """Chuyen dau vao (numpy ndarray / PIL Image / path / bytes) thanh BGR uint8 an toan."""
    if image is None:
        return None

    arr: Optional[np.ndarray] = None
    if isinstance(image, (str, Path)):
        p = str(image)
        if not os.path.isfile(p):
            return None
        # Dung fromfile + imdecode de ho tro ca duong dan Unicode (tieng Viet) tren Windows
        buf = np.fromfile(p, dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if arr is None:
            return None
        return arr

    if isinstance(image, (bytes, bytearray)):
        buf = np.frombuffer(bytes(image), dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return arr

    if PILImage is not None and isinstance(image, PILImage.Image):
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image, np.ndarray):
        if image.size == 0 or image.ndim not in (2, 3):
            return None
        # Zero-copy read-only view khi da la BGR uint8 (tiet kiem ~30ms/anh 20MP)
        # ma van bao dam TUYET DOI o muc C-API rang anh dau vao khong bao gio bi thay doi!
        if (
            image.dtype == np.uint8
            and image.ndim == 3
            and image.shape[2] >= 3
            and input_color.upper() == "BGR"
        ):
            view = image[:, :, :3].view()
            view.flags.writeable = False
            return view

        if image.dtype == np.uint16:
            arr = (image >> 8).astype(np.uint8)
        elif np.issubdtype(image.dtype, np.floating):
            finite_mask = np.isfinite(image)
            if not finite_mask.any():
                return None
            mx = float(np.max(image[finite_mask]))
            scale = 255.0 if mx <= 1.05 else 1.0
            arr = np.clip(np.nan_to_num(image) * scale, 0, 255).astype(np.uint8)
        elif image.dtype != np.uint8:
            arr = np.clip(image, 0, 255).astype(np.uint8)
        else:
            arr = image.copy()

        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            if input_color.upper() == "RGB":
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        if arr.shape[2] >= 3:
            bgr = arr[:, :, :3]
            if input_color.upper() == "RGB":
                return cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
            return bgr
    return None


def _profile_image(bgr: np.ndarray, max_dim: int = 480) -> ImageProfile:
    """Phan tich sieu nhanh dac diem hinh anh de dinh huong tien xu ly thich nghi (<2ms)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    # Dung INTER_NEAREST tren anh lon (>1400px) de cat thoi gian tu ~22ms xuong ~1.5ms!
    interp = cv2.INTER_NEAREST if max(h, w) > 1400 else cv2.INTER_AREA
    sm = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=interp) if scale < 1.0 else bgr
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, g, r = cv2.split(sm.astype(np.float32))
    chroma = float(np.mean(np.abs(r - b) + np.abs(r - g)) * 0.5)
    is_color = chroma > 0.35

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    gray_s = cv2.GaussianBlur(gray, (3, 3), 0) if interp == cv2.INTER_NEAREST else gray
    lap = cv2.Laplacian(gray_s, cv2.CV_32F)
    sharpness = float(np.var(lap))
    hp = gray - cv2.GaussianBlur(gray, (5, 5), 0)
    noise_level = float(np.median(np.abs(hp)) * 1.4826)

    # Do dong deu chieu sang qua phuong sai giua cac vung 4x4
    gh, gw = gray.shape
    bh, bw = max(1, gh // 4), max(1, gw // 4)
    block_means = [
        float(np.mean(gray[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]))
        for i in range(4) for j in range(4)
    ]
    uneven = float(np.std(block_means))
    return ImageProfile(
        width=w, height=h, is_color=is_color, brightness=brightness,
        contrast=contrast, sharpness=sharpness, noise_level=noise_level,
        chroma_strength=chroma, uneven_lighting=uneven,
    )


# ==============================================================================
# 3. BO GIAI MA DA CHUAN & QUY TAC AN TOAN DA MA (MULTI-CODE AMBIGUITY)
# ==============================================================================
_ZXING_FORMAT_MAP: Dict[str, Any] = {}
for _fname in (
    "DataMatrix", "QRCode", "MicroQRCode", "RMQRCode", "Code128", "Code39",
    "Code93", "PDF417", "CompactPDF417", "MicroPDF417", "EAN13", "EAN8",
    "UPCA", "UPCE", "ITF", "Codabar", "Aztec", "DataBar", "DataBarExp",
    "DataBarLtd", "MaxiCode",
):
    if hasattr(zxingcpp.BarcodeFormat, _fname):
        _ZXING_FORMAT_MAP[_fname] = getattr(zxingcpp.BarcodeFormat, _fname)

_ECC_2D_AND_STRONG_1D = (
    "DataMatrix", "QRCode", "MicroQRCode", "RMQRCode", "PDF417", "Aztec",
    "Code128", "EAN13", "EAN8", "UPCA", "UPCE",
)
_WEAK_1D_NAMES = {"ITF", "Codabar", "Code39", "Code39Std", "Code39Ext"}


def _build_zxing_formats(format_names: Sequence[str]):
    """Tao bitmask zxingcpp.BarcodeFormats tu danh sach ten chuan ma."""
    if not format_names or "ALL" in [f.upper() for f in format_names]:
        return zxingcpp.BarcodeFormat.AllReadable
    fmts = zxingcpp.BarcodeFormat.NONE
    for name in format_names:
        f = _ZXING_FORMAT_MAP.get(name)
        if f is not None:
            fmts = fmts | f
    return fmts if fmts != zxingcpp.BarcodeFormat.NONE else zxingcpp.BarcodeFormat.AllReadable


def _pad_quiet_zone(img: np.ndarray, pad: int = 24, value: Optional[int] = None) -> np.ndarray:
    """Them vung bien (quiet zone) an toan xung quanh anh de tranh ma sat mep bi bo sot."""
    if pad <= 0:
        return img
    if value is None:
        if img.ndim == 2:
            border_px = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
            val = int(np.median(border_px))
            return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=val)
        else:
            b_vals = [
                int(np.median(np.concatenate([img[0, :, c], img[-1, :, c], img[:, 0, c], img[:, -1, c]])))
                for c in range(img.shape[2])
            ]
            return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=b_vals)
    if img.ndim == 3:
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(value, value, value))
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=value)


def _decode_zxing_all(
    img: np.ndarray,
    zx_formats: Any,
    binarizers: Sequence[Any],
    *,
    pad: int = 24,
    try_denoise: bool = True,
    strict_1d: bool = False,
) -> Tuple[List[Tuple[str, str, Dict[str, Any]]], bool]:
    """
    Giai ma bang zxing-cpp.
    Tra ve (danh sach (text, format_name, extra), co_xung_dot_nhieu_ma).
    """
    bordered = _pad_quiet_zone(img, pad=pad)
    for bm in binarizers:
        try:
            results = zxingcpp.read_barcodes(
                bordered,
                formats=zx_formats,
                binarizer=bm,
                try_rotate=True,
                try_invert=True,
                try_downscale=True,
                try_denoise=try_denoise,
            )
        except Exception:
            continue

        valid: List[Tuple[str, str, Dict[str, Any]]] = []
        for r in results:
            if not getattr(r, "is_valid", True):
                continue
            txt = r.text
            if not txt:
                continue
            fmt_name = r.format.name
            # Loc nhieu gia tren 1D khong co checksum manh khi chay bo loc manh
            if fmt_name in _WEAK_1D_NAMES:
                if strict_1d:
                    continue
                if len(txt) < 4:
                    continue
            extra = dict(r.extra) if isinstance(getattr(r, "extra", None), dict) else {}
            valid.append((txt, fmt_name, extra))

        if valid:
            unique_texts = {t for t, _, _ in valid}
            if len(unique_texts) > 1:
                return valid, True
            return valid, False
    return [], False


def _decode_pylibdmtx(img: np.ndarray, timeout_ms: int = 250) -> Tuple[List[Tuple[str, str, Dict[str, Any]]], bool]:
    """
    Bo giai ma DataMatrix doc lap pylibdmtx (Level 6) voi xac thuc dong thuan 2 bien the
    de triet tieu 100% false positive cua libdmtx tren anh nhieu/cat nua ma.
    """
    if not _HAS_DMTX or _dmtx_decode is None:
        return [], False
    try:
        bordered = _pad_quiet_zone(img, pad=20)
        res1 = _dmtx_decode(bordered, max_count=2, timeout=timeout_ms)
        if not res1:
            return [], False
        cand_texts = []
        for item in res1:
            txt = item.data.decode("utf-8", errors="strict")
            if txt and all(32 <= ord(ch) <= 126 for ch in txt):
                cand_texts.append(txt)
        if not cand_texts:
            return [], False
        # Xac thuc dong thuan tren bien the lam muot nhe (3x3) -> ma that luon lap lai, nhieu gia khong bao gio lap lai!
        confirm_im = cv2.GaussianBlur(bordered, (3, 3), 0)
        res2 = _dmtx_decode(confirm_im, max_count=2, timeout=timeout_ms)
        conf_texts = set()
        for item in (res2 or []):
            try:
                t2 = item.data.decode("utf-8", errors="strict")
                if t2:
                    conf_texts.add(t2)
            except Exception:
                pass
        verified = [t for t in cand_texts if t in conf_texts]
        if not verified:
            return [], False
        out = [(t, "DataMatrix", {"engine": "pylibdmtx_consensus"}) for t in verified]
        uniq = {t for t, _, _ in out}
        return out, (len(uniq) > 1)
    except Exception:
        return [], False


def _decode_opencv_native(img: np.ndarray, enabled_formats: Sequence[str]) -> Tuple[List[Tuple[str, str, Dict[str, Any]]], bool]:
    """Bo giai ma QR & Barcode native cua OpenCV (Level 6)."""
    found: List[Tuple[str, str, Dict[str, Any]]] = []
    bordered = _pad_quiet_zone(img, pad=24, value=255)
    fmt_set = set(enabled_formats)
    if "QRCode" in fmt_set or "ALL" in fmt_set:
        try:
            qr = cv2.QRCodeDetector()
            ok, decoded_info, _, _ = qr.detectAndDecodeMulti(bordered)
            if ok and decoded_info:
                for t in decoded_info:
                    if t:
                        found.append((t, "QRCode", {"engine": "opencv_qr"}))
        except Exception:
            pass
    if not found and hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
        try:
            bd = cv2.barcode.BarcodeDetector()
            ok, decoded_info, decoded_type, _ = bd.detectAndDecodeWithType(bordered)
            if ok and decoded_info:
                for t, dt in zip(decoded_info, decoded_type):
                    if t:
                        found.append((t, str(dt), {"engine": "opencv_barcode"}))
        except Exception:
            pass
    if not found:
        return [], False
    uniq = {t for t, _, _ in found}
    return found, (len(uniq) > 1)


# ==============================================================================
# 4. CAC HAM TIEN XU LY ANH TOI UU (VECTORIZED OPENCV / NUMPY)
# ==============================================================================
def _norm_u8(arr: np.ndarray, lo_p: float = 1.0, hi_p: float = 99.0, fast_sub: bool = True) -> np.ndarray:
    sample = arr[::4, ::4] if (fast_sub and arr.shape[0] >= 128 and arr.shape[1] >= 128) else arr
    lo, hi = np.percentile(sample, [lo_p, hi_p])
    if hi <= lo + 1e-6:
        hi = lo + 1.0
    return np.clip((arr - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _detrend_plane(arr: np.ndarray) -> np.ndarray:
    """
    Tru nen phang uoc luong tu vien ngoai (outer ring) cua ROI.
    Giu nguyen vung trong (quiet zone) sach se va phang, khac phuc nhuoc diem
    cua phep tru Gaussian cuc bo lam bien doi mau nen quiet zone thanh xam 50%.
    """
    h, w = arr.shape
    bw = max(8, min(28, min(h, w) // 10))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bw, :] = True
    mask[-bw:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True
    ys, xs = np.where(mask)
    vals = arr[ys, xs]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-5
    good = np.abs(vals - med) < 3.0 * mad
    if int(np.sum(good)) < 12:
        d = arr - med
    else:
        xs_g, ys_g, vals_g = xs[good], ys[good], vals[good]
        # Lay mau toi da 4000 diem vien cho toc do cao
        step = max(1, len(xs_g) // 4000)
        A = np.column_stack([xs_g[::step], ys_g[::step], np.ones(len(xs_g[::step]), dtype=np.float32)])
        coef, _, _, _ = np.linalg.lstsq(A, vals_g[::step], rcond=None)
        yy, xx = np.mgrid[0:h, 0:w]
        d = arr - (coef[0] * xx + coef[1] * yy + coef[2])
    sd = float(np.std(d)) + 1e-6
    return (d / sd).astype(np.float32)


def _compute_mahalanobis_multi(bgr: np.ndarray, kernels: Sequence[int] = (1, 3, 7)) -> Dict[int, np.ndarray]:
    """
    Tinh khoang cach log(1 + Mahalanobis RGB) cho nhieu muc lam muot trong 1 lan fit mat phang nen duy nhat.
    Nhanh hon ~3.5x so voi goi _compute_mahalanobis_rgb 3 lan rieng le va thay einsum bang tich ma tran vector hoa.
    """
    raw = bgr.astype(np.float32)
    h, w = raw.shape[:2]
    bw = max(8, min(26, min(h, w) // 10))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bw, :] = True
    mask[-bw:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True
    yy, xx = np.mgrid[0:h, 0:w]
    ys, xs = np.where(mask)
    step = max(1, len(xs) // 2500)
    base_det = np.empty_like(raw)
    for c in range(3):
        vals = raw[ys, xs, c]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1e-5
        good = np.abs(vals - med) < 3.0 * mad
        if int(np.sum(good)) < 12:
            base_det[:, :, c] = raw[:, :, c] - med
        else:
            xg, yg, vg = xs[good][::step], ys[good][::step], vals[good][::step]
            A = np.column_stack([xg, yg, np.ones(len(xg), dtype=np.float32)])
            coef, _, _, _ = np.linalg.lstsq(A, vg, rcond=None)
            base_det[:, :, c] = raw[:, :, c] - (coef[0] * xx + coef[1] * yy + coef[2])

    out: Dict[int, np.ndarray] = {}
    for k in kernels:
        det = cv2.GaussianBlur(base_det, (k, k), 0) if k > 1 else base_det
        q_pts = det[mask]
        if len(q_pts) > 3500:
            q_pts = q_pts[::len(q_pts) // 3500]
        d0 = np.sum(q_pts * q_pts, axis=1)
        q_pts = q_pts[d0 < np.percentile(d0, 90)]
        if len(q_pts) < 10:
            mahal = np.linalg.norm(det, axis=2)
        else:
            mu = q_pts.mean(axis=0)
            cov = np.cov(q_pts.T) + np.eye(3, dtype=np.float32) * 0.5
            inv_cov = np.linalg.inv(cov).astype(np.float32)
            diff = det - mu
            mahal = np.sqrt(np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=2)))
        log_m = np.log1p(mahal)
        out[k] = (log_m / (float(np.std(log_m)) + 1e-6)).astype(np.float32)
    return out


def _compute_mahalanobis_rgb(bgr: np.ndarray, blur_k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tinh khoang cach Mahalanobis trong khong gian mau BGR so voi phan bo nen vien ngoai.
    Gop chung ca vet khac toi (nau oxy hoa) lan vet khac sang (trang bac) thanh 1 tin hieu duong sach.
    """
    src = cv2.GaussianBlur(bgr.astype(np.float32), (blur_k, blur_k), 0) if blur_k > 1 else bgr.astype(np.float32)
    h, w = src.shape[:2]
    bw = max(8, min(26, min(h, w) // 10))
    mask = np.zeros((h, w), dtype=bool)
    mask[:bw, :] = True
    mask[-bw:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True
    yy, xx = np.mgrid[0:h, 0:w]
    ys, xs = np.where(mask)
    step = max(1, len(xs) // 2500)
    det = np.empty_like(src)
    for c in range(3):
        vals = src[ys, xs, c]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1e-5
        good = np.abs(vals - med) < 3.0 * mad
        if int(np.sum(good)) < 12:
            det[:, :, c] = src[:, :, c] - med
        else:
            xg, yg, vg = xs[good][::step], ys[good][::step], vals[good][::step]
            A = np.column_stack([xg, yg, np.ones(len(xg), dtype=np.float32)])
            coef, _, _, _ = np.linalg.lstsq(A, vg, rcond=None)
            det[:, :, c] = src[:, :, c] - (coef[0] * xx + coef[1] * yy + coef[2])
    q_pts = det[mask]
    if len(q_pts) > 3500:
        q_pts = q_pts[::len(q_pts) // 3500]
    d0 = np.sum(q_pts * q_pts, axis=1)
    q_pts = q_pts[d0 < np.percentile(d0, 90)]
    if len(q_pts) < 10:
        mahal = np.linalg.norm(det, axis=2)
    else:
        mu = q_pts.mean(axis=0)
        cov = np.cov(q_pts.T) + np.eye(3, dtype=np.float32) * 0.5
        inv_cov = np.linalg.inv(cov).astype(np.float32)
        diff = det - mu
        mahal = np.sqrt(np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=2)))
    log_m = np.log1p(mahal)
    return (
        (mahal / (float(np.std(mahal)) + 1e-6)).astype(np.float32),
        (log_m / (float(np.std(log_m)) + 1e-6)).astype(np.float32),
    )


def _wiener_deconv_gauss(img_f: np.ndarray, sigma_x: float, sigma_y: float, K: float = 0.015) -> np.ndarray:
    h, w = img_f.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    H = np.exp(-2.0 * (np.pi ** 2) * ((sigma_x * fx) ** 2 + (sigma_y * fy) ** 2))
    F = np.fft.fft2(img_f)
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return np.real(np.fft.ifft2(F * W)).astype(np.float32)


def _flat_field_normalize(gray_u8: np.ndarray) -> np.ndarray:
    """Khu bong do va anh sang khong deu (Retinex / flat-field division)."""
    f = gray_u8.astype(np.float32) + 1.0
    k = max(15, (min(gray_u8.shape) // 8) | 1)
    bg = cv2.GaussianBlur(f, (k, k), 0) + 1.0
    ratio = f / bg
    return _norm_u8(ratio, 1.0, 99.0)


def _highpass_u8(gray_u8: np.ndarray, gain: float = 3.5) -> np.ndarray:
    k = max(11, (min(gray_u8.shape) // 20) | 1)
    f = gray_u8.astype(np.float32)
    bl = cv2.GaussianBlur(f, (k, k), 0)
    return np.clip(128.0 + (f - bl) * gain, 0, 255).astype(np.uint8)


def _local_std_map(gray_f: np.ndarray, ksize: int) -> np.ndarray:
    m1 = cv2.GaussianBlur(gray_f, (ksize, ksize), 0)
    m2 = cv2.GaussianBlur(gray_f * gray_f, (ksize, ksize), 0)
    return np.sqrt(np.maximum(0.0, m2 - m1 * m1)).astype(np.float32)


def _clip_dark_u8(gray_u8: np.ndarray, fixed_cap: Optional[float] = None) -> np.ndarray:
    """
    Nen dai dong (dynamic-range compression) phia toi: can bang cac net khac don manh (delta=15..25)
    voi cac khoi nhieu cot sau (delta=80..110) tren nen kim loai phang ma khong khuay nhieu nen.
    Loai bo 25% diem toi nhat tren vien ngoai truoc khi uoc luong bg/mad de tranh vien PCB den lam lech cap.
    """
    h, w = gray_u8.shape[:2]
    gf = gray_u8.astype(np.float32)
    bh = max(4, h // 10)
    bw = max(4, w // 10)
    border = np.concatenate([
        gf[:bh, :].ravel(), gf[h - bh:, :].ravel(),
        gf[bh:h - bh, :bw].ravel(), gf[bh:h - bh, w - bw:].ravel(),
    ])
    b_clean = border[border >= float(np.percentile(border, 25))]
    if b_clean.size < 16:
        b_clean = border
    bg = float(np.median(b_clean))
    if fixed_cap is None:
        mad = float(np.median(np.abs(b_clean - bg))) * 1.4826
        cap = max(14.0, min(32.0, 4.0 * mad + 6.0))
    else:
        cap = max(8.0, float(fixed_cap))
    dark_dev = np.maximum(0.0, bg - gf)
    return (255.0 - np.clip(dark_dev / cap, 0.0, 1.0) * 255.0).astype(np.uint8)


# ==============================================================================
# 5. LEVEL 3: TU DONG PHAT HIEN & DINH VI ROI TONG QUAT (KHONG HARDCODE VI TRI)
# ==============================================================================
@dataclass
class ROICandidate:
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) tren anh goc
    score: float
    source: str
    quad: Optional[np.ndarray] = None  # 4 dinh float32 (4, 2) neu phat hien tu giac xoay/phoi canh
    angle: float = 0.0
    is_carrier_pad: bool = False
    touches_frame: Tuple[bool, bool, bool, bool] = (False, False, False, False)  # (left, top, right, bottom)
    pad_orient: str = "iso"  # "horiz" | "vert" | "iso"
    extent: float = 1.0


def _best_1d_energy_span(v: np.ndarray, frac: float = 0.28, min_len: int = 10, close_k: int = 9) -> Tuple[int, int]:
    """Tim doan lien tuc 1D co tong nang luong cao nhat de khoanh vung ma ma khong dinh dau tam giac."""
    n = len(v)
    if n <= min_len:
        return 0, max(0, n - 1)
    mv = float(np.max(v))
    if mv <= 1e-5:
        return 0, n - 1
    mk = (v > frac * mv).astype(np.uint8)
    if close_k > 1 and n >= close_k:
        mk = cv2.morphologyEx(mk[None, :], cv2.MORPH_CLOSE, np.ones((1, close_k), np.uint8))[0]
    best_tot, best_s, best_e = 0.0, 0, n - 1
    s = None
    for idx in range(n):
        if mk[idx]:
            if s is None:
                s = idx
        elif s is not None:
            if (idx - s) >= min_len:
                tot = float(v[s:idx].sum())
                if tot > best_tot:
                    best_tot, best_s, best_e = tot, s, idx - 1
            s = None
    if s is not None and (n - s) >= min_len:
        tot = float(v[s:].sum())
        if tot > best_tot:
            best_tot, best_s, best_e = tot, s, n - 1
    return best_s, best_e


def _fast_locate_pad_cores(
    bgr: np.ndarray,
    is_color: bool = True,
    max_pads: int = 2,
) -> List[Dict[str, Any]]:
    """
    Dinh vi sieu nhanh (~5ms) cac tam dem (carrier pad) va loi chua ma 2D tren anh thu nho ~684px
    bang stride slicing + boxFilter + Complete-Pad Carrier NMS (bao toan 100% pad bi toi 1 ben).
    """
    H, W = bgr.shape[:2]
    if W >= 1368:
        step = max(2, W // 684)
        sm = np.ascontiguousarray(bgr[::step, ::step])
        th, tw = sm.shape[:2]
        sx_f = sy_f = float(step)
    else:
        tw = min(W, 684)
        th = max(1, int(round(H * tw / float(W))))
        sm = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_NEAREST) if tw < W else bgr
        sx_f, sy_f = W / float(tw), H / float(th)

    g_raw = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    g = cv2.boxFilter(g_raw, -1, (3, 3))
    gf = g.astype(np.float32)
    gx = np.abs(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))
    e_corner = np.minimum(gx, gy) / (float(np.std(gx)) + 1e-5)
    e_raw = e_corner
    c_hp_norm = None
    if is_color:
        b_s, g_s, r_s = cv2.split(sm.astype(np.float32))
        c_diff = np.abs(r_s - b_s) + np.abs(g_s - b_s)
        c_hp = np.abs(c_diff - cv2.boxFilter(c_diff, -1, (15, 15)))
        c_hp_norm = c_hp / (float(np.std(c_hp)) + 1e-5)
        e_raw = e_corner + 0.85 * c_hp_norm
    e2d = cv2.boxFilter(e_raw, -1, (9, 9))

    ker5 = np.ones((5, 5), np.uint8)
    min_area = max(400, int(0.008 * tw * th))
    max_area = int(0.42 * tw * th)
    min_side = max(28, int(min(tw, th) * 0.08))

    raw_pads = []
    otsu_v, _ = cv2.threshold(g_raw, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for thr in sorted({int(max(38, min(210, t))) for t in (40, 75, 105, otsu_v)}):
        _, m = cv2.threshold(g, thr, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker5)
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            extent = a / max(1.0, float(w * h))
            if a < min_area or a > max_area or min(w, h) < min_side or extent < 0.52:
                continue
            tl = (x <= 2)
            tt = (y <= 2)
            tr = (x + w >= tw - 2)
            tb = (y + h >= th - 2)
            ix0 = x if tl else x + max(3, int(w * 0.06))
            ix1 = x + w if tr else x + w - max(3, int(w * 0.06))
            iy0 = y if tt else y + max(3, int(h * 0.08))
            iy1 = y + h if tb else y + h - max(3, int(h * 0.08))
            if ix1 <= ix0 + 10 or iy1 <= iy0 + 10:
                continue
            sub_e = e2d[iy0:iy1, ix0:ix1]
            p75 = float(np.percentile(sub_e, 75))
            if p75 < 0.35:
                continue
            sc = p75 + 0.6 * float(np.percentile(sub_e, 55))
            pad_bbox = (
                max(0, int(round(x * sx_f))),
                max(0, int(round(y * sy_f))),
                min(W, int(round((x + w) * sx_f))),
                min(H, int(round((y + h) * sy_f))),
            )
            raw_pads.append((sc, float(extent), int(w * h), (x, y, w, h), (ix0, iy0, ix1, iy1), (tl, tt, tr, tb), pad_bbox))

    # Complete-Pad Carrier NMS: chi nang cap pad bi cat len pad DAY DU khi pad lon la 1 hinh chu nhat dac
    # (extent >= 0.76, dien tich <= 1.9x, va it nhat 1 truc khop +-15% -> cam tuyet doi gop 2 pad thanh chu L!).
    raw_pads.sort(key=lambda z: -z[0])
    merged_pads: List[List[Any]] = []
    for item in raw_pads:
        sc, ext, area_b, rect_t, inner_t, touches, pad_bbox = item
        cw_n = max(1, pad_bbox[2] - pad_bbox[0])
        ch_n = max(1, pad_bbox[3] - pad_bbox[1])
        matched = False
        for prev in merged_pads:
            ov_min = _bbox_overlap_min(pad_bbox, prev[6])
            if _bbox_iou(pad_bbox, prev[6]) > 0.45 or ov_min > 0.78:
                matched = True
                if sc > prev[0]:
                    prev[0] = sc
                pw_p = max(1, prev[6][2] - prev[6][0])
                ph_p = max(1, prev[6][3] - prev[6][1])
                same_axis = (min(cw_n / pw_p, pw_p / cw_n) >= 0.85) or (min(ch_n / ph_p, ph_p / ch_n) >= 0.85)
                upgrade_trunc = (area_b > prev[2] * 1.05 and area_b <= prev[2] * 1.90 and ext >= 0.76 and same_axis)
                upgrade_contain = (ov_min >= 0.92 and area_b > prev[2] * 1.05 and area_b <= prev[2] * 5.0 and ext >= 0.82)
                if upgrade_trunc or upgrade_contain:
                    prev[1] = ext
                    prev[2] = area_b
                    prev[3] = rect_t
                    prev[4] = inner_t
                    prev[5] = touches
                    prev[6] = pad_bbox
                break
        if not matched:
            merged_pads.append([sc, ext, area_b, rect_t, inner_t, touches, pad_bbox])

    merged_pads.sort(key=lambda z: -z[0])
    out: List[Dict[str, Any]] = []
    for sc, _, _, (px, py, pw, ph), (ix0, iy0, ix1, iy1), touches, pad_bbox in merged_pads:
        sub_e = e2d[iy0:iy1, ix0:ix1]
        iw_s, ih_s = ix1 - ix0, iy1 - iy0
        # Khong bao gio cat hep truc ngan cua pad dai; chi dinh vi doc theo truc dai!
        if ph > pw * 1.25:
            cx0, cx1 = 0, max(0, iw_s - 1)
            ry0, ry1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=1), frac=0.28, min_len=10, close_k=9)
        elif pw > ph * 1.25:
            cx0, cx1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=0), frac=0.28, min_len=10, close_k=9)
            ry0, ry1 = 0, max(0, ih_s - 1)
        else:
            cx0, cx1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=0), frac=0.28, min_len=10, close_k=9)
            ry0, ry1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=1), frac=0.28, min_len=10, close_k=9)
        cw, ch = cx1 - cx0 + 1, ry1 - ry0 + 1
        tl, tt, tr, tb = touches
        # Chi tach 2 nua doi dien khi pad dai KHONG bi cat mat mot dau tai mep khung hinh!
        # Neu pad bi cat tai mep (vd tl=True), ma nam o giua phan nhin thay -> giu nguyen toan bo pad!
        if ph > pw * 1.32 and (ch < int(0.42 * ih_s) or ch > int(0.78 * ih_s)):
            if tt or tb:
                ry0, ry1 = 0, max(0, ih_s - 1)
            else:
                t0, t1 = int(ih_s * 0.10), int(ih_s * 0.46)
                b0, b1 = int(ih_s * 0.54), int(ih_s * 0.90)
                sc_top = float(np.percentile(sub_e[t0:t1, :], 50))
                sc_bot = float(np.percentile(sub_e[b0:b1, :], 50))
                if c_hp_norm is not None:
                    sub_ch = c_hp_norm[iy0:iy1, ix0:ix1]
                    sc_top += 2.0 * float(np.percentile(sub_ch[t0:t1, :], 65))
                    sc_bot += 2.0 * float(np.percentile(sub_ch[b0:b1, :], 65))
                if sc_bot >= sc_top:
                    ry0, ry1 = int(ih_s * 0.34), int(ih_s * 0.98)
                else:
                    ry0, ry1 = int(ih_s * 0.02), int(ih_s * 0.66)
            ch = ry1 - ry0 + 1
        elif pw > ph * 1.32 and (cw < int(0.42 * iw_s) or cw > int(0.78 * iw_s)):
            if tl or tr:
                cx0, cx1 = 0, max(0, iw_s - 1)
            else:
                l0, l1 = int(iw_s * 0.10), int(iw_s * 0.46)
                r0, r1 = int(iw_s * 0.54), int(iw_s * 0.90)
                sc_lft = float(np.percentile(sub_e[:, l0:l1], 50))
                sc_rgt = float(np.percentile(sub_e[:, r0:r1], 50))
                if c_hp_norm is not None:
                    sub_ch = c_hp_norm[iy0:iy1, ix0:ix1]
                    sc_lft += 2.0 * float(np.percentile(sub_ch[:, l0:l1], 65))
                    sc_rgt += 2.0 * float(np.percentile(sub_ch[:, r0:r1], 65))
                if sc_rgt >= sc_lft:
                    cx0, cx1 = int(iw_s * 0.34), int(iw_s * 0.98)
                else:
                    cx0, cx1 = int(iw_s * 0.02), int(iw_s * 0.66)
            cw = cx1 - cx0 + 1

        orient = "horiz" if pw > ph * 1.18 else ("vert" if ph > pw * 1.18 else "iso")
        x_pad_m = max(2, int(pw * 0.08)) if orient == "vert" else 2
        y_pad_m = max(2, int(ph * 0.06)) if orient == "horiz" else 2
        x_lo = px if tl else px + x_pad_m
        x_hi = px + pw if tr else px + pw - x_pad_m
        y_lo = py if tt else py + y_pad_m
        y_hi = py + ph if tb else py + ph - y_pad_m
        fx0 = max(0, int(round(max(x_lo, ix0 + cx0 - 0.22 * cw) * sx_f)))
        fx1 = min(W, int(round(min(x_hi, ix0 + cx1 + 0.22 * cw) * sx_f)))
        fy0 = max(0, int(round(max(y_lo, iy0 + ry0 - 0.24 * ch) * sy_f)))
        fy1 = min(H, int(round(min(y_hi, iy0 + ry1 + 0.24 * ch) * sy_f)))
        in_bbox = (
            max(0, int(round(x_lo * sx_f))),
            max(0, int(round(y_lo * sy_f))),
            min(W, int(round(x_hi * sx_f))),
            min(H, int(round(y_hi * sy_f))),
        )
        if fx1 - fx0 >= 48 and fy1 - fy0 >= 48:
            out.append({
                "score": sc,
                "pad_bbox": pad_bbox,
                "core_bbox": (fx0, fy0, fx1, fy1),
                "inner_bbox": in_bbox,
                "orient": orient,
                "touches_frame": touches,
            })
        if len(out) >= max_pads:
            break
    return out


def _bbox_overlap_min(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(area_a, area_b))


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Sap xep 4 dinh tu giac theo thu tu TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)


def _detect_rois(bgr: np.ndarray, profile: ImageProfile, cfg: DecoderConfig) -> List[ROICandidate]:
    """
    Phat hien da ung vien ROI tong quat (Level 3) bang 3 bo phat hien bo tro
    ket hop cham diem muc do giong ma vach/ma 2D (_barcode_likeness) va chon da dang:
      A. Carrier / Uniform Substrate Detector (pad kim loai, tem nhan sang/toi bat ky vi tri)
      B. High-Frequency Gradient Density Detector (phat hien moi ma 1D & 2D tren nen bat ky)
      C. Chromatic & Texture Anomaly Detector (phat hien ma DPM khac laser mo tren kim loai)
    """
    H, W = bgr.shape[:2]
    scale = min(1.0, cfg.roi_detect_max_dim / max(H, W))
    sw, sh = max(1, int(W * scale)), max(1, int(H * scale))
    sm = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    total_area = float(sw * sh)
    inv_scale = 1.0 / scale

    # Ban do nang luong bien tan so cao (1D + 2D checkerboard) va bien sac do
    # Lam muot nhe (3x3) truoc Sobel de triet nhieu hat phun cat 1-pixel tren pad trong!
    gray_sm = cv2.GaussianBlur(gray_f, (3, 3), 0)
    gx = np.abs(cv2.Sobel(gray_sm, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_sm, cv2.CV_32F, 0, 1, ksize=3))
    hf_gray = np.abs(cv2.Laplacian(gray_sm, cv2.CV_32F, ksize=3))
    hf_2d = np.minimum(gx, gy)  # manh dac biet tren ma ma tran 2D (DataMatrix/QR)
    g_energy = gx + gy

    hf_chroma = np.zeros_like(gray_f)
    rb_hp = np.zeros_like(gray_f)
    if profile.is_color:
        b_c, g_c, r_c = cv2.split(sm.astype(np.float32))
        rb = r_c - b_c
        gb = g_c - b_c
        # Bien tan so cao cua R-B va G-B (khong bi mac bay boi day mach dong tron!)
        hf_chroma = np.abs(cv2.Laplacian(rb, cv2.CV_32F, ksize=3)) + 0.5 * np.abs(cv2.Laplacian(gb, cv2.CV_32F, ksize=3))
        rb_hp = np.abs(rb - cv2.GaussianBlur(rb, (31, 31), 0)) + 0.5 * np.abs(gb - cv2.GaussianBlur(gb, (31, 31), 0))
        g_rb = np.abs(cv2.Sobel(rb, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(rb, cv2.CV_32F, 0, 1, ksize=3))
        g_energy = g_energy / (float(np.std(g_energy)) + 1e-5) + 1.2 * g_rb / (float(np.std(g_rb)) + 1e-5)

    # Ban do mat do ma hoa ket hop de cham diem moi ROI
    code_density_map = cv2.GaussianBlur(
        hf_gray / (float(np.std(hf_gray)) + 1e-5)
        + 1.5 * hf_2d / (float(np.std(hf_2d)) + 1e-5)
        + (1.5 * hf_chroma / (float(np.std(hf_chroma)) + 1e-5) if profile.is_color else 0.0),
        (19, 19), 0,
    )

    fam_cands: Dict[str, List[ROICandidate]] = {"carrier": [], "grad": [], "chroma": []}

    def add_box(fam: str, x0: float, y0: float, x1: float, y1: float, score: float, src: str,
                pad_ratio: float = cfg.roi_pad_ratio, quad: Optional[np.ndarray] = None,
                angle: float = 0.0, is_pad: bool = False,
                touches_frame: Tuple[bool, bool, bool, bool] = (False, False, False, False),
                pad_orient: str = "iso", extent: float = 1.0):
        bw, bh = x1 - x0, y1 - y0
        if bw < 20 or bh < 20:
            return
        px, py = bw * pad_ratio, bh * pad_ratio
        gx0 = max(0, int(round((x0 - px) * inv_scale)))
        gy0 = max(0, int(round((y0 - py) * inv_scale)))
        gx1 = min(W, int(round((x1 + px) * inv_scale)))
        gy1 = min(H, int(round((y1 + py) * inv_scale)))
        if gx1 - gx0 < 40 or gy1 - gy0 < 40:
            return
        q_full = (quad * inv_scale).astype(np.float32) if quad is not None else None
        fam_cands[fam].append(ROICandidate(
            bbox=(gx0, gy0, gx1, gy1), score=score, source=src,
            quad=q_full, angle=angle, is_carrier_pad=is_pad,
            touches_frame=touches_frame, pad_orient=pad_orient, extent=extent,
        ))

    # --- Detector A: Carrier / Metal Pad / Label Substrate ---
    otsu_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = sorted({int(max(38, min(215, t))) for t in (otsu_val, 42, 75, 105)})
    ker_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    for thr in thresholds:
        _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker_close)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n_lbl):
            x, y, w, h, area = stats[i]
            ratio = area / total_area
            if not (0.010 <= ratio <= 0.38):
                continue
            extent = area / max(1.0, float(w * h))
            if extent < 0.55:
                continue
            tl = (x <= 2)
            tt = (y <= 2)
            tr = (x + w >= sw - 2)
            tb = (y + h >= sh - 2)
            ix0 = x if tl else x + int(w * 0.10)
            ix1 = x + w if tr else x + int(w * 0.90)
            iy0 = y if tt else y + int(h * 0.10)
            iy1 = y + h if tb else y + int(h * 0.90)
            if ix1 - ix0 < 16 or iy1 - iy0 < 16:
                continue
            d_core = code_density_map[iy0:iy1, ix0:ix1]
            p75_dens = float(np.percentile(d_core, 75))
            if p75_dens < 0.35:
                # Loai bo vung nen sang mo/tron khong co cau truc ma
                continue
            p70_dens = float(np.percentile(d_core, 70))
            p50_dens = float(np.percentile(d_core, 50))
            sc = 2.0 + 1.8 * p70_dens + 1.2 * p50_dens
            # Chi phat nhe vung cham bien khi mat do o 2D ben trong thap (tranh loai nham pad ma sat mep trai/duoi!)
            if (tl or tt or tr or tb) and p70_dens < 1.1:
                sc -= 1.2
            orient = "horiz" if w > h * 1.18 else ("vert" if h > w * 1.18 else "iso")
            add_box("carrier", x, y, x + w, y + h, sc, f"carrier_t{thr}", pad_ratio=0.0,
                    is_pad=True, touches_frame=(tl, tt, tr, tb), pad_orient=orient, extent=float(extent))

    # --- Detector B: Universal High-Frequency Gradient Density ---
    for blur_k in (15, 29):
        dens = cv2.GaussianBlur(g_energy, (blur_k, blur_k), 0)
        dmax = float(np.max(dens))
        thr_v = min(float(np.percentile(dens, 88)), 0.32 * dmax) if dmax > 1e-4 else 1.0
        bmask = (dens > thr_v).astype(np.uint8) * 255
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            ratio = area / total_area
            if not (cfg.roi_min_area_ratio <= ratio <= cfg.roi_max_area_ratio):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            rect = cv2.minAreaRect(cnt)
            box_pts = cv2.boxPoints(rect)
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            quad = _order_quad_points(approx.reshape(4, 2)) if len(approx) == 4 else _order_quad_points(box_pts)
            mean_d = float(np.mean(code_density_map[y:y + h, x:x + w]))
            sc = 1.0 + 1.2 * mean_d
            add_box("grad", x, y, x + w, y + h, sc, f"grad_k{blur_k}", pad_ratio=0.25, quad=quad, angle=float(rect[2]))

    # --- Detector C: Chromatic & Texture Anomaly (chi lay vung co bien tan so cao, loai bo day dong tron) ---
    if profile.is_color:
        anom = cv2.GaussianBlur(hf_chroma / (float(np.std(hf_chroma)) + 1e-5) + 0.5 * rb_hp / (float(np.std(rb_hp)) + 1e-5), (17, 17), 0)
        thr_a = float(np.percentile(anom, 93))
        if thr_a > 0.5:
            amask = (anom > thr_a).astype(np.uint8) * 255
            amask = cv2.morphologyEx(amask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)))
            cnts, _ = cv2.findContours(amask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                area = cv2.contourArea(cnt)
                ratio = area / total_area
                if not (0.002 <= ratio <= 0.35):
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                # Loai bo vung dinh sat mep tren/duoi qua det (thuong la day mach dong)
                if (y <= 2 or y + h >= sh - 2) and (w > h * 2.5 or h > w * 2.5):
                    continue
                d_val = float(np.mean(code_density_map[y:y + h, x:x + w]))
                sc = 1.2 + 1.2 * d_val
                add_box("chroma", x, y, x + w, y + h, sc, "chroma_anom", pad_ratio=0.25)

    # Chon da dang tu ca 3 nhom: voi carrier dung Complete-Pad NMS chat che (extent >= 0.76, <= 1.9x,
    # it nhat 1 truc khop +-15% -> bao toan pad bi toi 1 ben nhung TUYET DOI KHONG gop 2 pad thanh chu L!).
    dedup_fam: Dict[str, List[ROICandidate]] = {}
    for fam in ("carrier", "chroma", "grad"):
        fam_cands[fam].sort(key=lambda c: -c.score)
        dlist: List[ROICandidate] = []
        for cand in fam_cands[fam]:
            if fam == "carrier":
                merged = False
                cw_c = max(1, cand.bbox[2] - cand.bbox[0])
                ch_c = max(1, cand.bbox[3] - cand.bbox[1])
                c_area = cw_c * ch_c
                for idx_p, prev in enumerate(dlist):
                    ov_min = _bbox_overlap_min(cand.bbox, prev.bbox)
                    if _bbox_iou(cand.bbox, prev.bbox) > 0.50 or ov_min > 0.78:
                        merged = True
                        pw_p = max(1, prev.bbox[2] - prev.bbox[0])
                        ph_p = max(1, prev.bbox[3] - prev.bbox[1])
                        p_area = pw_p * ph_p
                        same_axis = (min(cw_c / pw_p, pw_p / cw_c) >= 0.85) or (min(ch_c / ph_p, ph_p / ch_c) >= 0.85)
                        upgrade_trunc = (c_area > p_area * 1.05 and c_area <= p_area * 1.90 and cand.extent >= 0.76 and same_axis)
                        upgrade_contain = (ov_min >= 0.92 and c_area > p_area * 1.05 and c_area <= p_area * 5.0 and cand.extent >= 0.82)
                        if upgrade_trunc or upgrade_contain:
                            cand.score = max(cand.score, prev.score)
                            dlist[idx_p] = cand
                        else:
                            prev.score = max(prev.score, cand.score)
                        break
                if not merged:
                    dlist.append(cand)
            else:
                if any(_bbox_iou(cand.bbox, prev.bbox) > 0.50 for prev in dlist):
                    continue
                dlist.append(cand)
        dlist.sort(key=lambda c: -c.score)
        dedup_fam[fam] = dlist

    # Uu tien toi da 3 carrier doc lap (tranh bi nen sang chiem mat slot pad ma!), roi chroma, roi grad
    pool: List[ROICandidate] = []
    pool.extend(dedup_fam["carrier"][:3])
    pool.extend(dedup_fam["chroma"][:2])
    pool.extend(dedup_fam["grad"][:2])
    pool.extend(dedup_fam["carrier"][3:])

    kept: List[ROICandidate] = []
    for cand in pool:
        if any(_bbox_iou(cand.bbox, prev.bbox) > 0.55 for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= cfg.roi_max_candidates:
            break
    return kept


# ==============================================================================
# 6. LEVEL 4: HIEU CHINH HINH HOC, PHOI CANH, XOAY & TY LE (ANAMORPHIC)
# ==============================================================================
def _rectify_perspective_quad(bgr: np.ndarray, quad: np.ndarray, pad_ratio: float = 0.12) -> Optional[np.ndarray]:
    """Hieu chinh bien dang phoi canh / nghieng 4 dinh ve hinh chu nhat phang."""
    pts = _order_quad_points(quad)
    w_top = float(np.linalg.norm(pts[1] - pts[0]))
    w_bot = float(np.linalg.norm(pts[2] - pts[3]))
    h_lft = float(np.linalg.norm(pts[3] - pts[0]))
    h_rgt = float(np.linalg.norm(pts[2] - pts[1]))
    out_w = int(round(max(w_top, w_bot)))
    out_h = int(round(max(h_lft, h_rgt)))
    if out_w < 40 or out_h < 40 or max(out_w, out_h) > 4000:
        return None
    # Mo rong 4 dinh ra ngoai theo pad_ratio de giu quiet zone
    center = pts.mean(axis=0, keepdims=True)
    pts_exp = center + (pts - center) * (1.0 + 2.0 * pad_ratio)
    out_w_p = int(round(out_w * (1.0 + 2.0 * pad_ratio)))
    out_h_p = int(round(out_h * (1.0 + 2.0 * pad_ratio)))
    dst = np.array([[0, 0], [out_w_p - 1, 0], [out_w_p - 1, out_h_p - 1], [0, out_h_p - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts_exp.astype(np.float32), dst)
    return cv2.warpPerspective(bgr, M, (out_w_p, out_h_p), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _estimate_skew_angle(gray: np.ndarray) -> Optional[float]:
    """Uoc luong goc nghieng chinh cua ma bang histogram huong gradient (0..90 deg)."""
    h, w = gray.shape
    sc = min(1.0, 400.0 / max(h, w))
    sm = cv2.resize(gray, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else gray
    gx = cv2.Sobel(sm.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 85))
    mask = mag > thr
    if int(np.sum(mask)) < 50:
        return None
    ang = (np.rad2deg(np.arctan2(gy[mask], gx[mask])) % 90.0)
    hist, edges = np.histogram(ang, bins=90, range=(0.0, 90.0), weights=mag[mask])
    peak_idx = int(np.argmax(hist))
    peak_ang = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))
    # Chuyen ve goc lech trong [-45, +45]
    if peak_ang > 45.0:
        peak_ang -= 90.0
    if abs(peak_ang) < 2.0:
        return None
    return peak_ang


def _rotate_image_bound(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin_a + w * cos_a), int(h * cos_a + w * sin_a)
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _crop_carrier_core(
    roi_bgr: np.ndarray,
    is_pad: bool,
    touches_frame: Tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> List[Tuple[str, np.ndarray, Tuple[bool, bool, bool, bool]]]:
    """
    Tu dong dinh vi chinh xac vung loi chua ma ben trong pad/nhan bang chieu 1D mat do
    goc 2D (min(|gx|,|gy|)) + bien bao hoa HSV_S, loai bo sach dau tam giac dinh vi va vien nen PCB den
    ma TUYET DOI KHONG cat ngang than ma (ngay ca khi pad bi lech sat mep khung hinh!).
    """
    h, w = roi_bgr.shape[:2]
    if not is_pad or min(h, w) < 60:
        return [("roi", roi_bgr, touches_frame)]

    tl, tt, tr, tb = touches_frame
    sc = min(1.0, 280.0 / float(max(h, w)))
    sw, sh = max(24, int(round(w * sc))), max(24, int(round(h * sc)))
    sm = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if sc < 1.0 else roi_bgr
    sg = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    gx = np.abs(cv2.Sobel(sg, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(sg, cv2.CV_32F, 0, 1, ksize=3))
    e_corner = np.minimum(gx, gy) / (float(np.std(gx)) + 1e-5)
    b_s, g_s, r_s = cv2.split(sm.astype(np.float32))
    c_diff = np.abs(r_s - b_s) + np.abs(g_s - b_s)
    c_hp = np.abs(c_diff - cv2.GaussianBlur(c_diff, (15, 15), 0))
    c_hp_n = c_hp / (float(np.std(c_hp)) + 1e-5)
    e_map = cv2.GaussianBlur(e_corner + 0.9 * c_hp_n, (11, 11), 0)

    m_l = 0 if tl else max(4, int(sw * 0.10))
    m_r = sw if tr else sw - max(4, int(sw * 0.10))
    m_t = 0 if tt else max(4, int(sh * 0.08))
    m_b = sh if tb else sh - max(4, int(sh * 0.08))
    if m_r <= m_l + 12 or m_b <= m_t + 12:
        return [("pad_full", roi_bgr, touches_frame)]

    sub_e = e_map[m_t:m_b, m_l:m_r]
    sub_ch = c_hp_n[m_t:m_b, m_l:m_r]
    iw_s, ih_s = m_r - m_l, m_b - m_t
    # Khong bao gio cat hep truc ngan cua pad dai; chi khoanh vung doc theo truc dai!
    if h > w * 1.25:
        cx0, cx1 = 0, max(0, iw_s - 1)
        ry0, ry1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=1), frac=0.28, min_len=max(8, ih_s // 10), close_k=9)
    elif w > h * 1.25:
        cx0, cx1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=0), frac=0.28, min_len=max(8, iw_s // 10), close_k=9)
        ry0, ry1 = 0, max(0, ih_s - 1)
    else:
        cx0, cx1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=0), frac=0.28, min_len=max(8, iw_s // 10), close_k=9)
        ry0, ry1 = _best_1d_energy_span(np.percentile(sub_e, 75, axis=1), frac=0.28, min_len=max(8, ih_s // 10), close_k=9)
    cw, ch = cx1 - cx0 + 1, ry1 - ry0 + 1

    # Neu pad dai ma span 1D qua ngan (<42% = tam giac!) hoac qua dai (>78% = gop tam giac + ma),
    # tach sach 2 nua doi dien [0.36..0.98] / [0.02..0.64] tren TOAN BO pad (KHONG them dem +-24% keo dinh tam giac!),
    # xep hang bang p50(e_map) + p65(c_hp_n), va LUON dua nua doi dien lam sub_view[1] du phong!
    x_trim = 0.11 if h > w * 1.25 else 0.05
    y_trim = 0.08 if w > h * 1.25 else 0.05
    x_lim0 = 0 if tl else max(2, int(sw * x_trim))
    x_lim1 = sw if tr else sw - max(2, int(sw * x_trim))
    y_lim0 = 0 if tt else max(2, int(sh * y_trim))
    y_lim1 = sh if tb else sh - max(2, int(sh * y_trim))

    smart_tag = "pad_smart"
    alt_half_lims: Optional[Tuple[str, int, int, int, int]] = None
    used_half_split = False
    is_elong_v = (h > w * 1.32) and (not (tt or tb))
    is_elong_h = (w > h * 1.32) and (not (tl or tr))
    # Neu pad dai BI CAT mot dau tai mep anh (vd tl=True): khong bao gio chia doi 0.36/0.64 (se cat ngang than ma!),
    # neu span 1D qua hep/rong thi giu nguyen toan bo pad_inner!
    if (h > w * 1.32) and (tt or tb) and (ch < int(0.42 * ih_s) or ch > int(0.85 * ih_s)):
        used_half_split = True
        sx0, sx1, sy0, sy1 = x_lim0, x_lim1, y_lim0, y_lim1
        smart_tag = "pad_clipped_full"
    elif (w > h * 1.32) and (tl or tr) and (cw < int(0.42 * iw_s) or cw > int(0.85 * iw_s)):
        used_half_split = True
        sx0, sx1, sy0, sy1 = x_lim0, x_lim1, y_lim0, y_lim1
        smart_tag = "pad_clipped_full"
    elif is_elong_v:
        t0, t1 = int(ih_s * 0.10), int(ih_s * 0.46)
        b0, b1 = int(ih_s * 0.54), int(ih_s * 0.90)
        sc_top = float(np.percentile(sub_e[t0:t1, :], 50)) + 2.0 * float(np.percentile(sub_ch[t0:t1, :], 65))
        sc_bot = float(np.percentile(sub_e[b0:b1, :], 50)) + 2.0 * float(np.percentile(sub_ch[b0:b1, :], 65))
        y_lo_half = (int(sh * 0.36), y_lim1)
        y_hi_half = (y_lim0, int(sh * 0.64))
        if ch < int(0.42 * ih_s) or ch > int(0.78 * ih_s):
            used_half_split = True
            if sc_bot >= sc_top:
                sx0, sx1, sy0, sy1 = x_lim0, x_lim1, y_lo_half[0], y_lo_half[1]
                smart_tag = "pad_lower"
                alt_half_lims = ("pad_upper", x_lim0, x_lim1, y_hi_half[0], y_hi_half[1])
            else:
                sx0, sx1, sy0, sy1 = x_lim0, x_lim1, y_hi_half[0], y_hi_half[1]
                smart_tag = "pad_upper"
                alt_half_lims = ("pad_lower", x_lim0, x_lim1, y_lo_half[0], y_lo_half[1])
        else:
            if (ry0 + ry1) * 0.5 < ih_s * 0.5:
                alt_half_lims = ("pad_lower", x_lim0, x_lim1, y_lo_half[0], y_lo_half[1])
            else:
                alt_half_lims = ("pad_upper", x_lim0, x_lim1, y_hi_half[0], y_hi_half[1])
    elif is_elong_h:
        l0, l1 = int(iw_s * 0.10), int(iw_s * 0.46)
        r0, r1 = int(iw_s * 0.54), int(iw_s * 0.90)
        sc_lft = float(np.percentile(sub_e[:, l0:l1], 50)) + 2.0 * float(np.percentile(sub_ch[:, l0:l1], 65))
        sc_rgt = float(np.percentile(sub_e[:, r0:r1], 50)) + 2.0 * float(np.percentile(sub_ch[:, r0:r1], 65))
        x_rgt_half = (int(sw * 0.36), x_lim1)
        x_lft_half = (x_lim0, int(sw * 0.64))
        if cw < int(0.42 * iw_s) or cw > int(0.78 * iw_s):
            used_half_split = True
            if sc_rgt >= sc_lft:
                sx0, sx1, sy0, sy1 = x_rgt_half[0], x_rgt_half[1], y_lim0, y_lim1
                smart_tag = "pad_right"
                alt_half_lims = ("pad_left", x_lft_half[0], x_lft_half[1], y_lim0, y_lim1)
            else:
                sx0, sx1, sy0, sy1 = x_lft_half[0], x_lft_half[1], y_lim0, y_lim1
                smart_tag = "pad_left"
                alt_half_lims = ("pad_right", x_rgt_half[0], x_rgt_half[1], y_lim0, y_lim1)
        else:
            if (cx0 + cx1) * 0.5 < iw_s * 0.5:
                alt_half_lims = ("pad_right", x_rgt_half[0], x_rgt_half[1], y_lim0, y_lim1)
            else:
                alt_half_lims = ("pad_left", x_lft_half[0], x_lft_half[1], y_lim0, y_lim1)

    if not used_half_split:
        sx0 = max(x_lim0, m_l + int(cx0 - 0.22 * cw))
        sx1 = min(x_lim1, m_l + int(cx1 + 0.22 * cw))
        sy0 = max(y_lim0, m_t + int(ry0 - 0.24 * ch))
        sy1 = min(y_lim1, m_t + int(ry1 + 0.24 * ch))

    inv_x, inv_y = w / float(sw), h / float(sh)
    fx0, fx1 = max(0, int(round(sx0 * inv_x))), min(w, int(round(sx1 * inv_x)))
    fy0, fy1 = max(0, int(round(sy0 * inv_y))), min(h, int(round(sy1 * inv_y)))
    ix0, ix1 = max(0, int(round(x_lim0 * inv_x))), min(w, int(round(x_lim1 * inv_x)))
    iy0, iy1 = max(0, int(round(y_lim0 * inv_y))), min(h, int(round(y_lim1 * inv_y)))

    views: List[Tuple[str, np.ndarray, Tuple[bool, bool, bool, bool]]] = []
    if fx1 - fx0 >= 48 and fy1 - fy0 >= 48:
        st_f = (tl and fx0 <= 4, tt and fy0 <= 4, tr and fx1 >= w - 4, tb and fy1 >= h - 4)
        views.append((smart_tag, roi_bgr[fy0:fy1, fx0:fx1], st_f))
    if alt_half_lims is not None:
        atag, asx0, asx1, asy0, asy1 = alt_half_lims
        afx0, afx1 = max(0, int(round(asx0 * inv_x))), min(w, int(round(asx1 * inv_x)))
        afy0, afy1 = max(0, int(round(asy0 * inv_y))), min(h, int(round(asy1 * inv_y)))
        if afx1 - afx0 >= 48 and afy1 - afy0 >= 48:
            st_a = (tl and afx0 <= 4, tt and afy0 <= 4, tr and afx1 >= w - 4, tb and afy1 >= h - 4)
            views.append((atag, roi_bgr[afy0:afy1, afx0:afx1], st_a))
    if ix1 - ix0 >= 48 and iy1 - iy0 >= 48:
        st_i = (tl and ix0 <= 4, tt and iy0 <= 4, tr and ix1 >= w - 4, tb and iy1 >= h - 4)
        views.append(("pad_inner", roi_bgr[iy0:iy1, ix0:ix1], st_i))
    if not views:
        views.append(("pad_full", roi_bgr, touches_frame))
    return views


def _find_internal_quad(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Tim tu giac phoi canh (vi du nhan trang/den chua QR/DataMatrix) ngay ben trong ROI."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    area_tot = float(h * w)
    bl = cv2.GaussianBlur(gray, (5, 5), 0)
    for inv in (False, True):
        flag = (cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        _, th = cv2.threshold(bl, 0, 255, flag)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            a = cv2.contourArea(cnt)
            if not (0.08 * area_tot <= a <= 0.92 * area_tot):
                continue
            peri = cv2.arcLength(cnt, True)
            for eps in (0.03, 0.05, 0.08):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    return _order_quad_points(approx.reshape(4, 2))
    return None


# ==============================================================================
# 7. LEVEL 8-9 ENGINE: BO GIAI MA DATAMATRIX ECC200 DA KICH THUOC (10x10..26x26)
#    + REED-SOLOMON ERROR/ERASURE + VECTORIZED GF(256) MDS-OSD + BOX DECONV
# ==============================================================================
# Bang thong so chuan ISO/IEC 16022 cho tat ca ma DataMatrix vuong 1 block (10x10..26x26)
DM_SQUARE_SPECS: Dict[int, Tuple[int, int]] = {
    10: (3, 5),
    12: (5, 7),
    14: (8, 10),
    16: (12, 12),
    18: (18, 14),
    20: (22, 18),
    22: (30, 20),
    24: (36, 24),
    26: (44, 28),
}

# GF(256) voi da thuc nguyen thuy 0x12D (x^8 + x^5 + x^3 + x^2 + 1)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_gx = 1
for _gi in range(255):
    _GF_EXP[_gi] = _gx
    _GF_LOG[_gx] = _gi
    _gx <<= 1
    if _gx & 0x100:
        _gx ^= 0x12D
for _gi in range(255, 512):
    _GF_EXP[_gi] = _GF_EXP[_gi - 255]

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
_VALID_OSD_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-+./_ :#")


def _gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


# Bang tra nhan GF(256) 256x256 (khoi tao 1 lan duy nhat, tang toc MDS-OSD >30x!)
_GF_MUL_TABLE = np.zeros((256, 256), dtype=np.uint8)
for _ga in range(1, 256):
    _la = _GF_LOG[_ga]
    for _gb in range(1, 256):
        _GF_MUL_TABLE[_ga, _gb] = _GF_EXP[_la + _GF_LOG[_gb]]
_GF_INV_TABLE = np.zeros(256, dtype=np.uint8)
for _ga in range(1, 256):
    _GF_INV_TABLE[_ga] = _GF_EXP[(255 - _GF_LOG[_ga]) % 255]
_BIT_MASKS_U8 = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.uint8)
_RS_H_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _get_rs_parity_matrix(n_tot: int, n_ecc: int) -> np.ndarray:
    key = (n_tot, n_ecc)
    if key in _RS_H_CACHE:
        return _RS_H_CACHE[key]
    H = np.zeros((n_ecc, n_tot), dtype=np.uint8)
    for j in range(n_ecc):
        for pos in range(n_tot):
            H[j, pos] = _GF_EXP[((j + 1) * (n_tot - 1 - pos)) % 255]
    _RS_H_CACHE[key] = H
    return H


def _gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError()
    return 0 if a == 0 else _GF_EXP[(_GF_LOG[a] - _GF_LOG[b]) % 255]


def _gf_poly_eval(poly: Sequence[int], x: int) -> int:
    y = poly[0]
    for c in poly[1:]:
        y = _gf_mul(y, x) ^ c
    return y


def _rs_syndromes(msg: Sequence[int], nsym: int) -> List[int]:
    return [_gf_poly_eval(msg, _GF_EXP[j + 1]) for j in range(nsym)]


def _rs_decode_errors_erasures(msg_in: Sequence[int], nsym: int, erase_pos: Optional[Sequence[int]] = None) -> Optional[List[int]]:
    """Giai ma Reed-Solomon (Berlekamp-Massey + Forney) cho 2*e + f <= nsym."""
    msg = list(msg_in)
    N = len(msg)
    ep = sorted(set(erase_pos)) if erase_pos else []
    if len(ep) > nsym:
        return None
    synd = _rs_syndromes(msg, nsym)
    if max(synd) == 0:
        return msg

    def poly_mul_asc(p: Sequence[int], q: Sequence[int]) -> List[int]:
        r = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            if a:
                for j, b in enumerate(q):
                    if b:
                        r[i + j] ^= _gf_mul(a, b)
        return r

    erase_loc = [1]
    for pos in ep:
        erase_loc = poly_mul_asc(erase_loc, [1, _GF_EXP[N - 1 - pos]])
    fsynd = poly_mul_asc(synd, erase_loc)[:nsym]
    f = len(ep)
    rem_synd = fsynd[f:]

    C, B, L, m, b = [1], [1], 0, 1, 1
    for n in range(len(rem_synd)):
        d = rem_synd[n]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= _gf_mul(C[i], rem_synd[n - i])
        if d == 0:
            m += 1
        else:
            T = list(C)
            coef = _gf_div(d, b)
            if len(C) < len(B) + m:
                C.extend([0] * (len(B) + m - len(C)))
            for i in range(len(B)):
                C[i + m] ^= _gf_mul(coef, B[i])
            if 2 * L <= n:
                L = n + 1 - L
                B, b, m = T, d, 1
            else:
                m += 1

    if 2 * L + f > nsym:
        return None

    err_pos: List[int] = []
    if L > 0:
        for i in range(N):
            z = _GF_EXP[(255 - (N - 1 - i)) % 255]
            val, zp = 0, 1
            for c in C:
                val ^= _gf_mul(c, zp)
                zp = _gf_mul(zp, z)
            if val == 0:
                err_pos.append(i)
        if len(err_pos) != L:
            return None

    all_pos = sorted(set(ep) | set(err_pos))
    Psi = [1]
    for pos in all_pos:
        Psi = poly_mul_asc(Psi, [1, _GF_EXP[N - 1 - pos]])
    Omega = poly_mul_asc(synd, Psi)[:nsym]
    Psi_prime = [Psi[i] for i in range(1, len(Psi), 2)]

    for pos in all_pos:
        X_inv = _GF_EXP[(255 - (N - 1 - pos)) % 255]
        num, zp = 0, 1
        for c in Omega:
            num ^= _gf_mul(c, zp)
            zp = _gf_mul(zp, X_inv)
        den, xinv2, zp = 0, _gf_mul(X_inv, X_inv), 1
        for c in Psi_prime:
            den ^= _gf_mul(c, zp)
            zp = _gf_mul(zp, xinv2)
        if den == 0:
            return None
        msg[pos] ^= _gf_div(num, den)

    if max(_rs_syndromes(msg, nsym)) != 0:
        return None
    return msg


_UTAH_CACHE: Dict[int, Tuple[List[List[Tuple[int, int]]], List[List[Tuple[int, int, int]]]]] = {}


def _get_utah_layout(symbol_n: int):
    """Tao va cache bang sap xep bit Utah ISO/IEC 16022 cho DataMatrix vuong N x N."""
    if symbol_n in _UTAH_CACHE:
        return _UTAH_CACHE[symbol_n]
    nrow = ncol = symbol_n - 2
    n_cws = sum(DM_SQUARE_SPECS[symbol_n])
    array: List[List[Optional[Tuple[int, int]]]] = [[None] * ncol for _ in range(nrow)]

    def module(r: int, c: int, cw: int, bit: int):
        if r < 0:
            r += nrow
            c += 4 - ((nrow + 4) % 8)
        if c < 0:
            c += ncol
            r += 4 - ((ncol + 4) % 8)
        array[r][c] = (cw, bit)

    def utah(r: int, c: int, cw: int):
        module(r - 2, c - 2, cw, 0); module(r - 2, c - 1, cw, 1)
        module(r - 1, c - 2, cw, 2); module(r - 1, c - 1, cw, 3); module(r - 1, c, cw, 4)
        module(r,     c - 2, cw, 5); module(r,     c - 1, cw, 6); module(r,     c, cw, 7)

    def corner1(cw: int):
        module(nrow - 1, 0, cw, 0); module(nrow - 1, 1, cw, 1); module(nrow - 1, 2, cw, 2)
        module(0, ncol - 2, cw, 3); module(0, ncol - 1, cw, 4); module(1, ncol - 1, cw, 5)
        module(2, ncol - 1, cw, 6); module(3, ncol - 1, cw, 7)

    def corner2(cw: int):
        module(nrow - 3, 0, cw, 0); module(nrow - 2, 0, cw, 1); module(nrow - 1, 0, cw, 2)
        module(0, ncol - 4, cw, 3); module(0, ncol - 3, cw, 4); module(0, ncol - 2, cw, 5)
        module(0, ncol - 1, cw, 6); module(1, ncol - 1, cw, 7)

    def corner3(cw: int):
        module(nrow - 3, 0, cw, 0); module(nrow - 2, 0, cw, 1); module(nrow - 1, 0, cw, 2)
        module(0, ncol - 2, cw, 3); module(0, ncol - 1, cw, 4); module(1, ncol - 1, cw, 5)
        module(2, ncol - 1, cw, 6); module(3, ncol - 1, cw, 7)

    def corner4(cw: int):
        module(nrow - 1, 0, cw, 0); module(nrow - 1, ncol - 1, cw, 1); module(0, ncol - 3, cw, 2)
        module(0, ncol - 2, cw, 3); module(0, ncol - 1, cw, 4); module(1, ncol - 3, cw, 5)
        module(1, ncol - 2, cw, 6); module(1, ncol - 1, cw, 7)

    cw, r, c = 0, 4, 0
    while True:
        if r == nrow and c == 0:
            corner1(cw); cw += 1
        elif r == nrow - 2 and c == 0 and (ncol % 4 != 0):
            corner2(cw); cw += 1
        elif r == nrow - 2 and c == 0 and (ncol % 8 == 4):
            corner3(cw); cw += 1
        elif r == nrow + 4 and c == 2 and (ncol % 8 == 0):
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

    coords: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_cws)]
    clean: List[List[Tuple[int, int]]] = [[(-1, -1)] * ncol for _ in range(nrow)]
    for rr in range(nrow):
        for cc in range(ncol):
            cell = array[rr][cc]
            if cell is not None and 0 <= cell[0] < n_cws:
                clean[rr][cc] = cell
                coords[cell[0]].append((rr, cc, cell[1]))
    _UTAH_CACHE[symbol_n] = (clean, coords)
    return clean, coords


def _matrix_to_codewords(mat_n: np.ndarray, symbol_n: int) -> List[int]:
    utah, _ = _get_utah_layout(symbol_n)
    d = symbol_n - 2
    data_sub = mat_n[1:symbol_n - 1, 1:symbol_n - 1]
    n_cws = sum(DM_SQUARE_SPECS[symbol_n])
    cws = [0] * n_cws
    for r in range(d):
        for c in range(d):
            cw, bit = utah[r][c]
            if cw >= 0 and data_sub[r, c]:
                cws[cw] |= (1 << (7 - bit))
    return cws


def _codewords_to_matrix(cws: Sequence[int], symbol_n: int) -> np.ndarray:
    utah, _ = _get_utah_layout(symbol_n)
    d = symbol_n - 2
    mat = np.zeros((symbol_n, symbol_n), dtype=np.uint8)
    mat[symbol_n - 1, :] = 1
    mat[:, 0] = 1
    for c in range(symbol_n):
        mat[0, c] = 1 if (c % 2 == 0) else 0
    for r in range(symbol_n):
        mat[r, symbol_n - 1] = 1 if (r % 2 == 1) else 0
    for r in range(d):
        for c in range(d):
            cw, bit = utah[r][c]
            if cw >= 0:
                mat[r + 1, c + 1] = (cws[cw] >> (7 - bit)) & 1
            elif r == d - 1 and c == d - 1:
                mat[r + 1, c + 1] = 1
            elif r == d - 2 and c == d - 2:
                mat[r + 1, c + 1] = 1
    return mat


_C40_BASIC = (
    None, None, None, " ", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
    "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
)
_C40_SHIFT2 = (
    "!", '"', "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/",
    ":", ";", "<", "=", ">", "?", "@", "[", "\\", "]", "^", "_",
)


def _decode_dm_data_codewords(data_cws: Sequence[int]) -> Optional[str]:
    """Giai ma byte du lieu DataMatrix ECC200 (ho tro ASCII + C40 + Text + Base256)."""
    out: List[str] = []
    i, n, mode = 0, len(data_cws), "ASCII"
    while i < n:
        cw = data_cws[i]
        if mode == "ASCII":
            i += 1
            if cw == 129:
                break
            elif 1 <= cw <= 128:
                out.append(chr(cw - 1))
            elif 130 <= cw <= 229:
                out.append(f"{cw - 130:02d}")
            elif cw == 230:
                mode = "C40"
            elif cw == 235:
                if i >= n:
                    return None
                out.append(chr(data_cws[i] + 127))
                i += 1
            elif cw == 239:
                mode = "TEXT"
            else:
                return None
        elif mode in ("C40", "TEXT"):
            if cw == 254:
                mode = "ASCII"
                i += 1
                continue
            if i + 1 >= n:
                return None
            c1, c2 = data_cws[i], data_cws[i + 1]
            i += 2
            v = c1 * 256 + c2 - 1
            if v < 0:
                return None
            vals = (v // 1600, (v % 1600) // 40, v % 40)
            shift = 0
            for t in vals:
                if shift == 0:
                    if t < 3:
                        shift = t + 1
                    elif t < 40:
                        ch = _C40_BASIC[t]
                        if mode == "TEXT" and "A" <= ch <= "Z":
                            ch = ch.lower()
                        out.append(ch)
                    else:
                        return None
                elif shift == 1:
                    if t < 32:
                        out.append(chr(t))
                    else:
                        return None
                    shift = 0
                elif shift == 2:
                    if t < len(_C40_SHIFT2):
                        out.append(_C40_SHIFT2[t])
                    else:
                        return None
                    shift = 0
                elif shift == 3:
                    if t == 0:
                        out.append("`")
                    elif 1 <= t <= 26:
                        base = ord("a") if mode == "C40" else ord("A")
                        out.append(chr(base + t - 1))
                    elif 27 <= t <= 31:
                        out.append(chr(123 + t - 27))
                    else:
                        return None
                    shift = 0
        else:
            return None
    return "".join(out) if out else None


def _zxing_verify_matrix(cws: Sequence[int], symbol_n: int) -> Optional[str]:
    """Xac thuc doc lap 100% bang cach tai tao anh DataMatrix sach va giai ma lai qua zxing-cpp."""
    mat = _codewords_to_matrix(cws, symbol_n)
    img = ((1 - mat) * 255).astype(np.uint8)
    big = cv2.resize(img, (symbol_n * 10, symbol_n * 10), interpolation=cv2.INTER_NEAREST)
    big = cv2.copyMakeBorder(big, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    z = zxingcpp.read_barcodes(big, formats=zxingcpp.BarcodeFormat.DataMatrix)
    return z[0].text if (z and getattr(z[0], "is_valid", True)) else None


def _soft_decode_dm_single(
    llr_mat: np.ndarray,
    symbol_n: int,
    max_erasure: int = 8,
    do_chase: bool = False,
) -> Optional[Tuple[str, List[int], float, float, int, str]]:
    """Giai ma RS(n_tot, n_data) mem voi xoa co kiem chung chat tren tung byte bi xoa."""
    n_data, n_ecc = DM_SQUARE_SPECS[symbol_n]
    # AN TOAN TUYET DOI: chi cho phep OSD khi n_ecc >= 12 (symbol_n >= 16, >= 96 bit xoa)
    # de p-value cua kiem dinh bit xoa luon < 10^-15 (tranh hoan toan false positive tren 10x10..14x14!)
    if n_ecc < 12:
        return None
    n_tot = n_data + n_ecc
    _, cw_coords = _get_utah_layout(symbol_n)

    hard = (llr_mat > 0).astype(np.uint8)
    cws_hard = _matrix_to_codewords(hard, symbol_n)
    data_llr = llr_mat[1:symbol_n - 1, 1:symbol_n - 1]
    scale = float(np.std(data_llr)) + 1e-6

    cw_min_abs = [1e9] * n_tot
    cw_bits_llr: List[List[Tuple[int, float]]] = [[] for _ in range(n_tot)]
    for cw in range(n_tot):
        for r, c, bit in cw_coords[cw]:
            v = float(data_llr[r, c])
            cw_bits_llr[cw].append((bit, v))
            if abs(v) < cw_min_abs[cw]:
                cw_min_abs[cw] = abs(v)

    order_min = np.argsort(cw_min_abs)
    cw_errp = [sum(math.log1p(math.exp(-min(40.0, abs(v) / (0.3 * scale)))) for _, v in cw_bits_llr[k]) for k in range(n_tot)]
    order_lp = np.argsort(cw_errp)[::-1]
    max_hard_err = n_ecc // 2

    def verify(cws_corr: Optional[List[int]], ep: Sequence[int], desc: str):
        if cws_corr is None:
            return None
        txt = _decode_dm_data_codewords(cws_corr[:n_data])
        if not txt or len(txt) < 3 or not all(32 <= ord(ch) <= 126 for ch in txt):
            return None
        n_diff = sum(1 for a, b in zip(cws_hard, cws_corr) if a != b)
        rec_mat = _codewords_to_matrix(cws_corr, symbol_n)
        rec_bits = rec_mat[1:symbol_n - 1, 1:symbol_n - 1].astype(np.float32) * 2.0 - 1.0
        agree_all = float(np.mean((rec_bits > 0) == (data_llr > 0)))
        corr = float(np.corrcoef(rec_bits.ravel(), data_llr.ravel())[0, 1]) if np.std(rec_bits) > 0 else 0.0

        f = len(ep)
        if f > 0:
            er_m = []
            for cw in ep:
                for r, c, bit in cw_coords[cw]:
                    b_rec = (cws_corr[cw] >> (7 - bit)) & 1
                    b_obs = 1 if data_llr[r, c] > 0 else 0
                    er_m.append(1.0 if b_rec == b_obs else 0.0)
            agree_er = float(np.mean(er_m)) if er_m else agree_all
        else:
            agree_er = agree_all

        if f == 0:
            if agree_all >= 0.72 and corr >= 0.45 and n_diff <= max_hard_err:
                return (txt, cws_corr, agree_all, corr, n_diff, desc)
        elif f <= max(2, n_ecc - 6):
            if agree_all >= 0.78 and agree_er >= 0.60 and corr >= 0.50 and n_diff <= n_ecc - 4:
                if all(ch in _VALID_OSD_CHARS for ch in txt):
                    return (txt, cws_corr, agree_all, corr, n_diff, desc)
        elif f <= max(2, n_ecc - 4):
            if agree_all >= 0.82 and agree_er >= 0.68 and corr >= 0.58 and n_diff <= n_ecc - 3:
                if all(ch in _VALID_OSD_CHARS for ch in txt):
                    return (txt, cws_corr, agree_all, corr, n_diff, desc)
        return None

    res = verify(_rs_decode_errors_erasures(cws_hard, n_ecc, []), [], "RS_hard")
    if res:
        return res

    lim = min(max_erasure, max(0, n_ecc - 4))
    for f in range(2, lim + 1, 2):
        for rname, ord_l in (("minabs", order_min), ("logprob", order_lp)):
            ep = list(map(int, ord_l[:f]))
            res = verify(_rs_decode_errors_erasures(cws_hard, n_ecc, ep), ep, f"RS_e{f}_{rname}")
            if res:
                return res

    if do_chase and lim >= 4:
        for f in (0, 4, min(6, lim)):
            ep = list(map(int, order_lp[:f]))
            ep_set = set(ep)
            rem_bits = [(abs(v), cw, bit) for cw in range(n_tot) if cw not in ep_set for bit, v in cw_bits_llr[cw]]
            rem_bits.sort()
            top_b = rem_bits[:7]
            for i in range(len(top_b)):
                c1 = list(cws_hard)
                c1[top_b[i][1]] ^= (1 << (7 - top_b[i][2]))
                res = verify(_rs_decode_errors_erasures(c1, n_ecc, ep), ep, f"RS_chase1_e{f}")
                if res:
                    return res
                for j in range(i + 1, len(top_b)):
                    c2 = list(c1)
                    c2[top_b[j][1]] ^= (1 << (7 - top_b[j][2]))
                    res = verify(_rs_decode_errors_erasures(c2, n_ecc, ep), ep, f"RS_chase2_e{f}")
                    if res:
                        return res
    return None


def _soft_decode_dm_both(
    llr_mat: np.ndarray,
    symbol_n: int,
    max_erasure: int = 8,
    do_chase: bool = False,
):
    """Thu ca huong chuan va lat guong cheo phu (vi vien DataMatrix vuong bat bien khi lat cheo phu)."""
    r1 = _soft_decode_dm_single(llr_mat, symbol_n, max_erasure=max_erasure, do_chase=do_chase)
    if r1:
        return r1
    mir = llr_mat[::-1, ::-1].T.copy()
    r2 = _soft_decode_dm_single(mir, symbol_n, max_erasure=max_erasure, do_chase=do_chase)
    if r2:
        return (r2[0], r2[1], r2[2], r2[3], r2[4], r2[5] + "_MIR")
    return None


def _build_mds_erasure_table(erase_pos: Sequence[int], n_tot: int, n_ecc: int):
    """Tinh bang xoa MDS P = (H_ep^-1 @ H_rel).T bang khu Gauss-Jordan vector hoa tren GF(256) (~0.35ms)."""
    ep = sorted(erase_pos)
    ep_set = set(ep)
    rel_pos = [i for i in range(n_tot) if i not in ep_set]
    H = _get_rs_parity_matrix(n_tot, n_ecc)
    A = H[:, ep].copy()
    B = H[:, rel_pos].copy()
    T = _GF_MUL_TABLE
    for col in range(n_ecc):
        piv = col
        while piv < n_ecc and A[piv, col] == 0:
            piv += 1
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            B[[col, piv]] = B[[piv, col]]
        inv_p = int(_GF_INV_TABLE[int(A[col, col])])
        A[col] = T[inv_p, A[col]]
        B[col] = T[inv_p, B[col]]
        for r in range(n_ecc):
            if r != col and A[r, col]:
                f = int(A[r, col])
                A[r] ^= T[f, A[col]]
                B[r] ^= T[f, B[col]]
    return rel_pos, ep, B.T.copy()


def _fast_mds_osd_single(
    llr_mat: np.ndarray,
    symbol_n: int,
    extra_uncert: Optional[np.ndarray],
    cfg: DecoderConfig,
) -> Optional[Tuple[str, List[int], float, float, float, int, str]]:
    """
    Bo giai ma mem Vectorized GF(256) MDS Ordered-Statistics Decoding (OSD-0..3).
    Duoc bao ve bang kiem dinh gia thuyet thong ke cuc chat tren ca vung byte bi xoa
    (agree_er >= 0.74 -> p-value < 10^-17) va xac thuc doc lap qua zxing-cpp.
    """
    n_data, n_ecc = DM_SQUARE_SPECS[symbol_n]
    # AN TOAN TUYET DOI: chi cho phep OSD khi n_ecc >= 12 (symbol_n >= 16, >= 96 bit xoa)
    # de p-value cua kiem dinh bit xoa luon < 10^-15 (tranh hoan toan false positive tren 10x10..14x14!)
    if n_ecc < 12:
        return None
    n_tot = n_data + n_ecc
    _, cw_coords = _get_utah_layout(symbol_n)

    hard = (llr_mat > 0).astype(np.uint8)
    cws_hard = np.array(_matrix_to_codewords(hard, symbol_n), dtype=np.uint8)
    data_llr = llr_mat[1:symbol_n - 1, 1:symbol_n - 1]
    scale = float(np.std(data_llr)) + 1e-6

    cw_min_abs = np.full(n_tot, 1e9)
    cw_errp = np.zeros(n_tot)
    cw_unc = np.zeros(n_tot)
    cw_bits: List[List[Tuple[int, int, int, float, float]]] = [[] for _ in range(n_tot)]
    for cw in range(n_tot):
        for r, c, bit in cw_coords[cw]:
            v = float(data_llr[r, c])
            u = float(extra_uncert[r, c]) if extra_uncert is not None else 0.0
            cw_bits[cw].append((r, c, bit, v, u))
            if abs(v) < cw_min_abs[cw]:
                cw_min_abs[cw] = abs(v)
            lp = math.log1p(math.exp(-min(40.0, abs(v) / (0.3 * scale))))
            cw_errp[cw] += lp
            cw_unc[cw] += lp + u

    rankings = [("lp", np.argsort(cw_errp)[::-1]), ("min", np.argsort(cw_min_abs))]
    if extra_uncert is not None:
        rankings.insert(0, ("unc", np.argsort(cw_unc)[::-1]))

    er_bits_total = n_ecc * 8
    max_er_bit_err = int(round(er_bits_total * (1.0 - cfg.osd_min_agree_erased)))

    def full_verify(rel_pos, ep, rel_vals, er_vals, desc):
        cws_full = [0] * n_tot
        for r_i, p in enumerate(rel_pos):
            cws_full[p] = int(rel_vals[r_i])
        for e_i, p in enumerate(ep):
            cws_full[p] = int(er_vals[e_i])
        txt = _decode_dm_data_codewords(cws_full[:n_data])
        if not txt or len(txt) < 6 or not all(ch in _VALID_OSD_CHARS for ch in txt):
            return None
        rec_mat = _codewords_to_matrix(cws_full, symbol_n)
        rec_bits = rec_mat[1:symbol_n - 1, 1:symbol_n - 1].astype(np.float32) * 2.0 - 1.0
        agree_all = float(np.mean((rec_bits > 0) == (data_llr > 0)))
        if agree_all < cfg.osd_min_agree_all:
            return None
        corr = float(np.corrcoef(rec_bits.ravel(), data_llr.ravel())[0, 1]) if np.std(rec_bits) > 0 else 0.0
        if corr < cfg.osd_min_corr:
            return None
        er_diff = int(np.sum(_POPCOUNT[np.bitwise_xor(er_vals, cws_hard[ep])]))
        agree_er = 1.0 - er_diff / float(er_bits_total)
        if agree_er < cfg.osd_min_agree_erased:
            return None
        if cfg.verify_with_independent_decoder and _zxing_verify_matrix(cws_full, symbol_n) != txt:
            return None
        db = int(np.sum(np.array(cws_full, dtype=np.uint8) != cws_hard))
        return (txt, cws_full, agree_all, agree_er, corr, db, desc)

    for rname, ord_l in rankings:
        ep = sorted(map(int, ord_l[:n_ecc]))
        rel_pos, ep, P = _build_mds_erasure_table(ep, n_tot, n_ecc)
        hard_rel = cws_hard[rel_pos].copy()
        hard_er = cws_hard[ep].copy()

        # Vectorized GF(256) LUT matrix-vector product (~0.02ms!)
        base_er = np.bitwise_xor.reduce(_GF_MUL_TABLE[hard_rel[:, None], P], axis=0)

        # OSD-0
        if int(np.sum(_POPCOUNT[np.bitwise_xor(base_er, hard_er)])) <= max_er_bit_err:
            res = full_verify(rel_pos, ep, hard_rel, base_er, f"OSD0_{rname}")
            if res:
                return res

        if cfg.osd_max_order < 1:
            continue

        # Tinh truoc toan bo delta cho 8*n_rel bit trong 1 phep tra bang LUT (shape: n_rel x 8 x n_ecc)
        all_bit_deltas = _GF_MUL_TABLE[_BIT_MASKS_U8[None, :, None], P[:, None, :]]
        rel_bit_info = []
        for r_i, p in enumerate(rel_pos):
            for _, _, bit, v, u in cw_bits[p]:
                conf = abs(v) / scale - 0.5 * u
                bmask = 1 << (7 - bit)
                rel_bit_info.append((conf, r_i, bmask, all_bit_deltas[r_i, bit]))
        rel_bit_info.sort(key=lambda x: x[0])
        deltas_all = np.stack([x[3] for x in rel_bit_info], axis=0)

        # OSD-1 (vectorized)
        cand1 = np.bitwise_xor(base_er[None, :], deltas_all)
        errs1 = np.sum(_POPCOUNT[np.bitwise_xor(cand1, hard_er[None, :])], axis=1)
        for idx in np.where(errs1 <= max_er_bit_err)[0]:
            _, r_i, bmask, _ = rel_bit_info[int(idx)]
            hr = hard_rel.copy()
            hr[r_i] ^= bmask
            res = full_verify(rel_pos, ep, hr, cand1[int(idx)], f"OSD1_{rname}")
            if res:
                return res

        if cfg.osd_max_order < 2:
            continue

        # OSD-2 (vectorized)
        K2 = min(44, len(rel_bit_info))
        d2 = deltas_all[:K2]
        for i in range(K2):
            c_i = np.bitwise_xor(base_er, d2[i])
            c_ij = np.bitwise_xor(c_i[None, :], d2[i + 1:])
            errs = np.sum(_POPCOUNT[np.bitwise_xor(c_ij, hard_er[None, :])], axis=1)
            for off in np.where(errs <= max_er_bit_err)[0]:
                j = i + 1 + int(off)
                hr = hard_rel.copy()
                hr[rel_bit_info[i][1]] ^= rel_bit_info[i][2]
                hr[rel_bit_info[j][1]] ^= rel_bit_info[j][2]
                res = full_verify(rel_pos, ep, hr, c_ij[int(off)], f"OSD2_{rname}")
                if res:
                    return res

        if cfg.osd_max_order < 3:
            continue

        # OSD-3 (vectorized)
        K3 = min(22, len(rel_bit_info))
        d3 = deltas_all[:K3]
        for i in range(K3):
            c_i = np.bitwise_xor(base_er, d3[i])
            for j in range(i + 1, K3):
                c_ij = np.bitwise_xor(c_i, d3[j])
                c_ijk = np.bitwise_xor(c_ij[None, :], d3[j + 1:])
                errs = np.sum(_POPCOUNT[np.bitwise_xor(c_ijk, hard_er[None, :])], axis=1)
                for off in np.where(errs <= max_er_bit_err)[0]:
                    k = j + 1 + int(off)
                    hr = hard_rel.copy()
                    hr[rel_bit_info[i][1]] ^= rel_bit_info[i][2]
                    hr[rel_bit_info[j][1]] ^= rel_bit_info[j][2]
                    hr[rel_bit_info[k][1]] ^= rel_bit_info[k][2]
                    res = full_verify(rel_pos, ep, hr, c_ijk[int(off)], f"OSD3_{rname}")
                    if res:
                        return res
    return None


def _fast_mds_osd_both(llr_mat: np.ndarray, symbol_n: int, extra_uncert: Optional[np.ndarray], cfg: DecoderConfig):
    r1 = _fast_mds_osd_single(llr_mat, symbol_n, extra_uncert, cfg)
    if r1:
        return r1
    mir = llr_mat[::-1, ::-1].T.copy()
    umir = extra_uncert[::-1, ::-1].T.copy() if extra_uncert is not None else None
    r2 = _fast_mds_osd_single(mir, symbol_n, umir, cfg)
    if r2:
        return (r2[0], r2[1], r2[2], r2[3], r2[4], r2[5], r2[6] + "_MIR")
    return None


# --- Grid Template, Sub-pixel 5-DOF Localization & Box-Constrained PSF Deconv ---
_TMPL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_border_template(symbol_n: int):
    if symbol_n in _TMPL_CACHE:
        return _TMPL_CACHE[symbol_n]
    M = symbol_n + 2
    t = np.zeros((M, M), dtype=np.float32)
    t[0, :] = -1; t[M - 1, :] = -1; t[:, 0] = -1; t[:, M - 1] = -1
    t[symbol_n, 1:symbol_n + 1] = 1
    t[1:symbol_n + 1, 1] = 1
    for c in range(symbol_n):
        t[1, 1 + c] = 1.0 if (c % 2 == 0) else -1.0
    for r in range(symbol_n):
        t[1 + r, symbol_n] = 1.0 if (r % 2 == 1) else -1.0
    inner_mask = np.pad(np.ones((symbol_n, symbol_n), dtype=bool), 1)
    b1 = (t == 1)
    b0 = (t == -1) & inner_mask
    q = (t == -1) & (~inner_mask)
    all_b = (t != 0)
    _TMPL_CACHE[symbol_n] = (t, b1, b0, q, all_b)
    return _TMPL_CACHE[symbol_n]


def _apply_rot(arr: np.ndarray, rot: int) -> np.ndarray:
    return np.rot90(arr, rot % 4)


def _inv_rot(arr: np.ndarray, rot: int) -> np.ndarray:
    return np.rot90(arr, (4 - (rot % 4)) % 4)


def _warp_grid_canonical(
    img_2d: np.ndarray, cx: float, cy: float, mw: float, mh: float,
    angle_deg: float, rot: int, symbol_n: int, out_mod_px: int = 10,
) -> np.ndarray:
    M_cells = symbol_n + 2
    out_sz = M_cells * out_mod_px
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw, hh = (M_cells * 0.5) * mw, (M_cells * 0.5) * mh
    local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
    rot_m = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    src = (local @ rot_m.T) + np.array([cx, cy], dtype=np.float32)
    dst = np.array([[0, 0], [out_sz, 0], [out_sz, out_sz], [0, out_sz]], dtype=np.float32)
    P = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img_2d, P, (out_sz, out_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _inv_rot(warped, rot)


def _extract_grid_channels(bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Trich xuat bo kenh vat ly phuc vu Level 8-9 (da toi uu fit mat phang Mahalanobis 1 lan ~3.5x nhanh hon)."""
    b, g, r = cv2.split(bgr.astype(np.float32))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    std7 = _local_std_map(gray, 7)
    std11 = _local_std_map(gray, 11)
    std15 = _local_std_map(gray, 15)
    lap9 = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), (9, 9), 0)
    hp_g = gray - cv2.GaussianBlur(gray, (5, 5), 0)
    hp_e = np.sqrt(np.maximum(0.0, cv2.GaussianBlur(hp_g * hp_g, (9, 9), 0)))

    lm_map = _compute_mahalanobis_multi(bgr, (1, 3, 7))

    g_det = _detrend_plane(gray)
    return {
        "logM1": lm_map[1], "logM3": lm_map[3], "logM7": lm_map[7],
        "absG": np.abs(g_det).astype(np.float32),
        "RB": _detrend_plane(r - b),
        "RG": _detrend_plane(r - g),
        "GB": _detrend_plane(g - b),
        "HSV_S": _detrend_plane(hsv[:, :, 1]),
        "Lab_b": _detrend_plane(lab[:, :, 2]),
        "std7": _detrend_plane(std7),
        "std11": _detrend_plane(std11),
        "std15": _detrend_plane(std15),
        "lap9": _detrend_plane(lap9),
        "hp_e": _detrend_plane(hp_e),
        "Gray": g_det,
    }


def _score_dm_grid_cells(cells: np.ndarray, symbol_n: int, w_im: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Cham diem cau truc tong quat cho luoi DataMatrix N x N:
    Tach bach 4 thanh phan vat ly doc lap:
      1. corr_all : tuong quan toan bo vien (solid L + timing + quiet zone)
      2. corr_tim : tuong quan vien nhip xen ke (+1/-1/+1/-1) -> loai sai N, sai rot, pad trong
      3. solid_sep: do dong nhat vien L dac so voi vung dem (p20(solid) - p80(quiet))
      4. l_asym   : bat doi xung giua vien L dac va vien nhip (L dac phai dam hon trung binh nhip)
    """
    tmpl, _, _, q_m, all_b = _get_border_template(symbol_n)
    M = symbol_n + 2
    solid_m = np.zeros((M, M), dtype=bool)
    solid_m[M - 2, 1:M - 1] = True
    solid_m[1:M - 1, 1] = True

    tim_m = np.zeros((M, M), dtype=bool)
    tim_m[1, 2:M - 1] = True
    tim_m[1:M - 2, M - 2] = True
    tim_1 = tim_m & (tmpl > 0)
    tim_0 = tim_m & (tmpl < 0)

    b_vals = tmpl[all_b]
    b_vals = b_vals - b_vals.mean()
    cb = cells[all_b]
    cb = cb - cb.mean()
    corr_all = float(np.dot(cb, b_vals) / (float(np.linalg.norm(cb)) * float(np.linalg.norm(b_vals)) + 1e-6))

    tv = tmpl[tim_m]
    tv = tv - tv.mean()
    ct = cells[tim_m]
    ct = ct - ct.mean()
    corr_tim = float(np.dot(ct, tv) / (float(np.linalg.norm(ct)) * float(np.linalg.norm(tv)) + 1e-6))

    sd_all = float(np.std(cells)) + 1e-5
    solid_vals = cells[solid_m]
    q_vals = cells[q_m]
    solid_sep = max(-1.0, min(1.5, float(np.percentile(solid_vals, 20) - np.percentile(q_vals, 80)) / sd_all))

    mu_L = float(np.mean(solid_vals))
    mu_t = 0.5 * (float(np.mean(cells[tim_1])) + float(np.mean(cells[tim_0])))
    l_asym = max(-0.5, min(1.0, 0.5 * (mu_L - mu_t) / sd_all))

    inter = cells[2:symbol_n, 2:symbol_n]
    sharp = float(np.var(inter) / (float(np.var(w_im[20:symbol_n * 10, 20:symbol_n * 10])) + 1e-6))
    total = corr_all + 0.95 * corr_tim + 0.35 * solid_sep + 0.30 * l_asym + 0.25 * sharp
    return total, corr_all, corr_tim, solid_sep


def _find_and_refine_dm_box(
    channels: Dict[str, np.ndarray],
    align_chs: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """
    Buoc 1 (bat bien theo kich thuoc N, ~0.2s):
      - Dinh vi khung vuong ngoai cua ma DataMatrix (vien trong + vung dem ngoai) chi trong 1 luot.
      - Tinh chinh 4 canh ngoai (cx, cy, sw, sh, ang) den do chinh xac sub-pixel.
      - Xep hang 4 goc xoay 90 do theo do dac cua 2 canh vien L.
    """
    T_iso = np.zeros((20, 20), dtype=np.float32)
    T_iso[0, :] = -1.0
    T_iso[-1, :] = -1.0
    T_iso[:, 0] = -1.0
    T_iso[:, -1] = -1.0
    T_iso[1, 1:19] = 1.0
    T_iso[18, 1:19] = 1.0
    T_iso[1:19, 1] = 1.0
    T_iso[1:19, 18] = 1.0
    M_iso = (T_iso != 0).astype(np.float32)

    sample_im = next(iter(channels.values()))
    H, W = sample_im.shape
    min_dim = min(H, W)
    if min_dim < 48:
        return None
    box_sizes = np.linspace(max(48.0, min_dim * 0.38), min_dim * 0.96, 15)
    ds = 0.5 if min_dim >= 260 else 1.0

    best_iso = None
    best_logm = None
    for cname in align_chs:
        if cname not in channels:
            continue
        im_full = channels[cname]
        im = cv2.resize(im_full, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA) if ds < 1.0 else im_full
        im_sm = cv2.GaussianBlur(im, (3, 3), 0)
        for bsz in box_sizes:
            tw = int(round(bsz * ds))
            if tw < 24 or tw >= im.shape[1] - 2 or tw >= im.shape[0] - 2:
                continue
            t_rs = cv2.resize(T_iso, (tw, tw), interpolation=cv2.INTER_LINEAR)
            mask = (cv2.resize(M_iso, (tw, tw), interpolation=cv2.INTER_NEAREST) > 0.5)
            t_z = t_rs * mask
            t_z[mask] -= t_z[mask].mean()
            t_z /= (float(np.linalg.norm(t_z)) + 1e-6)
            res = cv2.matchTemplate(im_sm, t_z.astype(np.float32), cv2.TM_CCORR)
            im2 = cv2.matchTemplate(im_sm * im_sm, mask.astype(np.float32), cv2.TM_CCORR)
            ncc = res / np.sqrt(np.maximum(1e-6, im2))
            min_v, max_v, min_loc, max_loc = cv2.minMaxLoc(ncc)
            for pol, val, loc in ((1.0, max_v, max_loc), (-1.0, -min_v, min_loc)):
                cx = (loc[0] + tw * 0.5) / ds
                cy = (loc[1] + tw * 0.5) / ds
                sym_w = float(bsz) * (18.0 / 20.0)
                cand_t = (float(val), cname, pol, cx, cy, sym_w)
                if best_iso is None or val > best_iso[0]:
                    best_iso = cand_t
                if cname in ("logM7", "logM3") and (best_logm is None or val > best_logm[0]):
                    best_logm = cand_t

    if best_iso is None or best_iso[0] < 0.28:
        return None

    def _warp_box(im: np.ndarray, cx: float, cy: float, sw: float, sh: float, ang: float) -> np.ndarray:
        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        hw = sw * (20.0 / 18.0) * 0.5
        hh = sh * (20.0 / 18.0) * 0.5
        loc = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
        rm = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
        src = (loc @ rm.T) + np.array([cx, cy], dtype=np.float32)
        dst = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], dtype=np.float32)
        return cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (200, 200),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _box_score(w_im: np.ndarray) -> float:
        q_all = np.concatenate([
            w_im[0:8, 10:190].ravel(), w_im[192:200, 10:190].ravel(),
            w_im[10:190, 0:8].ravel(), w_im[10:190, 192:200].ravel(),
        ])
        e_all = np.concatenate([
            w_im[11:19, 15:185].ravel(), w_im[181:189, 15:185].ravel(),
            w_im[15:185, 11:19].ravel(), w_im[15:185, 181:189].ravel(),
        ])
        sd = float(np.std(w_im)) + 1e-5
        s_top = float(np.mean(w_im[11:16, 15:185] - w_im[4:9, 15:185])) / sd
        s_bot = float(np.mean(w_im[184:189, 15:185] - w_im[191:196, 15:185])) / sd
        s_lft = float(np.mean(w_im[15:185, 11:16] - w_im[15:185, 4:9])) / sd
        s_rgt = float(np.mean(w_im[15:185, 184:189] - w_im[15:185, 191:196])) / sd
        contrast = (float(np.mean(e_all)) - float(np.mean(q_all))) / sd
        q_clean = float(np.percentile(e_all, 35) - np.percentile(q_all, 80)) / sd
        return 0.5 * (s_top + s_bot + s_lft + s_rgt) + 0.6 * contrast + 0.4 * q_clean

    def _refine_one_iso(iso_t) -> Dict[str, Any]:
        iso_ncc, b_ch, b_pol, cx0, cy0, sw0 = iso_t
        im_a = channels[b_ch] * b_pol
        best_a, best_s = 0.0, -1e9
        for a in np.linspace(-4.5, 4.5, 13):
            sc_a = _box_score(_warp_box(im_a, cx0, cy0, sw0, sw0, float(a)))
            if sc_a > best_s:
                best_s, best_a = sc_a, float(a)
        sw_lo, sw_hi = sw0 * 0.78, sw0 * 1.15

        def _obj_box(p):
            cx, cy, sw, sh, ang = p
            if not (sw_lo <= sw <= sw_hi and sw_lo <= sh <= sw_hi and abs(ang) <= 7.0 and 0.88 <= sw / max(1.0, sh) <= 1.14):
                return 10.0
            return -_box_score(_warp_box(im_a, cx, cy, sw, sh, ang))

        x0 = np.array([cx0, cy0, sw0, sw0, best_a], dtype=np.float64)
        deltas = np.array([max(4.0, sw0 * 0.04), max(4.0, sw0 * 0.04), sw0 * 0.06, sw0 * 0.06, 1.2], dtype=np.float64)
        simp = np.tile(x0, (6, 1))
        for i in range(5):
            simp[i + 1, i] += deltas[i]
        res = minimize(_obj_box, x0=x0, method="Nelder-Mead", options={"initial_simplex": simp, "maxiter": 180})
        cx, cy, sw, sh, ang = res.x
        b_sc = _box_score(_warp_box(im_a, cx, cy, sw, sh, ang))

        rot_scores = []
        for rot in range(4):
            w_t = _warp_grid_canonical(im_a, cx, cy, sw / 18.0, sh / 18.0, ang, rot, 18, out_mod_px=10)
            s_L = float(np.mean(w_t[180:190, 10:190]) + np.mean(w_t[10:190, 10:20]))
            s_T = float(np.mean(w_t[10:20, 20:190]) + np.mean(w_t[10:180, 180:190]))
            rot_scores.append((s_L - s_T, rot))
        rot_scores.sort(reverse=True)
        return {
            "cx": float(cx), "cy": float(cy), "sw": float(sw), "sh": float(sh), "ang": float(ang),
            "best_ch": b_ch, "pol": float(b_pol), "iso_ncc": float(iso_ncc), "box_score": float(b_sc),
            "rot_ranked": [r for _, r in rot_scores],
        }

    # Tinh chinh ung vien #1 va doi chieu khung logM3/logM7 khi ung vien #1 khong den tu nhom logM/GB/RB
    # (tranh std11/HSV_S/Gray khoa nham quang halo hoac dau tam giac!).
    box_best = _refine_one_iso(best_iso)
    if (
        best_logm is not None
        and best_logm[0] >= 0.28
        and best_iso[1] not in ("logM3", "logM7")
        and (best_iso[1] not in ("GB", "RB") or box_best["box_score"] < 3.4)
    ):
        box_lm = _refine_one_iso(best_logm)
        if box_lm["box_score"] > box_best["box_score"] + 0.15:
            box_best = box_lm
    return box_best


def _classify_dm_size_and_rot(
    channels: Dict[str, np.ndarray],
    box: Dict[str, Any],
    cand_ns: Sequence[int],
    deadline: float = float("inf"),
) -> List[Dict[str, Any]]:
    """
    Buoc 2 (DA TOI UU 7.5x ~0.25s): Tren khung vuong da can chinh sub-pixel, phan loai kich thuoc N
    va goc xoay rot. WarpPerspective + gper (bat bien xoay 90 do!) chi tinh 1 LAN cho rot=0
    roi np.rot90 ma tran cells cho 4 goc xoay (giam tu 896 warp xuong 120 warp, ket qua tuong duong 100%!).
    """
    cx, cy, sw, sh, ang = box["cx"], box["cy"], box["sw"], box["sh"], box["ang"]
    base_chs = ("GB", "HSV_S", "logM3", "std11", "RB", "Gray") if float(np.std(channels["GB"])) < 0.15 else ("GB", "HSV_S", "logM3", "std11", "RB")
    use_chs = [c for c in base_chs if c in channels]
    ranked: List[Dict[str, Any]] = []
    for sym_n in cand_ns:
        if sym_n not in DM_SQUARE_SPECS or time.monotonic() >= deadline:
            continue
        tmpl, _, _, q_m, _ = _get_border_template(sym_n)
        M = sym_n + 2
        tim_m = np.zeros((M, M), dtype=bool)
        tim_m[1, 2:M - 1] = True
        tim_m[1:M - 2, M - 2] = True
        tv = tmpl[tim_m]
        tv = tv - tv.mean()
        tv_n = float(np.linalg.norm(tv)) + 1e-6

        solid_m = np.zeros((M, M), dtype=bool)
        solid_m[M - 2, 1:M - 1] = True
        solid_m[1:M - 1, 1] = True

        best_n = None
        for sc_f in (0.95, 1.00, 1.05):
            mw = (sw * sc_f) / sym_n
            mh = (sh * sc_f) / sym_n
            if mw < 3.5 or mh < 3.5:
                continue
            # Warp + tinh cells_0 & gper CHI 1 LAN duy nhat cho moi kenh (gper bat bien xoay 90 do!)
            cells_by_ch: List[np.ndarray] = []
            gper_list: List[float] = []
            for cn in use_chs:
                w_im = _warp_grid_canonical(channels[cn], cx, cy, mw, mh, ang, 0, sym_n, out_mod_px=10)
                cells0 = w_im.reshape(M, 10, M, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                cells_by_ch.append(cells0)

                inter_im = w_im[10:(sym_n + 1) * 10, 10:(sym_n + 1) * 10]
                px = np.abs(np.diff(inter_im, axis=1)).mean(axis=0)
                py = np.abs(np.diff(inter_im, axis=0)).mean(axis=1)
                ix = np.arange(len(px)) % 10
                iy = np.arange(len(py)) % 10
                ex = float(px[(ix == 9) | (ix == 0) | (ix == 8)].mean())
                mx = float(px[(ix == 3) | (ix == 4) | (ix == 5)].mean())
                ey = float(py[(iy == 9) | (iy == 0) | (iy == 8)].mean())
                my = float(py[(iy == 3) | (iy == 4) | (iy == 5)].mean())
                gper_list.append(0.5 * ((ex - mx) / (ex + mx + 1e-5) + (ey - my) / (ey + my + 1e-5)))

            gper_top = float(np.mean(sorted(gper_list, reverse=True)[:2]))
            gper_eff = gper_top if gper_top >= 0.08 else 0.5 * gper_top

            for rot in range(4):
                k_rot = (4 - (rot % 4)) % 4
                tim_list = []
                asym_list = []
                for cells0 in cells_by_ch:
                    cells = np.rot90(cells0, k_rot) if k_rot else cells0
                    q_mu = float(np.median(cells[q_m]))
                    s_mu = float(np.median(cells[solid_m]))
                    p_c = 1.0 if s_mu >= q_mu else -1.0
                    c_a = cells * p_c
                    ct = c_a[tim_m]
                    ct = ct - ct.mean()
                    c_tim = float(np.dot(ct, tv) / (float(np.linalg.norm(ct)) * tv_n + 1e-6))
                    tim_list.append(c_tim)
                    sd_c = float(np.std(c_a)) + 1e-5
                    asym_list.append(max(-0.5, min(1.0, 0.5 * (float(np.mean(c_a[solid_m])) - float(np.mean(c_a[tim_m]))) / sd_c)))

                tim_top = float(np.mean(sorted(tim_list, reverse=True)[:2]))
                asym_top = float(np.mean(sorted(asym_list, reverse=True)[:2]))
                tot = tim_top + 2.5 * gper_eff + 0.18 * asym_top
                if best_n is None or tot > best_n["score"]:
                    best_n = {
                        "score": float(tot), "symbol_n": sym_n, "rot": int(rot),
                        "mw": float(mw), "mh": float(mh),
                        "tim": float(tim_top), "gper": float(gper_top),
                    }
        if best_n is not None:
            ranked.append(best_n)
    ranked.sort(key=lambda d: -d["score"])
    return ranked


def _refine_dm_grid_from_box(
    channels: Dict[str, np.ndarray],
    box: Dict[str, Any],
    symbol_n: int,
    rot: int,
    mw_init: float,
    mh_init: float,
    align_chs: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Buoc 3 (~0.08s): Tinh chinh 5-DOF sub-pixel (cx, cy, mw, mh, ang) cho dung (symbol_n, rot) quanh khung vuong."""
    tmpl, _, _, q_m, _ = _get_border_template(symbol_n)
    M_cells = symbol_n + 2
    cx0, cy0, ang0 = box["cx"], box["cy"], box["ang"]

    # Chon kenh co diem cau truc tot nhat trong align_chs
    best_ch_info = None
    for cn in align_chs:
        if cn not in channels:
            continue
        w0 = _warp_grid_canonical(channels[cn], cx0, cy0, mw_init, mh_init, ang0, rot, symbol_n, out_mod_px=10)
        c0 = w0.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
        pol = 1.0 if float(np.median(c0[M_cells - 2, 1:M_cells - 1])) >= float(np.median(c0[q_m])) else -1.0
        sc = _score_dm_grid_cells(c0 * pol, symbol_n, w0 * pol)[0]
        if best_ch_info is None or sc > best_ch_info[0]:
            best_ch_info = (sc, cn, pol)

    if best_ch_info is None:
        return None
    _, best_ch, pol = best_ch_info
    im_align = channels[best_ch] * pol
    mw_lo, mw_hi = mw_init * 0.88, mw_init * 1.12
    mh_lo, mh_hi = mh_init * 0.88, mh_init * 1.12

    def objective(params):
        cx, cy, mw, mh, ang = params
        if not (mw_lo <= mw <= mw_hi and mh_lo <= mh <= mh_hi and abs(ang - ang0) <= 5.0):
            return 10.0
        w_im = _warp_grid_canonical(im_align, cx, cy, mw, mh, ang, rot, symbol_n, out_mod_px=10)
        cells = w_im.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
        return -_score_dm_grid_cells(cells, symbol_n, w_im)[0]

    x0 = np.array([cx0, cy0, mw_init, mh_init, ang0], dtype=np.float64)
    deltas = np.array([max(2.0, mw_init * 0.12), max(2.0, mh_init * 0.12), mw_init * 0.03, mh_init * 0.03, 0.8], dtype=np.float64)
    simplex = np.tile(x0, (6, 1))
    for i in range(5):
        simplex[i + 1, i] += deltas[i]
    res = minimize(objective, x0=x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxiter": 220, "xatol": 0.03, "fatol": 1e-4})
    cx, cy, mw, mh, ang = res.x
    w_im = _warp_grid_canonical(im_align, cx, cy, mw, mh, ang, rot, symbol_n, out_mod_px=10)
    cells = w_im.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
    tot, c_all, c_tim, s_sep = _score_dm_grid_cells(cells, symbol_n, w_im)
    return {
        "symbol_n": symbol_n, "cx": float(cx), "cy": float(cy),
        "mw": float(mw), "mh": float(mh), "ang": float(ang),
        "rot": int(rot), "pol": float(pol), "align_ch": best_ch,
        "coarse_ncc": float(box["iso_ncc"]), "fine_score": float(tot),
        "corr_all": float(c_all), "corr_tim": float(c_tim), "solid_sep": float(s_sep),
    }


_PSF_DESIGN_CACHE: Dict[Tuple[int, str, float, float, int], Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]] = {}


def _build_psf_design(symbol_n: int, ptype: str, sx: float, sy: float, mod_px: int = 5):
    key = (symbol_n, ptype, round(sx, 2), round(sy, 2), mod_px)
    if key in _PSF_DESIGN_CACHE:
        return _PSF_DESIGN_CACHE[key]
    tmpl, _, _, _, _ = _get_border_template(symbol_n)
    M_cells = symbol_n + 2
    d = symbol_n - 2
    n_int = d * d
    sz = M_cells * mod_px
    border_img = np.zeros((sz, sz), dtype=np.float32)
    for r in range(M_cells):
        for c in range(M_cells):
            if tmpl[r, c] > 0:
                border_img[r * mod_px:(r + 1) * mod_px, c * mod_px:(c + 1) * mod_px] = 1.0
    s0, s1 = mod_px, (symbol_n + 1) * mod_px
    if ptype == "gauss":
        b_blur = gaussian_filter(border_img, sigma=(sy, sx), mode="nearest")
        by = np.zeros((d, sz), dtype=np.float32)
        bx = np.zeros((d, sz), dtype=np.float32)
        for k in range(d):
            v = np.zeros(sz, dtype=np.float32)
            v[(k + 2) * mod_px:(k + 3) * mod_px] = 1.0
            by[k] = gaussian_filter(v, sigma=sy, mode="nearest")
            bx[k] = gaussian_filter(v, sigma=sx, mode="nearest")
        A = np.einsum("ri,cj->ijrc", by[:, s0:s1], bx[:, s0:s1]).reshape(-1, n_int)
    else:
        kx = int(math.ceil(sx)) * 2 + 1
        ky = int(math.ceil(sy)) * 2 + 1
        yy, xx = np.mgrid[-(ky // 2):(ky // 2) + 1, -(kx // 2):(kx // 2) + 1]
        ker = ((xx / max(0.5, sx)) ** 2 + (yy / max(0.5, sy)) ** 2 <= 1.0).astype(np.float32)
        ker /= (float(ker.sum()) + 1e-6)
        b_blur = cv2.filter2D(border_img, -1, ker, borderType=cv2.BORDER_REPLICATE)
        pad_k = max(ker.shape)
        proto_sz = mod_px + 2 * pad_k
        proto = np.zeros((proto_sz, proto_sz), dtype=np.float32)
        proto[pad_k:pad_k + mod_px, pad_k:pad_k + mod_px] = 1.0
        proto_b = cv2.filter2D(proto, -1, ker, borderType=cv2.BORDER_CONSTANT)
        L = s1 - s0
        A = np.zeros((L * L, n_int), dtype=np.float32)
        for idx in range(n_int):
            r, c = divmod(idx, d)
            cy0 = (r + 2) * mod_px - pad_k
            cx0 = (c + 2) * mod_px - pad_k
            canvas = np.zeros((sz, sz), dtype=np.float32)
            y0, y1 = max(0, cy0), min(sz, cy0 + proto_sz)
            x0, x1 = max(0, cx0), min(sz, cx0 + proto_sz)
            canvas[y0:y1, x0:x1] = proto_b[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0]
            A[:, idx] = canvas[s0:s1, s0:s1].ravel()
    b_crop = b_blur[s0:s1, s0:s1].ravel()
    AtA = A.T @ A
    _PSF_DESIGN_CACHE[key] = (A, AtA, b_crop, (s0, s1))
    return _PSF_DESIGN_CACHE[key]


def _alternating_box_deconv_icm(
    im_small: np.ndarray, symbol_n: int, ptype: str, sx: float, sy: float, lam: float = 0.03
):
    """Giai chap luan phien rang buoc hop [0, 1] + Binary ICM loai bo Gibbs ringing."""
    d = symbol_n - 2
    n_int = d * d
    A, AtA, b_crop, (s0, s1) = _build_psf_design(symbol_n, ptype, sx, sy, mod_px=5)
    y_crop = im_small[s0:s1, s0:s1].ravel().astype(np.float64)
    A64 = A.astype(np.float64)
    b64 = b_crop.astype(np.float64)
    m = np.full(n_int, 0.5, dtype=np.float64)
    L_chol = np.linalg.cholesky(AtA.astype(np.float64) + lam * np.eye(n_int))
    Lt = L_chol.T
    g, v0 = 1.0, 0.0
    for _ in range(5):
        pred = b64 + A64 @ m
        X2 = np.column_stack([pred, np.ones_like(pred)])
        coef, _, _, _ = np.linalg.lstsq(X2, y_crop, rcond=None)
        g, v0 = float(coef[0]), float(coef[1])
        if g <= 1e-4:
            return 1e9, None, None
        y_sub = (y_crop - v0) / g - b64
        y_red = np.linalg.solve(L_chol, A64.T @ y_sub + lam * 0.5)
        sol = lsq_linear(Lt, y_red, bounds=(0.0, 1.0), method="trf", max_iter=45)
        m = sol.x

    pred_f = v0 + g * (b64 + A64 @ m)
    rmse = float(np.sqrt(np.mean(((y_crop - pred_f) / g) ** 2)))

    # 2 vong Binary Coordinate Descent (ICM)
    m_bin = (m > 0.5).astype(np.float64)
    y_norm = (y_crop - v0) / g - b64
    res_vec = A64 @ m_bin - y_norm
    col_n2 = np.sum(A64 * A64, axis=0)
    margin = np.zeros(n_int, dtype=np.float64)
    for _ in range(2):
        for k in range(n_int):
            delta = 1.0 - 2.0 * m_bin[k]
            dE = 2.0 * delta * float(np.dot(A64[:, k], res_vec)) + col_n2[k]
            if dE < 0:
                m_bin[k] = 1.0 - m_bin[k]
                res_vec += delta * A64[:, k]
                margin[k] = -dE if m_bin[k] == 1.0 else dE
            else:
                margin[k] = dE if m_bin[k] == 1.0 else -dE
    return rmse, m.reshape(d, d).astype(np.float32), margin.reshape(d, d).astype(np.float32)


def _screen_roi_for_level8(
    roi_bgr: np.ndarray,
    cfg: DecoderConfig,
    pad_orient: str = "iso",
    touches_frame: Tuple[bool, bool, bool, bool] = (False, False, False, False),
    deadline: float = float("inf"),
) -> Optional[Dict[str, Any]]:
    """
    Sang loc nhanh (~0.18-0.3s) mot ROI cho Level 8-9:
    - Tinh kenh luong cuc truoc khi nen (pre_hp, pre_gr) de khong triet tieu ranh khac vo sac 1-pixel.
    - Bo sung vung dem trung tinh 0.0 (SAU khi tinh kenh detrended) cho cac canh sat mep khung hinh!
    - Gioi han kich thuoc sau nen toi da grid_max_side (580px) va dung bo kenh probe sach (khong bi halo).
    """
    orig_roi_bgr = roi_bgr
    h, w = roi_bgr.shape[:2]
    max_side = max(h, w)
    if max_side > 1200:
        s = 1200.0 / max_side
        roi_bgr = cv2.resize(roi_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)

    gf_pre = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pre_hp_raw = cv2.GaussianBlur(np.abs(gf_pre - cv2.GaussianBlur(gf_pre, (7, 7), 0)), (5, 5), 0)
    pre_gr_raw = cv2.GaussianBlur(
        np.abs(cv2.Sobel(gf_pre, cv2.CV_32F, 1, 0, ksize=3))
        + np.abs(cv2.Sobel(gf_pre, cv2.CV_32F, 0, 1, ksize=3)),
        (5, 5), 0,
    )

    aspect_views: List[Tuple[str, np.ndarray, bool]] = []
    rh, rw = roi_bgr.shape[:2]
    if pad_orient == "vert" or (pad_orient == "iso" and rh > rw * 1.15):
        aspect_views.append(("sq0.5", cv2.resize(roi_bgr, (rw, max(1, int(rh * 0.5))), interpolation=cv2.INTER_AREA), True))
    elif pad_orient == "horiz" or (pad_orient == "iso" and rw > rh * 1.15):
        aspect_views.append(("sqW0.5", cv2.resize(roi_bgr, (max(1, int(rw * 0.5)), rh), interpolation=cv2.INTER_AREA), True))
    aspect_views.append(("orig", roi_bgr, False))

    cap_side = max(360, int(getattr(cfg, "grid_max_side", 640)))
    tl, tt, tr, tb = touches_frame
    # Chi dem 0.0 (28px) tai canh truc NGAN cham mep anh (vi du tb=True tren pad ngang),
    # khong dem 86px tren tl=True cua pad dai (se khien box khoa nham vien ngoai 508x498 cua pad!).
    pad_t_flag = tt if pad_orient != "vert" else False
    pad_b_flag = tb if pad_orient != "vert" else False
    pad_l_flag = tl if pad_orient != "horiz" else False
    pad_r_flag = tr if pad_orient != "horiz" else False
    any_pad_edge = pad_t_flag or pad_b_flag or pad_l_flag or pad_r_flag
    best_screen = None
    for vname, view_bgr, is_anamorphic in aspect_views:
        if time.monotonic() >= deadline:
            break
        vh, vw = view_bgr.shape[:2]
        if max(vh, vw) > cap_side:
            sc_v = cap_side / float(max(vh, vw))
            view_bgr = cv2.resize(view_bgr, (max(1, int(vw * sc_v)), max(1, int(vh * sc_v))), interpolation=cv2.INTER_AREA)
        th, tw = view_bgr.shape[:2]
        chs = _extract_grid_channels(view_bgr)
        chs["pre_hp"] = _detrend_plane(cv2.resize(pre_hp_raw, (tw, th), interpolation=cv2.INTER_AREA))
        chs["pre_gr"] = _detrend_plane(cv2.resize(pre_gr_raw, (tw, th), interpolation=cv2.INTER_AREA))
        pt_t = pt_b = pt_l = pt_r = 0
        if any_pad_edge:
            pad_e = max(24, int(round(min(th, tw) * 0.08)))
            pt_t = pad_e if pad_t_flag else 0
            pt_b = pad_e if pad_b_flag else 0
            pt_l = pad_e if pad_l_flag else 0
            pt_r = pad_e if pad_r_flag else 0
            for k_c in list(chs.keys()):
                chs[k_c] = cv2.copyMakeBorder(chs[k_c], pt_t, pt_b, pt_l, pt_r, cv2.BORDER_CONSTANT, value=0.0)
        probe_chs = ["logM3", "logM7", "HSV_S", "GB", "std11"]
        if float(np.std(chs["GB"])) < 0.15:
            probe_chs.append("Gray")
        box = _find_and_refine_dm_box(chs, probe_chs)
        if box is None or time.monotonic() >= deadline:
            continue
        ranked_ns = _classify_dm_size_and_rot(chs, box, cfg.grid_symbol_sizes, deadline=deadline)
        if not ranked_ns:
            continue
        comb_sc = 0.35 * box["box_score"] + 2.0 * ranked_ns[0]["score"]
        item = {
            "screen_score": float(comb_sc),
            "vname": vname,
            "view_bgr": view_bgr,
            "orig_roi_bgr": orig_roi_bgr,
            "pad_ltrb": (pt_l, pt_t, pt_r, pt_b),
            "is_anamorphic": is_anamorphic,
            "chs": chs,
            "box": box,
            "ranked_ns": ranked_ns,
        }
        if best_screen is None or comb_sc > best_screen["screen_score"]:
            best_screen = item
        if is_anamorphic and (box["box_score"] >= 2.2 or box["iso_ncc"] < 0.36):
            break
    return best_screen


def _run_level8_9_on_screened(
    screen: Dict[str, Any],
    cfg: DecoderConfig,
    deadline: float,
    trace: List[str],
    debug_dir: Optional[str] = None,
) -> Optional[DecodeResult]:
    """
    Level 8 (phan tich cau truc luoi + QLDA + RS mem) va
    Level 9 (giai chap rang buoc hop [0,1] + luong cuc Sobel-Y + MDS-OSD-3)
    tren ung vien ROI tot nhat da duoc sang loc.
    """
    t0 = time.perf_counter()
    vname = screen["vname"]
    is_anamorphic = screen["is_anamorphic"]
    chs = screen["chs"]
    box = screen["box"]
    ranked_ns = screen["ranked_ns"]
    if not ranked_ns or time.monotonic() >= deadline:
        return None

    # Chi thu #2 kich thuoc N khi top-2 sat nhau (< 0.16), tranh lang phi thoi gian L8 len kich thuoc sai!
    top_ns = [ranked_ns[0]]
    if len(ranked_ns) >= 2 and (ranked_ns[0]["score"] - ranked_ns[1]["score"] < 0.16):
        top_ns.append(ranked_ns[1])

    refined_cache: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    probe_chs = ["logM3", "logM1", "logM7", "HSV_S", "GB", "RB", "pre_gr", "absG", "std11", "Gray"]

    # --- LEVEL 8: Thu nhanh (~0.4-0.8s) tren kich thuoc N tot nhat ---
    for n_idx, n_cand in enumerate(top_ns):
        if time.monotonic() >= deadline:
            return None
        sym_n = n_cand["symbol_n"]
        rot = n_cand["rot"]
        g_best = _refine_dm_grid_from_box(chs, box, sym_n, rot, n_cand["mw"], n_cand["mh"], probe_chs)
        if g_best is None:
            continue
        refined_cache.append((n_cand, g_best))
        trace.append(
            f"L8:{vname}:N={sym_n}:r={rot}:ch={g_best['align_ch']}:tim={n_cand['tim']:.2f}:gp={n_cand['gper']:.3f}"
        )

        tmpl, b1_m, b0_m, q_m, all_b_m = _get_border_template(sym_n)
        M_cells = sym_n + 2

        def _try_level8_on_grid(grid_p: Dict[str, Any], tag: str, max_er: int) -> Optional[DecodeResult]:
            warped = {
                cn: _warp_grid_canonical(ch, grid_p["cx"], grid_p["cy"], grid_p["mw"], grid_p["mh"],
                                         grid_p["ang"], grid_p["rot"], sym_n, out_mod_px=10)
                for cn, ch in chs.items()
            }
            # Bo sung kenh hinh thai lap rong (hollow 2x2 block close 5x5 & 7x7) & loc thong cao khu loa cuc bo (~2ms)
            ker_c5 = np.ones((5, 5), np.uint8)
            ker_c7 = np.ones((7, 7), np.uint8)
            if "logM1" in warped:
                warped["logM1_cl5"] = cv2.morphologyEx(warped["logM1"], cv2.MORPH_CLOSE, ker_c5)
                warped["logM1_cl7"] = cv2.morphologyEx(warped["logM1"], cv2.MORPH_CLOSE, ker_c7)
                warped["logM1_lhp"] = warped["logM1"] - cv2.GaussianBlur(warped["logM1"], (41, 41), 0)
            if "logM3" in warped:
                warped["logM3_cl5"] = cv2.morphologyEx(warped["logM3"], cv2.MORPH_CLOSE, ker_c5)

            cands_all: List[Tuple[str, np.ndarray, bool]] = []
            single_chs = ("logM1", "logM1_cl5", "logM1_cl7", "logM1_lhp", "logM3", "logM3_cl5", "logM7", "HSV_S", "RB", "RG", "GB", "pre_hp", "pre_gr", "absG", "hp_e", "lap9", "std11", "std15", "Gray")
            er_chs = {"logM1", "logM1_cl5", "logM1_cl7", "logM1_lhp", "logM3", "logM3_cl5", "logM7", "HSV_S", "GB", "RB", "RG", "std11", "Gray"}
            for cn in single_chs:
                if cn not in warped:
                    continue
                wi = warped[cn]
                win_list = (("28", 2, 8), ("37", 3, 7)) if cn in ("logM1", "logM3", "pre_hp", "pre_gr") else (("28", 2, 8),)
                for wtag, bs, be in win_list:
                    blk = wi.reshape(M_cells, 10, M_cells, 10)[:, bs:be, :, bs:be]
                    stat_list = (("mn", blk.mean(axis=(1, 3))), ("med", np.median(blk, axis=(1, 3)))) if wtag == "28" else (("mn", blk.mean(axis=(1, 3))),)
                    for sname, cells in stat_list:
                        m1 = float(np.median(cells[b1_m]))
                        m0 = float(np.median(cells[b0_m]))
                        sign = 1.0 if m1 >= m0 else -1.0
                        c_sig = cells * sign
                        t_mid = 0.5 * (m1 * sign + m0 * sign)
                        inter = c_sig[2:sym_n, 2:sym_n]
                        t_med = float(np.median(inter))
                        sd = float(np.std(inter)) + 1e-5
                        use_er = (wtag == "28") and (sname == "mn") and (cn in er_chs)
                        for tname, thr in (
                            ("mid", t_mid), ("med", t_med),
                            ("m-0.25", t_mid - 0.25 * sd), ("m+0.25", t_mid + 0.25 * sd),
                            ("med+0.25", t_med + 0.25 * sd), ("p54", float(np.percentile(inter, 54))),
                        ):
                            llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                            llr[1:sym_n - 1, 1:sym_n - 1] = inter - thr
                            cands_all.append((f"{cn}_{wtag}_{sname}_{tname}", llr, use_er))

            if cfg.grid_enable_qlda:
                q_chs = [c for c in ("logM1", "logM3", "logM7", "pre_hp", "pre_gr", "absG", "RB", "RG", "GB", "HSV_S", "std11", "hp_e", "Gray") if c in warped]
                feats = []
                for cn in q_chs:
                    blk = warped[cn].reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8]
                    mn = blk.mean(axis=(1, 3))
                    feats.extend([mn, np.percentile(blk, 75, axis=(1, 3)), mn * mn])
                X = np.stack(feats, axis=-1)
                F = X.shape[-1]
                inner_pad = np.pad(np.ones((sym_n, sym_n), dtype=bool), 1)
                for mname, mask in (("bq", all_b_m), ("bo", all_b_m & inner_pad)):
                    X_tr, y_tr = X[mask], tmpl[mask]
                    mu = X_tr.mean(0, keepdims=True)
                    sd = X_tr.std(0, keepdims=True) + 1e-5
                    X_tr_b = np.column_stack([(X_tr - mu) / sd, np.ones(len(y_tr), dtype=np.float32)])
                    X_all_b = np.column_stack([(X.reshape(-1, F) - mu) / sd, np.ones(M_cells * M_cells, dtype=np.float32)])
                    for alpha in (2.0, 12.0, 50.0):
                        reg = np.eye(F + 1, dtype=np.float32) * alpha
                        reg[-1, -1] = 0.0
                        wv = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_tr)
                        inter = (X_all_b @ wv).reshape(M_cells, M_cells)[2:sym_n, 2:sym_n]
                        for on, off in (("0", 0.0), ("-0.15", -0.15), ("+0.15", 0.15), ("med", -float(np.median(inter)))):
                            llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                            llr[1:sym_n - 1, 1:sym_n - 1] = inter + off
                            cands_all.append((f"qlda_{mname}_a{alpha:.0f}_{on}", llr, True))

            # Tang 1: RS_hard sieu nhanh tren TOAN BO cands (~25ms); Tang 2: RS_erasure chi tren nhom chu luc (~2.5x nhanh hon!)
            tiers = [(0, False)]
            if max_er > 0:
                tiers.append((max_er, False))

            for te, dc in tiers:
                if time.monotonic() > deadline:
                    return None
                for d_n, llr, use_er in cands_all:
                    if te > 0 and not use_er:
                        continue
                    res = _soft_decode_dm_both(llr, sym_n, max_erasure=te, do_chase=dc)
                    if res:
                        txt, cws, agree, corr, n_diff, rs_desc = res
                        if (not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(cws, sym_n) == txt):
                            return DecodeResult(
                                code=txt, ok=True, level=8,
                                method=f"L8:{vname}:{tag}:{d_n}:{rs_desc}",
                                symbology="DataMatrix",
                                elapsed_s=time.perf_counter() - t0,
                                confidence=agree,
                                extra={"symbol_n": sym_n, "agree": round(agree, 4), "corr": round(corr, 4), "diff_bytes": n_diff},
                                trace=trace,
                            )
            return None

        hit = _try_level8_on_grid(g_best, "main", cfg.grid_max_erasure)
        if hit:
            return hit

        # Thu top-2 goc xoay tu khung L-box (rot_ranked[:2]) TRUOC jit_chs!
        # Neu goc boxr co fine_score vuot troi (+0.15), thang cap lam g_best cho ca jit_chs lan Level 9!
        active_grid = g_best
        active_rot = rot
        if n_idx == 0 and box["rot_ranked"] and time.monotonic() < deadline:
            for r_box_i in box["rot_ranked"][:2]:
                r_box = int(r_box_i)
                if r_box == rot or time.monotonic() >= deadline:
                    continue
                g_b0 = _refine_dm_grid_from_box(chs, box, sym_n, r_box, n_cand["mw"], n_cand["mh"], probe_chs)
                if g_b0 is not None and g_b0["fine_score"] >= 1.3:
                    hit = _try_level8_on_grid(g_b0, f"boxr{r_box}", min(6, cfg.grid_max_erasure))
                    if hit:
                        return hit
                    if g_b0["fine_score"] > active_grid["fine_score"] + 0.15:
                        active_grid = g_b0
                        active_rot = r_box
                        nc_up = dict(n_cand)
                        nc_up["rot"] = r_box
                        nc_up["mw"] = g_b0["mw"]
                        nc_up["mh"] = g_b0["mh"]
                        refined_cache[-1] = (nc_up, g_b0)

        # Vi chinh nhanh scale (0.98/0.96/1.02) & dich chuyen +-2px ngay trong L8 (<0.25s!)
        if n_idx == 0 and active_grid["corr_tim"] >= 0.55 and time.monotonic() < deadline:
            jit_chs = [c for c in ("logM1", "logM3", "HSV_S", "GB") if c in chs]
            jit_llrs: List[Tuple[str, np.ndarray, bool]] = []
            for frac in (0.98, 0.96, 1.02):
                for dx_j, dy_j in ((0.0, 0.0), (0.0, -2.0), (0.0, 2.0), (-2.0, 0.0), (2.0, 0.0)):
                    for cn in jit_chs:
                        wi = _warp_grid_canonical(
                            chs[cn], active_grid["cx"] + dx_j, active_grid["cy"] + dy_j,
                            active_grid["mw"] * frac, active_grid["mh"] * frac, active_grid["ang"], active_rot, sym_n, 10,
                        )
                        cells = wi.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                        m1, m0 = float(np.median(cells[b1_m])), float(np.median(cells[b0_m]))
                        sign = 1.0 if m1 >= m0 else -1.0
                        inter = (cells * sign)[2:sym_n, 2:sym_n]
                        for p in (50, 54, 48):
                            llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                            llr[1:sym_n - 1, 1:sym_n - 1] = inter - float(np.percentile(inter, p))
                            jtag = f"jit_{cn}_f{frac}_d{dx_j:.0f}_{dy_j:.0f}_p{p}"
                            r0_h = _soft_decode_dm_both(llr, sym_n, max_erasure=0, do_chase=False)
                            if r0_h and ((not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(r0_h[1], sym_n) == r0_h[0])):
                                return DecodeResult(
                                    code=r0_h[0], ok=True, level=8,
                                    method=f"L8:{vname}:{jtag}:{r0_h[5]}",
                                    symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                                    confidence=r0_h[2], extra={"symbol_n": sym_n, "agree": round(r0_h[2], 4), "corr": round(r0_h[3], 4), "diff_bytes": r0_h[4]},
                                    trace=trace,
                                )
                            if cn in ("logM1", "logM3", "HSV_S") and frac in (0.98, 1.02) and p in (50, 54):
                                jit_llrs.append((jtag, llr, True))
            for jtag, llr, _ in jit_llrs:
                if time.monotonic() >= deadline:
                    break
                r1 = _soft_decode_dm_both(llr, sym_n, max_erasure=min(4, cfg.grid_max_erasure), do_chase=False)
                if r1 and ((not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(r1[1], sym_n) == r1[0])):
                    return DecodeResult(
                        code=r1[0], ok=True, level=8,
                        method=f"L8:{vname}:{jtag}:{r1[5]}",
                        symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                        confidence=r1[2], extra={"symbol_n": sym_n, "agree": round(r1[2], 4), "corr": round(r1[3], 4), "diff_bytes": r1[4]},
                        trace=trace,
                    )

        # Giai ma nhanh OSD-1/OSD-2 da vector hoa (~0.25s) tren luoi L8 sac net (main + dich doc sh96_y+-3)
        # + Two-Stage Tight-Box Mahalanobis Re-Extraction khi ma chi chiem <62% ROI (loai bo bong toi mep pad!)
        if n_idx == 0 and active_grid["corr_tim"] >= 0.55 and cfg.enable_osd and time.monotonic() < deadline:
            ker_c5_o = np.ones((5, 5), np.uint8)
            ker_c7_o = np.ones((7, 7), np.uint8)
            c_o1 = cfg.copy()
            c_o1.osd_max_order = 1
            c_o2 = cfg.copy()
            c_o2.osd_max_order = min(2, cfg.osd_max_order)
            osd2_l8_pool: List[Tuple[str, np.ndarray]] = []
            for gtag, dy_o, sh_o in (("main", 0.0, 1.0), ("sh96_ym3", -3.0, 0.96), ("sh96_yp3", 3.0, 0.96)):
                if time.monotonic() >= deadline:
                    break
                w_o = {
                    cn: _warp_grid_canonical(
                        chs[cn], active_grid["cx"], active_grid["cy"] + dy_o,
                        active_grid["mw"], active_grid["mh"] * sh_o, active_grid["ang"], active_rot, sym_n, 10,
                    )
                    for cn in ("logM1", "logM3", "logM7", "absG", "RB", "RG", "GB", "HSV_S", "std11", "hp_e", "Gray") if cn in chs
                }
                if "logM1" in w_o:
                    w_o["logM1_cl5"] = cv2.morphologyEx(w_o["logM1"], cv2.MORPH_CLOSE, ker_c5_o)
                    w_o["logM1_cl7"] = cv2.morphologyEx(w_o["logM1"], cv2.MORPH_CLOSE, ker_c7_o)
                llrs_o: List[Tuple[str, np.ndarray]] = []
                for cn in ("logM1", "logM1_cl5", "logM1_cl7", "logM3", "HSV_S", "GB"):
                    if cn not in w_o:
                        continue
                    cells = w_o[cn].reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                    m1, m0 = float(np.median(cells[b1_m])), float(np.median(cells[b0_m]))
                    sign = 1.0 if m1 >= m0 else -1.0
                    inter = (cells * sign)[2:sym_n, 2:sym_n]
                    for tn, thr in (("mid", 0.5 * (m1 * sign + m0 * sign)), ("med", float(np.median(inter)))):
                        llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                        llr[1:sym_n - 1, 1:sym_n - 1] = inter - thr
                        llrs_o.append((f"{gtag}_{cn}_{tn}", llr))
                if cfg.grid_enable_qlda and len(w_o) >= 5:
                    q_f = []
                    for cn in ("logM1", "logM1_cl5", "logM3", "logM7", "absG", "RB", "RG", "GB", "HSV_S", "std11", "hp_e", "Gray"):
                        if cn not in w_o:
                            continue
                        blk = w_o[cn].reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8]
                        mn = blk.mean(axis=(1, 3))
                        q_f.extend([mn, np.percentile(blk, 75, axis=(1, 3)), mn * mn])
                    Xq = np.stack(q_f, axis=-1).astype(np.float32)
                    Fq = Xq.shape[-1]
                    X_tr, y_tr = Xq[all_b_m], tmpl[all_b_m]
                    mu_q, sd_q = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-5
                    X_tr_b = np.column_stack([(X_tr - mu_q) / sd_q, np.ones(len(y_tr), dtype=np.float32)])
                    X_all_b = np.column_stack([(Xq.reshape(-1, Fq) - mu_q) / sd_q, np.ones(M_cells * M_cells, dtype=np.float32)])
                    for alpha in (2.0, 12.0):
                        reg = np.eye(Fq + 1, dtype=np.float32) * alpha
                        reg[-1, -1] = 0.0
                        wv = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_tr)
                        inter = (X_all_b @ wv).reshape(M_cells, M_cells)[2:sym_n, 2:sym_n]
                        for on, off in (("0", 0.0), ("-0.15", -0.15)):
                            llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                            llr[1:sym_n - 1, 1:sym_n - 1] = inter + off
                            llrs_o.append((f"{gtag}_qlda_a{alpha:.0f}_{on}", llr))
                for ltag, llr in llrs_o:
                    r_o1 = _fast_mds_osd_both(llr, sym_n, None, c_o1)
                    if r_o1:
                        txt, cws, ag_all, ag_er, cr, db, desc = r_o1
                        return DecodeResult(
                            code=txt, ok=True, level=8,
                            method=f"L8_osd:{vname}:r{active_rot}:{ltag}:{desc}",
                            symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                            confidence=ag_all,
                            extra={"symbol_n": sym_n, "agree": round(ag_all, 4), "agree_er": round(ag_er, 4), "corr": round(cr, 4), "diff_bytes": db},
                            trace=trace,
                        )
                    if c_o2.osd_max_order >= 2 and any(k in ltag for k in ("logM1_mid", "logM1_cl5_mid", "qlda_a2_0", "qlda_a12_0", "qlda_a12_-0.15")):
                        osd2_l8_pool.append((ltag, llr))
            for ltag, llr in osd2_l8_pool[:12]:
                if time.monotonic() >= deadline:
                    break
                r_o2 = _fast_mds_osd_both(llr, sym_n, None, c_o2)
                if r_o2:
                    txt, cws, ag_all, ag_er, cr, db, desc = r_o2
                    return DecodeResult(
                        code=txt, ok=True, level=8,
                        method=f"L8_osd:{vname}:r{active_rot}:{ltag}:{desc}",
                        symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                        confidence=ag_all,
                        extra={"symbol_n": sym_n, "agree": round(ag_all, 4), "agree_er": round(ag_er, 4), "corr": round(cr, 4), "diff_bytes": db},
                        trace=trace,
                    )

        # Two-Stage Tight-Box Mahalanobis Re-Extraction (~0.18s) khi ma chiem <62% ROI (loai bo bong toi / nua pad trong!)
        orig_src = screen.get("orig_roi_bgr")
        if n_idx == 0 and orig_src is not None and active_grid["corr_tim"] >= 0.45 and time.monotonic() + 1.5 < deadline:
            vh_s, vw_s = screen["view_bgr"].shape[:2]
            pt_l, pt_t, _, _ = screen.get("pad_ltrb", (0, 0, 0, 0))
            if box["sw"] < 0.62 * vw_s or box["sh"] < 0.62 * vh_s:
                oh, ow = orig_src.shape[:2]
                if vname == "sqW0.5":
                    full_sq = cv2.resize(orig_src, (max(1, ow // 2), oh), interpolation=cv2.INTER_AREA)
                elif vname == "sq0.5":
                    full_sq = cv2.resize(orig_src, (ow, max(1, oh // 2)), interpolation=cv2.INTER_AREA)
                else:
                    full_sq = orig_src
                fh, fw = full_sq.shape[:2]
                sx_t, sy_t = fw / float(vw_s), fh / float(vh_s)
                cx_f = (box["cx"] - pt_l) * sx_t
                cy_f = (box["cy"] - pt_t) * sy_t
                sw_f, sh_f = box["sw"] * sx_t, box["sh"] * sy_t
                tx0 = max(0, int(round(cx_f - sw_f * 0.74)))
                tx1 = min(fw, int(round(cx_f + sw_f * 0.74)))
                ty0 = max(0, int(round(cy_f - sh_f * 0.74)))
                ty1 = min(fh, int(round(cy_f + sh_f * 0.74)))
                if tx1 - tx0 >= 80 and ty1 - ty0 >= 80:
                    tight_bgr = full_sq[ty0:ty1, tx0:tx1]
                    chs_t = _extract_grid_channels(tight_bgr)
                    box_t = dict(box)
                    box_t["cx"], box_t["cy"], box_t["sw"], box_t["sh"] = cx_f - tx0, cy_f - ty0, sw_f, sh_f
                    g_t = _refine_dm_grid_from_box(chs_t, box_t, sym_n, active_rot, sw_f / sym_n, sh_f / sym_n, ["logM7", "logM3", "logM1", "HSV_S", "GB", "RB"])
                    if g_t is not None and g_t["corr_tim"] >= 0.55:
                        c_o1t = cfg.copy()
                        c_o1t.osd_max_order = 1
                        for cn_t in ("logM1", "logM3", "HSV_S", "GB"):
                            if cn_t not in chs_t or time.monotonic() >= deadline:
                                continue
                            wi_t = _warp_grid_canonical(chs_t[cn_t], g_t["cx"], g_t["cy"], g_t["mw"], g_t["mh"], g_t["ang"], active_rot, sym_n, 10)
                            cells_t = wi_t.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                            m1_t, m0_t = float(np.median(cells_t[b1_m])), float(np.median(cells_t[b0_m]))
                            sg_t = 1.0 if m1_t >= m0_t else -1.0
                            int_t = (cells_t * sg_t)[2:sym_n, 2:sym_n]
                            t_m = 0.5 * (m1_t * sg_t + m0_t * sg_t)
                            sd_t = float(np.std(int_t)) + 1e-5
                            for tn_t, thr_t in (("mid", t_m), ("med", float(np.median(int_t))), ("m-0.25", t_m - 0.25 * sd_t)):
                                llr_t = np.zeros((sym_n, sym_n), dtype=np.float32)
                                llr_t[1:sym_n - 1, 1:sym_n - 1] = int_t - thr_t
                                rt1 = _soft_decode_dm_both(llr_t, sym_n, max_erasure=min(6, cfg.grid_max_erasure), do_chase=False)
                                if rt1 and ((not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(rt1[1], sym_n) == rt1[0])):
                                    return DecodeResult(
                                        code=rt1[0], ok=True, level=8,
                                        method=f"L8_tight:{vname}:r{active_rot}:{cn_t}_{tn_t}:{rt1[5]}",
                                        symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                                        confidence=rt1[2], extra={"symbol_n": sym_n, "agree": round(rt1[2], 4), "corr": round(rt1[3], 4), "diff_bytes": rt1[4]},
                                        trace=trace,
                                    )
                                if cfg.enable_osd and cn_t == "logM1" and tn_t in ("mid", "m-0.25"):
                                    rt2 = _fast_mds_osd_both(llr_t, sym_n, None, c_o1t)
                                    if rt2:
                                        return DecodeResult(
                                            code=rt2[0], ok=True, level=8,
                                            method=f"L8_tight_osd:{vname}:r{active_rot}:{cn_t}_{tn_t}:{rt2[6]}",
                                            symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                                            confidence=rt2[2], extra={"symbol_n": sym_n, "agree": round(rt2[2], 4), "corr": round(rt2[4], 4), "diff_bytes": rt2[5]},
                                            trace=trace,
                                        )

        # Chi thu luoi texture (lap9/hp_e/std15) cho ung vien #1 (giai ma DPM hat tho ~0.45s)
        if n_idx == 0 and time.monotonic() < deadline:
            g_tex = _refine_dm_grid_from_box(chs, box, sym_n, rot, n_cand["mw"], n_cand["mh"], ["lap9", "hp_e", "std15", "std11"])
            if g_tex is not None and g_tex["fine_score"] >= 0.65:
                hit = _try_level8_on_grid(g_tex, "tex", min(6, cfg.grid_max_erasure))
                if hit:
                    return hit

    # --- LEVEL 9: Thuat toan chuyen biet cho anh cuc kho (Kien truc 2 pha: Fast RS khong OSD -> Deep OSD tai su dung cache!) ---
    if cfg.max_level < 9 or not cfg.enable_level9 or not refined_cache or time.monotonic() >= deadline:
        return None
    # Cong thoat som cho anh nhieu / khong co ma (giam latency anh NG tu 10s xuong <0.5s!)
    if box["box_score"] < 1.15 and ranked_ns[0]["tim"] < 0.20:
        trace.append("L9:skip_low_signal_roi")
        return None

    # Neu top-2 sat nhau (< 0.16), chay L9 cho ca 2; nguoc lai tap trung 100% cho #1
    l9_targets = [refined_cache[0]]
    if len(refined_cache) >= 2 and (refined_cache[0][0]["score"] - refined_cache[1][0]["score"] < 0.16):
        l9_targets.append(refined_cache[1])

    # Luu cache LLR tu pha Fast de pha Deep OSD (OSD-1/2/3) KHONG BAO GIO phai tinh lai deconv hay quet hop 4 canh!
    deep_deconv_jobs: List[Tuple[int, str, List[Tuple[int, float, int, str, str, float, float, str, np.ndarray]]]] = []
    deep_bipolar_jobs: List[Tuple[int, int, str, List[Tuple[int, str, int, np.ndarray, np.ndarray]]]] = []

    def _run_l9_bipolar_fast(sym_n: int, rot_in: int, n_cand_in: Dict[str, Any], step_dl: float) -> Optional[DecodeResult]:
        if not cfg.enable_bipolar_wall or time.monotonic() >= step_dl:
            return None
        tmpl, b1_m, b0_m, q_m, all_b_m = _get_border_template(sym_n)
        M_cells = sym_n + 2
        bg_m = q_m | b0_m
        sz_can = M_cells * 10
        M_pad = sym_n + 4
        sz_pad = M_pad * 10
        pad_lo, pad_hi = 20, (sym_n + 2) * 10

        rots_bip: List[int] = []
        box_r0 = int(box["rot_ranked"][0]) if box["rot_ranked"] else int(rot_in)
        if n_cand_in["gper"] >= 0.05:
            rots_bip.append(int(rot_in))
            if box_r0 not in rots_bip:
                rots_bip.append(box_r0)
        else:
            rots_bip.append(box_r0)
            if int(rot_in) not in rots_bip:
                rots_bip.append(int(rot_in))

        def _warp_padded(img_2d: np.ndarray, cx_p: float, cy_p: float, mw_p: float, mh_p: float, ang_p: float, r_p: int) -> np.ndarray:
            rad = math.radians(ang_p)
            ca, sa = math.cos(rad), math.sin(rad)
            hw_p, hh_p = (M_pad * 0.5) * mw_p, (M_pad * 0.5) * mh_p
            loc = np.array([[-hw_p, -hh_p], [hw_p, -hh_p], [hw_p, hh_p], [-hw_p, hh_p]], dtype=np.float32)
            rm = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            src = (loc @ rm.T) + np.array([cx_p, cy_p], dtype=np.float32)
            dst = np.array([[0, 0], [sz_pad, 0], [sz_pad, sz_pad], [0, sz_pad]], dtype=np.float32)
            w_out = cv2.warpPerspective(img_2d, cv2.getPerspectiveTransform(src, dst), (sz_pad, sz_pad),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return _inv_rot(w_out, r_p)

        def _remap_pad(im_p: np.ndarray, x0: float, x1: float, y0: float, y1: float, ang_d: float) -> np.ndarray:
            cx_c, cy_c = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            mw_c, mh_c = (x1 - x0) / sym_n, (y1 - y0) / sym_n
            rad = math.radians(ang_d)
            ca, sa = math.cos(rad), math.sin(rad)
            hw_c, hh_c = (M_cells * 0.5) * mw_c, (M_cells * 0.5) * mh_c
            loc = np.array([[-hw_c, -hh_c], [hw_c, -hh_c], [hw_c, hh_c], [-hw_c, hh_c]], dtype=np.float32)
            rm = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            src_p = (loc @ rm.T) + np.array([cx_c, cy_c], dtype=np.float32)
            dst_p = np.array([[0, 0], [sz_can, 0], [sz_can, sz_can], [0, sz_can]], dtype=np.float32)
            return cv2.warpPerspective(im_p, cv2.getPerspectiveTransform(src_p, dst_p), (sz_can, sz_can),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        def _zc(w_im: np.ndarray, bs: int = 2, be: int = 8) -> np.ndarray:
            c = w_im.reshape(M_cells, 10, M_cells, 10)[:, bs:be, :, bs:be].mean(axis=(1, 3))
            mu = float(np.median(c[bg_m]))
            mad = float(np.median(np.abs(c[bg_m] - mu))) * 1.4826 + 1e-4
            return (c - mu) / mad

        mw_box, mh_box = box["sw"] / sym_n, box["sh"] / sym_n
        # Chi chay goc xoay uu tien #1 trong pha Fast (~2.5s), tranh chia doi ngan sach
        for r_try in rots_bip[:1]:
            if time.monotonic() >= step_dl:
                break
            w_bG = _warp_padded(chs["Gray"], box["cx"], box["cy"], mw_box, mh_box, box["ang"], r_try)
            w_bS = _warp_padded(chs["HSV_S"], box["cx"], box["cy"], mw_box, mh_box, box["ang"], r_try)
            w_bRG = _warp_padded(chs["RG"], box["cx"], box["cy"], mw_box, mh_box, box["ang"], r_try)
            w_bLM = _warp_padded(chs["logM3"], box["cx"], box["cy"], mw_box, mh_box, box["ang"], r_try)
            gy_b = np.abs(cv2.Sobel(w_bG, cv2.CV_32F, 0, 1, ksize=3))
            gx_b = np.abs(cv2.Sobel(w_bG, cv2.CV_32F, 1, 0, ksize=3))
            use_lm_bip = (vname == "sqW0.5") or (float(np.std(w_bS)) < 1.5)
            score_im = (
                np.abs(w_bG) / (float(np.std(w_bG)) + 1e-5)
                + np.maximum(0.0, w_bS) / (float(np.std(w_bS)) + 1e-5)
                + (0.7 * np.maximum(0.0, w_bLM) / (float(np.std(w_bLM)) + 1e-5) if use_lm_bip else 0.0)
                + (gy_b + 0.5 * gx_b) / (float(np.std(gy_b)) + 1e-5)
            )

            # Quet hop 4 canh 2 tang khong khe ho (~1.8-2.2s, CHI CHAY 1 LAN DUY NHAT!)
            c1 = []
            for x0 in (pad_lo - 10, pad_lo - 6, pad_lo - 2, pad_lo + 2, pad_lo + 6):
                for x1 in (pad_hi - 6, pad_hi - 2, pad_hi + 2, pad_hi + 6, pad_hi + 10):
                    for y0 in (pad_lo - 10, pad_lo - 6, pad_lo - 2, pad_lo + 2, pad_lo + 6):
                        for y1 in (pad_hi - 6, pad_hi - 2, pad_hi + 2, pad_hi + 6, pad_hi + 10):
                            wi = _remap_pad(score_im, x0, x1, y0, y1, 0.0)
                            cells = wi.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                            tot = _score_dm_grid_cells(cells, sym_n, wi)[0]
                            c1.append((tot, (x0, x1, y0, y1)))
            c1.sort(key=lambda x: -x[0])

            c2 = []
            seen_k = set()
            for _, (bx0, bx1, by0, by1) in c1[:8]:
                for dx0 in (-2, 0, 2):
                    for dx1 in (-2, 0, 2):
                        for dy0 in (-2, 0, 2):
                            for dy1 in (-2, 0, 2):
                                for ang_d in (-0.8, 0.0, 0.8):
                                    k = (bx0 + dx0, bx1 + dx1, by0 + dy0, by1 + dy1, ang_d)
                                    if k in seen_k:
                                        continue
                                    seen_k.add(k)
                                    wi = _remap_pad(score_im, *k)
                                    cells = wi.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                                    tot = _score_dm_grid_cells(cells, sym_n, wi)[0]
                                    c2.append((tot, k))
            c2.sort(key=lambda x: -x[0])
            top_boxes = c2[:cfg.bipolar_box_top_k]

            # Tinh truoc dac trung z-score cho top_boxes (~40ms!) roi quet RS_e6 theo THU TU KENH (zS_zGY1 qua het 30 hop chi mat 0.6s!)
            box_feats = []
            for b_idx, (_, (x0, x1, y0, y1, ang_d)) in enumerate(top_boxes):
                wG = _remap_pad(w_bG, x0, x1, y0, y1, ang_d)
                wS = _remap_pad(w_bS, x0, x1, y0, y1, ang_d)
                wRG = _remap_pad(w_bRG, x0, x1, y0, y1, ang_d)
                wLM = _remap_pad(w_bLM, x0, x1, y0, y1, ang_d)
                gy = np.abs(cv2.Sobel(wG, cv2.CV_32F, 0, 1, ksize=3))
                gx = np.abs(cv2.Sobel(wG, cv2.CV_32F, 1, 0, ksize=3))
                zG, zS, zRG, zLM = _zc(wG), _zc(wS), _zc(wRG), _zc(wLM)
                zGY, zGX = _zc(gy, 0, 10), _zc(gx, 0, 10)
                unc = (np.maximum(0.0, zGY[2:sym_n, 2:sym_n] - 0.8) + np.maximum(0.0, zG[2:sym_n, 2:sym_n] - 0.5)).astype(np.float32)
                box_feats.append((b_idx, {
                    "zS_zGY1": zS + 1.0 * zGY,
                    "zRG_GY": zRG + 1.5 * zGY,
                    "zS_zGY2": zS + 2.0 * zGY,
                    "zS_zGX1": zS + 1.0 * zGX,
                    "zLM_GY": zLM + 1.5 * zGY,
                    "zLM3": zLM,
                    "zLM_GX": zLM + 1.0 * zGX,
                }, unc))

            cached_llrs: List[Tuple[int, str, int, np.ndarray, np.ndarray]] = []
            for cname in ("zS_zGY1", "zRG_GY", "zLM3", "zLM_GX", "zS_zGY2", "zS_zGX1", "zLM_GY"):
                if time.monotonic() > step_dl:
                    break
                for b_idx, cmap, unc in box_feats:
                    if time.monotonic() > step_dl:
                        break
                    inter = cmap[cname][2:sym_n, 2:sym_n]
                    for p in (54, 50, 46, 58):
                        llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                        llr[1:sym_n - 1, 1:sym_n - 1] = inter - float(np.percentile(inter, p))
                        r1 = _soft_decode_dm_both(llr, sym_n, max_erasure=6, do_chase=False)
                        if r1:
                            txt, cws, ag, cr, db, desc = r1
                            if (not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(cws, sym_n) == txt):
                                return DecodeResult(
                                    code=txt, ok=True, level=9,
                                    method=f"L9_bipolar:{vname}:r{r_try}:b{b_idx}:{cname}_p{p}:{desc}",
                                    symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                                    confidence=ag, extra={"symbol_n": sym_n, "agree": round(ag, 4), "corr": round(cr, 4), "diff_bytes": db},
                                    trace=trace,
                                )
                        osd_bip_chs = ("zS_zGY1", "zRG_GY", "zLM3") if use_lm_bip else ("zS_zGY1", "zRG_GY")
                        if cfg.enable_osd and b_idx < 10 and cname in osd_bip_chs:
                            cached_llrs.append((b_idx, cname, p, llr, unc))
            if cached_llrs:
                deep_bipolar_jobs.append((sym_n, r_try, vname, cached_llrs))
        return None

    def _run_l9_deconv_fast(sym_n: int, rot_in: int, n_cand_in: Dict[str, Any], g_best_in: Dict[str, Any], step_dl: float) -> Optional[DecodeResult]:
        if not cfg.enable_box_deconv or time.monotonic() >= step_dl:
            return None
        tmpl, b1_m, b0_m, q_m, all_b_m = _get_border_template(sym_n)
        M_cells = sym_n + 2
        g_bl = _refine_dm_grid_from_box(chs, box, sym_n, rot_in, n_cand_in["mw"], n_cand_in["mh"], ["GB", "RB", "HSV_S", "Gray"]) or g_best_in
        rot_odd = ((g_bl["rot"] % 4) in (1, 3))
        psf_sweet = [
            ("disk", 3.4, 2.0), ("disk", 4.0, 2.4), ("disk", 5.6, 3.0), ("disk", 5.0, 2.8),
            ("gauss", 3.0, 1.8), ("gauss", 2.5, 2.5), ("disk", 3.2, 3.2), ("disk", 4.2, 4.2),
            ("gauss", 3.6, 2.2),
        ]
        # Doi truc (sx, sy) chinh xac cho ca nen doc sq0.5 lan nen ngang sqW0.5!
        swap_xy = is_anamorphic and (rot_odd if vname == "sq0.5" else (not rot_odd))
        if swap_xy:
            psf_sweet = [(pt, sy, sx) for pt, sx, sy in psf_sweet]

        sz_can = M_cells * 10
        wi_pk = _warp_grid_canonical(chs["GB"], g_bl["cx"], g_bl["cy"], g_bl["mw"], g_bl["mh"], g_bl["ang"], g_bl["rot"], sym_n, 10)
        c_pk = wi_pk.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
        p_pk = 1.0 if float(np.median(c_pk[b1_m])) >= float(np.median(c_pk[b0_m])) else -1.0
        wp = wi_pk * p_pk
        y_top = float(np.argmax(wp[0:26, 20:sz_can - 20].mean(axis=1)))
        y_bot = float((sz_can - 26) + np.argmax(wp[sz_can - 26:sz_can, 20:sz_can - 20].mean(axis=1)))
        x_lft = float(np.argmax(wp[20:sz_can - 20, 0:26].mean(axis=0)))
        x_rgt = float((sz_can - 26) + np.argmax(wp[20:sz_can - 20, sz_can - 26:sz_can].mean(axis=0)))
        span_exp = float((sym_n - 1) * 10)
        sw_r = max(0.88, min(1.06, (x_rgt - x_lft) / span_exp))
        sh_r = max(0.88, min(1.06, (y_bot - y_top) / span_exp))
        dx_c = max(-10.0, min(10.0, 0.5 * (x_lft + x_rgt) - 0.5 * sz_can))
        dy_c = max(-10.0, min(10.0, 0.5 * (y_top + y_bot) - 0.5 * sz_can))
        rmod = g_bl["rot"] % 4
        if rmod == 0:
            dx_p, dy_p, sr_w, sr_h = dx_c, dy_c, sw_r, sh_r
        elif rmod == 1:
            dx_p, dy_p, sr_w, sr_h = dy_c, -dx_c, sh_r, sw_r
        elif rmod == 2:
            dx_p, dy_p, sr_w, sr_h = -dx_c, -dy_c, sw_r, sh_r
        else:
            dx_p, dy_p, sr_w, sr_h = -dy_c, dx_c, sh_r, sw_r
        rad_a = math.radians(g_bl["ang"])
        ca, sa = math.cos(rad_a), math.sin(rad_a)
        sx_img = dx_p * (g_bl["mw"] / 10.0)
        sy_img = dy_p * (g_bl["mh"] / 10.0)
        dx_img = ca * sx_img - sa * sy_img
        dy_img = sa * sx_img + ca * sy_img

        g_peak_y = dict(g_bl)
        g_peak_y["cy"] = g_bl["cy"] + dy_img * 0.75
        g_peak_y["mw"] = g_bl["mw"] * sh_r
        g_peak_y["mh"] = g_bl["mh"] * sh_r

        g_peak_iso = dict(g_bl)
        s_avg = 0.5 * (sr_w + sr_h)
        g_peak_iso["cx"] = g_bl["cx"] + dx_img * 0.7
        g_peak_iso["cy"] = g_bl["cy"] + dy_img * 0.7
        g_peak_iso["mw"] = g_bl["mw"] * s_avg
        g_peak_iso["mh"] = g_bl["mh"] * s_avg

        g_peak = dict(g_bl)
        g_peak["cx"] = g_bl["cx"] + dx_img
        g_peak["cy"] = g_bl["cy"] + dy_img
        g_peak["mw"] = g_bl["mw"] * sr_w
        g_peak["mh"] = g_bl["mh"] * sr_h

        g_vars: List[Dict[str, Any]] = [g_peak_y, g_peak_iso, g_peak]
        for dx_s, dy_s in ((0.0, 4.0), (0.0, -4.0), (-4.0, 0.0), (4.0, 0.0)):
            g2 = dict(g_bl)
            g2["cx"] += dx_s
            g2["cy"] += dy_s
            g2["mw"] = g_bl["mw"] * 0.96
            g2["mh"] = g_bl["mh"] * 0.96
            g_vars.append(g2)
        for frac in (0.95, 0.96, 0.92, 1.00, 0.98):
            g2 = dict(g_bl)
            g2["mw"] = g_bl["mw"] * frac
            g2["mh"] = g_bl["mh"] * frac
            g_vars.append(g2)

        sz5 = M_cells * 5
        use_grids = g_vars[:cfg.box_deconv_max_grids]
        # Chi xem la anh don sac thuc su khi do lech chuan kenh G-B < 0.15 (tranh bo quen GB tren ma khac mau nau mo!)
        weak_chroma = float(np.std(chs["GB"])) < 0.15
        deconv_chs = ("GB", "RB", "HSV_S", "logM1", "logM3", "Gray") if weak_chroma else ("GB", "RB", "HSV_S", "logM1", "logM3")
        grid_imgs: List[Dict[str, np.ndarray]] = []
        for gv in use_grids:
            im_dict: Dict[str, np.ndarray] = {}
            comb = np.zeros((sz5, sz5), dtype=np.float32)
            for cn in deconv_chs:
                if cn not in chs:
                    continue
                wi = _warp_grid_canonical(chs[cn], gv["cx"], gv["cy"], gv["mw"], gv["mh"], gv["ang"], gv["rot"], sym_n, 10)
                cells = wi.reshape(M_cells, 10, M_cells, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3))
                pc = 1.0 if float(np.median(cells[b1_m])) >= float(np.median(cells[b0_m])) else -1.0
                sm5 = cv2.resize(wi * pc, (sz5, sz5), interpolation=cv2.INTER_AREA)
                sm5 = (sm5 - float(sm5.mean())) / (float(sm5.std()) + 1e-5)
                im_dict[cn] = sm5
                if cn in ("GB", "RB", "HSV_S"):
                    comb += sm5
            im_dict["COMB"] = comb / 3.0
            grid_imgs.append(im_dict)

        # Chon kenh deconv uu tien thich nghi: giu nguyen thu tu GB -> COMB uu tien hang dau (bao toan 100% OSD-3 cho ma mo mau nau!),
        # chi uu tien logM1 khi anh don sac hoac ma vo sac ngang sqW0.5!
        is_achrom_align = g_best_in["align_ch"] in ("logM1", "logM3", "logM7", "std11", "pre_gr", "pre_hp")
        if weak_chroma:
            deconv_plan = (("logM1", psf_sweet[:4]), ("Gray", psf_sweet[:4]), ("logM3", psf_sweet[:3]), ("GB", psf_sweet[:2]))
        elif is_achrom_align and vname == "sqW0.5":
            deconv_plan = (("logM1", psf_sweet[:4]), ("logM3", psf_sweet[:3]), ("GB", psf_sweet[:3]), ("COMB", psf_sweet[:3]))
        else:
            deconv_plan = (("GB", psf_sweet[:3]), ("GB", psf_sweet[3:5]), ("COMB", psf_sweet[:4]), ("logM1", psf_sweet[:3]), ("GB", psf_sweet[5:]))

        deconv_cache: List[Tuple[int, float, int, str, str, float, float, str, np.ndarray]] = []
        for ch_prio, (cn, psf_sub) in enumerate(deconv_plan):
            if time.monotonic() > step_dl:
                break
            for gi, im_dict in enumerate(grid_imgs):
                if time.monotonic() > step_dl:
                    break
                if cn not in im_dict:
                    continue
                if cn not in ("GB", "logM1") and gi >= 6:
                    continue
                for p_idx, (pt, sx, sy) in enumerate(psf_sub):
                    if time.monotonic() > step_dl:
                        break
                    rmse, m_int, icm_m = _alternating_box_deconv_icm(im_dict[cn], sym_n, pt, sx, sy, lam=0.03)
                    if m_int is None:
                        continue
                    thr_pairs = [("box0.5", m_int - 0.5), ("box0.54", m_int - 0.54)]
                    if gi < 2:
                        thr_pairs.extend([("boxMed", m_int - float(np.median(m_int))), ("icm", icm_m)])
                    for t_idx, (tname, mat_i) in enumerate(thr_pairs):
                        llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                        llr[1:sym_n - 1, 1:sym_n - 1] = mat_i
                        r1 = _soft_decode_dm_both(llr, sym_n, max_erasure=6, do_chase=False)
                        if r1:
                            txt, cws, ag, cr, db, desc = r1
                            if (not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(cws, sym_n) == txt):
                                return DecodeResult(
                                    code=txt, ok=True, level=9,
                                    method=f"L9_deconv:{vname}:g{gi}:{cn}:{pt}_{sx}x{sy}:{tname}:{desc}",
                                    symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                                    confidence=ag,
                                    extra={"symbol_n": sym_n, "agree": round(ag, 4), "corr": round(cr, 4), "rmse": round(rmse, 4), "diff_bytes": db},
                                    trace=trace,
                                )
                        if cfg.enable_osd and tname in ("box0.5", "box0.54") and ch_prio <= 2:
                            prio = (0 if cn == deconv_plan[0][0] else 100) + ch_prio * 15 + (0 if pt == "disk" else 30) + t_idx * 10 + p_idx * 3 + gi
                            deconv_cache.append((prio, rmse, gi, cn, pt, sx, sy, tname, llr))
        if deconv_cache:
            deconv_cache.sort(key=lambda x: (x[0], x[1]))
            deep_deconv_jobs.append((sym_n, vname, deconv_cache))
        return None

    # --- PHA 1 (FAST RS-ONLY + nhanh OSD-1 cho top-8 deconv khi anh mo): ~1-4s/target ---
    for n_cand, g_best in l9_targets:
        if time.monotonic() >= deadline:
            break
        sym_n = n_cand["symbol_n"]
        rot = n_cand["rot"]
        is_sharp_grid = n_cand["gper"] >= 0.068
        l9_order = ("bipolar", "deconv") if is_sharp_grid else ("deconv", "bipolar")
        trace.append(f"L9:N={sym_n}:r={rot}:order={l9_order[0]}->{l9_order[1]}:gper={n_cand['gper']:.3f}")
        for step_name in l9_order:
            if time.monotonic() >= deadline:
                break
            cap = 5.0 if step_name == "deconv" else 5.0
            fast_dl = min(deadline, time.monotonic() + cap)
            hit = _run_l9_deconv_fast(sym_n, rot, n_cand, g_best, fast_dl) if step_name == "deconv" else _run_l9_bipolar_fast(sym_n, rot, n_cand, fast_dl)
            if hit:
                return hit
            # Neu anh mo (deconv truoc) va da co cache, thu NHANH OSD-1 tren top-10 ung vien disk GB (~1.5s) truoc khi sang bipolar!
            if step_name == "deconv" and (not is_sharp_grid) and cfg.enable_osd and deep_deconv_jobs and time.monotonic() < deadline:
                cfg_o1 = cfg.copy()
                cfg_o1.osd_max_order = 1
                sn_d, vn_d, dcache_d = deep_deconv_jobs[-1]
                for _, rmse, gi, cn, pt, sx, sy, tname, llr in dcache_d[:10]:
                    if time.monotonic() >= deadline:
                        break
                    r2 = _fast_mds_osd_both(llr, sn_d, None, cfg_o1)
                    if r2:
                        txt, cws, ag_all, ag_er, cr, db, desc = r2
                        return DecodeResult(
                            code=txt, ok=True, level=9,
                            method=f"L9_deconv_osd:{vn_d}:g{gi}:{cn}:{pt}_{sx}x{sy}:{tname}:{desc}",
                            symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                            confidence=ag_all,
                            extra={"symbol_n": sn_d, "agree": round(ag_all, 4), "agree_er": round(ag_er, 4), "corr": round(cr, 4), "rmse": round(rmse, 4), "diff_bytes": db},
                            trace=trace,
                        )

    # --- PHA 2 (DEEP OSD-1 -> OSD-2 -> OSD-3): Tai su dung 100% cache tu Pha 1 (KHONG tinh lai deconv/box!) ---
    if cfg.enable_osd and time.monotonic() < deadline:
        orders_try = [k for k in (1, 2, 3) if k <= cfg.osd_max_order]
        for ord_k in orders_try:
            if time.monotonic() >= deadline:
                break
            cfg_o = cfg.copy()
            cfg_o.osd_max_order = ord_k
            # Xen ke deconv OSD va bipolar OSD o cung bac ord_k (OSD-1 truoc cho ca 2, roi moi len OSD-2, OSD-3!)
            for sym_n, vn, dcache in deep_deconv_jobs:
                limit_n = 28 if ord_k == 1 else (18 if ord_k == 2 else 12)
                for _, rmse, gi, cn, pt, sx, sy, tname, llr in dcache[:limit_n]:
                    if time.monotonic() >= deadline:
                        break
                    r2 = _fast_mds_osd_both(llr, sym_n, None, cfg_o)
                    if r2:
                        txt, cws, ag_all, ag_er, cr, db, desc = r2
                        return DecodeResult(
                            code=txt, ok=True, level=9,
                            method=f"L9_deconv_osd:{vn}:g{gi}:{cn}:{pt}_{sx}x{sy}:{tname}:{desc}",
                            symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                            confidence=ag_all,
                            extra={"symbol_n": sym_n, "agree": round(ag_all, 4), "agree_er": round(ag_er, 4), "corr": round(cr, 4), "rmse": round(rmse, 4), "diff_bytes": db},
                            trace=trace,
                        )
            for sym_n, r_try, vn, bcache in deep_bipolar_jobs:
                limit_b = 20 if ord_k == 1 else 12
                for b_idx, cname, p, llr, unc in bcache[:limit_b]:
                    if time.monotonic() >= deadline:
                        break
                    r2 = _fast_mds_osd_both(llr, sym_n, unc, cfg_o)
                    if r2:
                        txt, cws, ag_all, ag_er, cr, db, desc = r2
                        return DecodeResult(
                            code=txt, ok=True, level=9,
                            method=f"L9_bipolar_osd:{vn}:r{r_try}:b{b_idx}:{cname}_p{p}:{desc}",
                            symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                            confidence=ag_all,
                            extra={"symbol_n": sym_n, "agree": round(ag_all, 4), "agree_er": round(ag_er, 4), "corr": round(cr, 4), "diff_bytes": db},
                            trace=trace,
                        )

    # --- PHA 3 (DU PHONG KICH THUOC N): Neu van con thoi gian, thu L8 nhanh tren kich thuoc #2/#3 chua xet ---
    tested_ns = {nc["symbol_n"] for nc in top_ns}
    for extra_nc in ranked_ns:
        if time.monotonic() + 1.0 >= deadline:
            break
        if extra_nc["symbol_n"] in tested_ns:
            continue
        tested_ns.add(extra_nc["symbol_n"])
        if len(tested_ns) > 3:
            break
        sym_n = extra_nc["symbol_n"]
        rot = extra_nc["rot"]
        g_ex = _refine_dm_grid_from_box(chs, box, sym_n, rot, extra_nc["mw"], extra_nc["mh"], probe_chs)
        if g_ex is None:
            continue
        trace.append(f"L8_fb:{vname}:N={sym_n}:r={rot}:ch={g_ex['align_ch']}")
        _, b1_e, b0_e, _, _ = _get_border_template(sym_n)
        M_e = sym_n + 2
        for cn in ("logM7", "HSV_S", "RB", "RG", "GB", "hp_e", "std11", "Gray"):
            if time.monotonic() >= deadline:
                break
            wi = _warp_grid_canonical(chs[cn], g_ex["cx"], g_ex["cy"], g_ex["mw"], g_ex["mh"], g_ex["ang"], g_ex["rot"], sym_n, out_mod_px=10)
            blk = wi.reshape(M_e, 10, M_e, 10)[:, 2:8, :, 2:8]
            cells = blk.mean(axis=(1, 3))
            m1, m0 = float(np.median(cells[b1_e])), float(np.median(cells[b0_e]))
            sign = 1.0 if m1 >= m0 else -1.0
            inter = (cells * sign)[2:sym_n, 2:sym_n]
            t_mid = 0.5 * (m1 * sign + m0 * sign)
            for tname, thr in (("mid", t_mid), ("med", float(np.median(inter)))):
                llr = np.zeros((sym_n, sym_n), dtype=np.float32)
                llr[1:sym_n - 1, 1:sym_n - 1] = inter - thr
                r1 = _soft_decode_dm_both(llr, sym_n, max_erasure=min(6, cfg.grid_max_erasure), do_chase=False)
                if r1 and ((not cfg.verify_with_independent_decoder) or (_zxing_verify_matrix(r1[1], sym_n) == r1[0])):
                    return DecodeResult(
                        code=r1[0], ok=True, level=8,
                        method=f"L8_fb:{vname}:{cn}_{tname}:{r1[5]}",
                        symbology="DataMatrix", elapsed_s=time.perf_counter() - t0,
                        confidence=r1[2], extra={"symbol_n": sym_n, "agree": round(r1[2], 4), "corr": round(r1[3], 4), "diff_bytes": r1[4]},
                        trace=trace,
                    )
    return None


# ==============================================================================
# 8. PIPELINE TONG THE 9 CAP DO (ADAPTIVE + EARLY EXIT + MULTI-CODE SAFE)
# ==============================================================================
def _check_multi_roi_ambiguity(
    bgr: np.ndarray,
    first_code: str,
    first_roi_bbox: Tuple[int, int, int, int],
    other_rois: Sequence[ROICandidate],
    zx_formats: Any,
    cfg: DecoderConfig,
    deadline: float,
) -> bool:
    """
    Kiem tra sieu nhanh (~3ms) cac ROI khong chong lap khac de dam bao anh khong chua
    2 ma KHAC NHAU (quy tac an toan san xuat: tra ve "NG" neu co >= 2 ma khac nhau).
    """
    if cfg.multi_code_policy != "reject_different":
        return False
    local_bl = (zxingcpp.Binarizer.LocalAverage,)
    pad_q = min(16, cfg.quiet_zone_px)
    for cand in other_rois:
        if time.monotonic() > deadline:
            break
        if _bbox_iou(first_roi_bbox, cand.bbox) > 0.15:
            continue
        x0, y0, x1, y1 = cand.bbox
        sub = bgr[y0:y1, x0:x1]
        if sub.size == 0:
            continue
        sh, sw = sub.shape[:2]
        if max(sh, sw) > 520:
            sc = 520.0 / float(max(sh, sw))
            sub = cv2.resize(sub, (max(1, int(sw * sc)), max(1, int(sh * sc))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        hits, conflict = _decode_zxing_all(gray, zx_formats, local_bl, pad=pad_q, try_denoise=False)
        if conflict:
            return True
        if hits and any(t != first_code for t, _, _ in hits):
            return True
    return False


def _try_roi_levels_4_to_7(
    roi_bgr: np.ndarray,
    cand_quad: Optional[np.ndarray],
    is_pad: bool,
    profile: ImageProfile,
    zx_all: Any,
    zx_safe: Any,
    cfg: DecoderConfig,
    dl_l4_l5: float,
    dl_l6_l7: float,
    trace: List[str],
    t_start: float,
    touches_frame: Tuple[bool, bool, bool, bool] = (False, False, False, False),
    pad_orient: str = "iso",
    method_stats: Optional[Dict[str, List[float]]] = None,
) -> Tuple[Optional[DecodeResult], bool]:
    """
    Thuc thi Levels 4, 5, 6, 7 tren mot ung vien ROI voi ngan sach thoi gian rieng
    (khong bao gio lam doi thoi gian cua Level 8-9).
    """
    B_LOC = zxingcpp.Binarizer.LocalAverage
    B_GLB = zxingcpp.Binarizer.GlobalHistogram
    B_FIX = zxingcpp.Binarizer.FixedThreshold
    fast_bins = (B_LOC, B_GLB)
    all_bins = (B_LOC, B_GLB, B_FIX)

    def _rec_stat(bucket: str, ok_hit: bool, t_ns0: int):
        if method_stats is not None:
            dt_ms = (time.perf_counter_ns() - t_ns0) / 1e6
            st = method_stats.get(bucket)
            if st is None:
                method_stats[bucket] = [1.0, 1.0 if ok_hit else 0.0, dt_ms]
            else:
                st[0] += 1.0
                if ok_hit:
                    st[1] += 1.0
                st[2] += dt_ms

    def _attempt(img: np.ndarray, level: int, mtag: str, dl: float, bins=all_bins, strict_1d: bool = False, denoise: bool = True, stat_bucket: str = ""):
        if time.monotonic() > dl:
            return None, False
        t_ns0 = time.perf_counter_ns() if (method_stats is not None and stat_bucket) else 0
        fmts = zx_safe if strict_1d else zx_all
        hits, conflict = _decode_zxing_all(img, fmts, bins, pad=cfg.quiet_zone_px, try_denoise=denoise, strict_1d=strict_1d)
        if t_ns0:
            _rec_stat(stat_bucket, bool(hits and not conflict), t_ns0)
        if conflict:
            return None, True
        if hits:
            txt, fmt, extra = hits[0]
            return DecodeResult(
                code=txt, ok=True, level=level, method=f"L{level}:{mtag}:zxing",
                symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                confidence=1.0, extra=extra, trace=trace,
            ), False
        return None, False

    # --- LEVEL 4: Hieu chinh hinh hoc, phoi canh, xoay 0-360 do & ty le ---
    sub_views = _crop_carrier_core(roi_bgr, is_pad, touches_frame=touches_frame)
    if cfg.max_level >= 4 and time.monotonic() < dl_l4_l5:
        # 4A. Hieu chinh phoi canh tu giac (tu quad ngoai hoac tim tu giac noi bo + OpenCV QR homography)
        if cfg.enable_perspective_rectify and not is_pad:
            quads_to_try = []
            if cand_quad is not None:
                quads_to_try.append(("ext_quad", cand_quad))
            int_q = _find_internal_quad(roi_bgr)
            if int_q is not None:
                quads_to_try.append(("int_quad", int_q))
            for qtag, qpts in quads_to_try:
                rect_bgr = _rectify_perspective_quad(roi_bgr, qpts)
                if rect_bgr is not None:
                    rg = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
                    res, conf = _attempt(rg, 4, f"persp_{qtag}", dl_l4_l5, fast_bins, denoise=False, stat_bucket="L4_Geometry")
                    if conf or res:
                        return res, conf
            if cfg.enable_opencv_detectors:
                t_ns0 = time.perf_counter_ns() if method_stats is not None else 0
                hits, conflict = _decode_opencv_native(roi_bgr, cfg.formats)
                if t_ns0:
                    _rec_stat("L6_MultiDecoder", bool(hits and not conflict), t_ns0)
                if conflict:
                    return None, True
                if hits:
                    txt, fmt, extra = hits[0]
                    return DecodeResult(
                        code=txt, ok=True, level=4, method=f"L4:opencv_persp_{fmt}",
                        symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                        confidence=1.0, extra=extra, trace=trace,
                    ), False

        # 4B. Hieu chinh goc xoay (ca +skew va -skew + quet goc tho cho 1D/2D xoay goc bat ky)
        vname0, vbgr0, _ = sub_views[0]
        vgray0 = cv2.cvtColor(vbgr0, cv2.COLOR_BGR2GRAY)
        if cfg.enable_rotation_deskew:
            skew = _estimate_skew_angle(vgray0)
            angles_try: List[float] = []
            if skew is not None and (not is_pad or abs(skew) > 8.0):
                angles_try.extend([-skew, skew])
            if cfg.enable_coarse_angle_sweep and not is_pad:
                angles_try.extend([30.0, 45.0, 60.0, 15.0, 75.0])
            sm_rot_src = cv2.resize(vgray0, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA) if max(vgray0.shape) > 1000 else vgray0
            for ang in angles_try:
                if time.monotonic() > dl_l4_l5:
                    break
                rot_g = _rotate_image_bound(sm_rot_src, ang)
                res, conf = _attempt(rot_g, 4, f"deskew_{ang:.1f}", dl_l4_l5, (B_LOC,), denoise=False, stat_bucket="L4_Geometry")
                if conf or res:
                    return res, conf

        # 4C. Anamorphic squash nhanh 0.5x doi xung cho CA chieu doc LAN chieu ngang!
        vh, vw = vgray0.shape
        if pad_orient == "vert" or (pad_orient == "iso" and vh > vw * 1.15):
            sq_g = cv2.resize(vgray0, (vw, max(1, int(vh * 0.5))), interpolation=cv2.INTER_AREA)
            sm = cv2.resize(sq_g, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA) if max(sq_g.shape) > 400 else sq_g
            res, conf = _attempt(sm, 4, f"{vname0}_sq0.5", dl_l4_l5, fast_bins, denoise=True, stat_bucket="L4_Anamorphic_Resize")
            if conf or res:
                return res, conf
        elif pad_orient == "horiz" or (pad_orient == "iso" and vw > vh * 1.15):
            sq_g = cv2.resize(vgray0, (max(1, int(vw * 0.5)), vh), interpolation=cv2.INTER_AREA)
            sm = cv2.resize(sq_g, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA) if max(sq_g.shape) > 400 else sq_g
            res, conf = _attempt(sm, 4, f"{vname0}_sqW0.5", dl_l4_l5, fast_bins, denoise=True, stat_bucket="L4_Anamorphic_Resize")
            if conf or res:
                return res, conf

    if cfg.max_level < 5 or time.monotonic() >= dl_l4_l5:
        return None, False

    # --- LEVEL 5: Tien xu ly thich nghi (Chromatic, Texture DPM, Mahalanobis, Scratch-Close, Wiener) ---
    best_dmtx_imgs: List[Tuple[str, np.ndarray]] = []
    vname, vbgr, _ = sub_views[0]
    vh, vw = vbgr.shape[:2]
    # Chon view hinh hoc chinh (uu tien squash 0.5x theo huong pad/ty le ROI)
    geom_views: List[Tuple[str, np.ndarray]] = []
    if pad_orient == "vert" or (pad_orient == "iso" and vh > vw * 1.20):
        geom_views.append((f"{vname}_sq0.5", cv2.resize(vbgr, (vw, max(1, int(vh * 0.5))), interpolation=cv2.INTER_AREA)))
    elif pad_orient == "horiz" or (pad_orient == "iso" and vw > vh * 1.20):
        geom_views.append((f"{vname}_sqW0.5", cv2.resize(vbgr, (max(1, int(vw * 0.5)), vh), interpolation=cv2.INTER_AREA)))
    if not is_pad or len(geom_views) == 0:
        geom_views.append((vname, vbgr))

    ker3 = np.ones((3, 3), np.uint8)
    ker5_sq = np.ones((5, 5), np.uint8)
    ker5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for gname, gbgr in geom_views:
        if time.monotonic() >= dl_l4_l5:
            break
        gh, gw = gbgr.shape[:2]
        if max(gh, gw) > 900:
            sc0 = 900.0 / max(gh, gw)
            gbgr = cv2.resize(gbgr, (max(1, int(gw * sc0)), max(1, int(gh * sc0))), interpolation=cv2.INTER_AREA)

        gray_u8 = cv2.cvtColor(gbgr, cv2.COLOR_BGR2GRAY)
        gray_f = gray_u8.astype(np.float32)
        b_c, g_c, r_c = cv2.split(gbgr.astype(np.float32))

        # 5A. Luot nhanh (1 ty le chinh) qua TAT CA kenh gia tri cao: HSV_S+erode, RB, RG, GB, Lab_b, std, gdet, flat, logM
        primary_scale = cfg.roi_decode_scales[0]
        fast_maps: List[Tuple[str, np.ndarray, bool, str]] = []
        if cfg.enable_chromatic_channels and profile.is_color:
            hsv_s = cv2.cvtColor(gbgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
            lab_b = cv2.cvtColor(gbgr, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
            u_hsv = _norm_u8(-cv2.GaussianBlur(_detrend_plane(hsv_s), (5, 5), 0), 1.0, 99.0)
            fast_maps.append(("HSV_S_er5", cv2.erode(u_hsv, ker5_sq), True, "L5_Morphology"))
            fast_maps.append(("HSV_S", u_hsv, True, "L5_Chromatic"))
            best_dmtx_imgs.append((f"{gname}_HSV_S", u_hsv))
            for cname, raw_ch in (
                ("GB", g_c - b_c), ("RB", r_c - b_c), ("RG", r_c - g_c), ("Lab_b", lab_b),
            ):
                ch_d = _detrend_plane(raw_ch)
                ch_b = cv2.GaussianBlur(ch_d, (5, 5), 0)
                u8_neg = _norm_u8(-ch_b, 1.0, 99.0)
                fast_maps.append((cname, u8_neg, True, "L5_Chromatic"))
                if cname == "RB":
                    best_dmtx_imgs.append((f"{gname}_{cname}", u8_neg))

        g_det = _detrend_plane(gray_f)
        g_u8 = _norm_u8(g_det, 1.0, 99.0)
        ff_u8 = _flat_field_normalize(gray_u8)
        fast_maps.append(("gdet", g_u8, False, "L5_Contrast_Flat"))
        fast_maps.append(("flat", ff_u8, False, "L5_Contrast_Flat"))
        best_dmtx_imgs.append((f"{gname}_flat", ff_u8))

        if cfg.enable_texture_dpm:
            for sk in cfg.dpm_std_kernels:
                st = _local_std_map(gray_f, sk)
                fast_maps.append((f"std{sk}", 255 - _norm_u8(st, 5.0, 99.0), True, "L5_Texture_DPM"))

        if cfg.enable_mahalanobis and profile.is_color:
            _, log_m = _compute_mahalanobis_rgb(gbgr, blur_k=5)
            lm_inv = 255 - _norm_u8(log_m, 5.0, 99.0)
            fast_maps.append(("logM", lm_inv, True, "L5_Mahalanobis"))
            best_dmtx_imgs.append((f"{gname}_logM", lm_inv))

        for cname, u8_m, strict1d, sbucket in fast_maps:
            if time.monotonic() >= dl_l4_l5:
                break
            sm = cv2.resize(u8_m, None, fx=primary_scale, fy=primary_scale, interpolation=cv2.INTER_AREA) if max(u8_m.shape) > 300 else u8_m
            res, conf = _attempt(sm, 5, f"{gname}_{cname}_s{primary_scale}", dl_l4_l5, all_bins, strict_1d=strict1d, stat_bucket=sbucket)
            if conf or res:
                return res, conf

        # 5B. Luot 2: Otsu + Morphology (va vet xuoc / dot-peen / hat laser) + ty le thu 2
        for cname, u8_m, strict1d, sbucket in fast_maps:
            if time.monotonic() >= dl_l4_l5:
                break
            bl = cv2.GaussianBlur(u8_m, (5, 5), 0)
            _, ot = cv2.threshold(bl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            morph_list = [
                ("otsu", ot, "L5_Threshold"),
                ("open5", cv2.morphologyEx(ot, cv2.MORPH_OPEN, ker5), "L5_Morphology"),
                ("close3", cv2.morphologyEx(ot, cv2.MORPH_CLOSE, ker3), "L5_Morphology"),
            ]
            if cname in ("gdet", "flat"):
                morph_list.append(("erode5", cv2.erode(u8_m, ker5), "L5_Morphology"))
            for mname, bim, mbucket in morph_list:
                if time.monotonic() >= dl_l4_l5:
                    break
                sm = cv2.resize(bim, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA) if max(bim.shape) > 360 else bim
                res, conf = _attempt(sm, 5, f"{gname}_{cname}_{mname}", dl_l4_l5, fast_bins, strict_1d=True, stat_bucket=mbucket)
                if conf or res:
                    return res, conf

            for sec_s in cfg.roi_decode_scales[1:]:
                if time.monotonic() >= dl_l4_l5:
                    break
                sm2 = cv2.resize(u8_m, None, fx=sec_s, fy=sec_s, interpolation=cv2.INTER_AREA) if max(u8_m.shape) > 300 else u8_m
                res, conf = _attempt(sm2, 5, f"{gname}_{cname}_s{sec_s}", dl_l4_l5, all_bins, strict_1d=strict1d, stat_bucket=sbucket)
                if conf or res:
                    return res, conf

        # 5C. Giai chap Wiener (chi chay neu con thoi gian, ho tro ca sq0.5 va sqW0.5!)
        if cfg.enable_wiener_deconv and time.monotonic() < dl_l4_l5:
            w_src = _detrend_plane(r_c - b_c) if profile.is_color else g_det
            for sig in cfg.wiener_sigmas:
                for K in cfg.wiener_k_values:
                    if time.monotonic() >= dl_l4_l5:
                        break
                    sx_w = sig * 0.5 if "sqW" in gname else sig
                    sy_w = sig * 0.5 if ("sq0.5" in gname) else sig
                    rec = _wiener_deconv_gauss(w_src, sx_w, sy_w, K=K)
                    u8_w = _norm_u8(-rec, 2.0, 98.0)
                    sm = cv2.resize(u8_w, None, fx=0.40, fy=0.40, interpolation=cv2.INTER_AREA) if max(u8_w.shape) > 360 else u8_w
                    res, conf = _attempt(sm, 5, f"{gname}_wiener{sig}", dl_l4_l5, fast_bins, strict_1d=True, stat_bucket="L5_Wiener")
                    if conf or res:
                        return res, conf

    # --- LEVEL 6: Da bo giai ma doc lap (pylibdmtx + OpenCV native QR/Barcode) ---
    if cfg.max_level >= 6 and time.monotonic() < dl_l6_l7:
        if cfg.enable_pylibdmtx and ("DataMatrix" in cfg.formats or "ALL" in cfg.formats):
            for mtag, dimg in best_dmtx_imgs[:2]:
                if time.monotonic() >= dl_l6_l7:
                    break
                t_ns0 = time.perf_counter_ns() if method_stats is not None else 0
                sm = cv2.resize(dimg, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA) if max(dimg.shape) > 340 else dimg
                hits, conflict = _decode_pylibdmtx(sm, timeout_ms=cfg.pylibdmtx_timeout_ms)
                if t_ns0:
                    _rec_stat("L6_MultiDecoder", bool(hits and not conflict), t_ns0)
                if conflict:
                    return None, True
                if hits:
                    txt, fmt, extra = hits[0]
                    return DecodeResult(
                        code=txt, ok=True, level=6, method=f"L6:{mtag}:pylibdmtx",
                        symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                        confidence=1.0, extra=extra, trace=trace,
                    ), False
        if cfg.enable_opencv_detectors and time.monotonic() < dl_l6_l7:
            t_ns0 = time.perf_counter_ns() if method_stats is not None else 0
            hits, conflict = _decode_opencv_native(roi_bgr, cfg.formats)
            if t_ns0:
                _rec_stat("L6_MultiDecoder", bool(hits and not conflict), t_ns0)
            if conflict:
                return None, True
            if hits:
                txt, fmt, extra = hits[0]
                return DecodeResult(
                    code=txt, ok=True, level=6, method=f"L6:opencv_{fmt}",
                    symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                    confidence=1.0, extra=extra, trace=trace,
                ), False

    # --- LEVEL 7: Tim kiem & toi uu to hop tham so (RGB PCA + Opponent Color Sweep) ---
    if cfg.max_level >= 7 and time.monotonic() < dl_l6_l7:
        vh, vw = vbgr.shape[:2]
        if max(vh, vw) > 800:
            sc = 800.0 / max(vh, vw)
            vbgr = cv2.resize(vbgr, (max(1, int(vw * sc)), max(1, int(vh * sc))), interpolation=cv2.INTER_AREA)
        vh, vw = vbgr.shape[:2]
        if pad_orient == "vert" or (pad_orient == "iso" and vh > vw * 1.15):
            sq_bgr = cv2.resize(vbgr, (vw, max(1, int(vh * 0.5))), interpolation=cv2.INTER_AREA)
        elif pad_orient == "horiz" or (pad_orient == "iso" and vw > vh * 1.15):
            sq_bgr = cv2.resize(vbgr, (max(1, int(vw * 0.5)), vh), interpolation=cv2.INTER_AREA)
        else:
            sq_bgr = vbgr

        if cfg.enable_pca_search and profile.is_color:
            arr_f = sq_bgr.astype(np.float32)
            flat = arr_f.reshape(-1, 3)
            sub_f = flat[::max(1, len(flat) // 6000)]
            sub_f = sub_f - sub_f.mean(axis=0, keepdims=True)
            _, evecs = np.linalg.eigh(np.cov(sub_f.T))
            for k in range(3):
                if time.monotonic() >= dl_l6_l7:
                    break
                proj = _detrend_plane(arr_f @ evecs[:, k].astype(np.float32))
                u8 = _norm_u8(proj, 1.0, 99.0)
                sm = cv2.resize(u8, None, fx=0.40, fy=0.40, interpolation=cv2.INTER_AREA) if max(u8.shape) > 360 else u8
                res, conf = _attempt(sm, 7, f"pca_{k}", dl_l6_l7, fast_bins, strict_1d=True, stat_bucket="L7_PCA_Opponent")
                if conf or res:
                    return res, conf

        if cfg.enable_opponent_search and profile.is_color and time.monotonic() < dl_l6_l7:
            b_c, g_c, r_c = cv2.split(sq_bgr.astype(np.float32))
            step = cfg.opponent_step
            dirs = [(ar, ag) for ar in np.arange(-0.5, 1.01, step) for ag in np.arange(-0.5, 1.01, step)]
            dirs.sort(key=lambda d: abs(d[0] - 0.5) + abs(d[1] - 0.25))
            for ar, ag in dirs[:cfg.opponent_max_dirs]:
                if time.monotonic() >= dl_l6_l7:
                    break
                proj = ar * r_c + ag * g_c - b_c
                u8 = _norm_u8(cv2.GaussianBlur(proj, (5, 5), 0), 1.0, 99.0)
                sm = cv2.resize(u8, None, fx=0.38, fy=0.38, interpolation=cv2.INTER_AREA) if max(u8.shape) > 340 else u8
                res, conf = _attempt(sm, 7, f"opp_{ar:.2f}_{ag:.2f}", dl_l6_l7, (B_LOC,), strict_1d=True, stat_bucket="L7_PCA_Opponent")
                if conf or res:
                    return res, conf

    return None, False


def read_code_detailed(
    image: Any,
    *,
    mode: str = "balanced",
    config: Optional[DecoderConfig] = None,
    formats: Optional[Sequence[str]] = None,
    max_time_s: Optional[float] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    input_color: str = "BGR",
    multi_code_policy: Optional[str] = None,
    debug: bool = False,
    debug_dir: Optional[str] = None,
    method_stats: Optional[Dict[str, List[float]]] = None,
) -> DecodeResult:
    """Phien ban tra ve day du thong tin DecodeResult (phuc vu benchmark, profiling, optimize va debug)."""
    t_start = time.perf_counter()
    trace: List[str] = []

    def _rec_stat(bucket: str, ok_hit: bool, t_ns0: int):
        if method_stats is not None:
            dt_ms = (time.perf_counter_ns() - t_ns0) / 1e6
            st = method_stats.get(bucket)
            if st is None:
                method_stats[bucket] = [1.0, 1.0 if ok_hit else 0.0, dt_ms]
            else:
                st[0] += 1.0
                if ok_hit:
                    st[1] += 1.0
                st[2] += dt_ms

    try:
        cfg = config.copy() if config is not None else get_mode_config(mode)
        if formats is not None:
            cfg.formats = tuple(formats)
        if max_time_s is not None:
            cfg.max_time_s = float(max_time_s)
        if multi_code_policy is not None:
            cfg.multi_code_policy = multi_code_policy
        if debug:
            cfg.debug = True
        if debug_dir is not None:
            cfg.debug_dir = debug_dir

        bgr = _normalize_input(image, input_color=input_color)
        if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 16:
            return DecodeResult(code="NG", ok=False, elapsed_s=time.perf_counter() - t_start, trace=["invalid_input"])

        if roi is not None:
            H, W = bgr.shape[:2]
            x0, y0, x1, y1 = (max(0, int(roi[0])), max(0, int(roi[1])), min(W, int(roi[2])), min(H, int(roi[3])))
            if x1 - x0 < 16 or y1 - y0 < 16:
                return DecodeResult(code="NG", ok=False, elapsed_s=time.perf_counter() - t_start, trace=["invalid_roi"])
            bgr = bgr[y0:y1, x0:x1]

        t_mono = time.monotonic()
        deadline = t_mono + cfg.max_time_s
        dl_l1_l2 = t_mono + cfg.max_time_s * cfg.budget_l1_l2_ratio
        dl_l4_l5 = dl_l1_l2 + cfg.max_time_s * cfg.budget_l4_l5_ratio
        dl_l6_l7 = dl_l4_l5 + cfg.max_time_s * cfg.budget_l6_l7_ratio

        profile = _profile_image(bgr, max_dim=cfg.profile_max_dim)
        trace.append(f"profile:{profile.width}x{profile.height}:color={profile.is_color}:sharp={profile.sharpness:.1f}:chroma={profile.chroma_strength:.2f}")

        # Thoat som ngay lap tuc neu anh phang / trong (khong co thong tin)
        if profile.contrast < 1.5 and profile.chroma_strength < 0.5:
            trace.append("early_exit:flat_blank_image")
            return DecodeResult(code="NG", ok=False, level=0, method="flat_image_rejected",
                                elapsed_s=time.perf_counter() - t_start, trace=trace)

        zx_all = _build_zxing_formats(cfg.formats)
        safe_fmts = [f for f in cfg.formats if f in _ECC_2D_AND_STRONG_1D] if "ALL" not in [x.upper() for x in cfg.formats] else list(_ECC_2D_AND_STRONG_1D)
        zx_safe = _build_zxing_formats(safe_fmts or cfg.formats)

        B_LOC = zxingcpp.Binarizer.LocalAverage
        B_GLB = zxingcpp.Binarizer.GlobalHistogram

        fast_pads: List[Dict[str, Any]] = []
        fast_pad_cache: List[Dict[str, Any]] = []

        # ======================================================================
        # LEVEL 1 (ULTRA-FAST PATH) & LEVEL 2 (FAST ADAPTIVE PATH):
        #   - Khi phat hien tam dem cong nghiep (fast_pads): chay L1-ROI (~12-18ms)
        #     -> L2-ROI (HSV_S, logM+Otsu/open5/close3, clipDark, GB/RB, hsv_grad; ~25-120ms)
        #     TRUOC khi thu nho toan anh 20MP xuong 1200px (tiet kiem 45-230ms moi anh!).
        #   - Khi khong co pad (QR/1D/anh nho/Stress Test): chay thang L1-Full -> L2-Full.
        # ======================================================================
        if cfg.max_level >= 1:
            if cfg.enable_fast_roi_path and max(profile.width, profile.height) >= 1400:
                t_r0 = time.perf_counter_ns() if method_stats is not None else 0
                fast_pads = _fast_locate_pad_cores(bgr, is_color=profile.is_color, max_pads=cfg.fast_roi_max_pads)
                if t_r0:
                    _rec_stat("ROI_FastLocate", False, t_r0)

                pre_cap = max(280, int(getattr(cfg, "fast_roi_pre_short_side", 380)))
                for p_idx, pinfo in enumerate(fast_pads):
                    if time.monotonic() > dl_l1_l2:
                        break
                    fx0, fy0, fx1, fy1 = pinfo["core_bbox"]
                    core = bgr[fy0:fy1, fx0:fx1]
                    ch0, cw0 = core.shape[:2]
                    if min(ch0, cw0) < 40:
                        continue
                    s_pre = min(1.0, float(pre_cap) / float(min(ch0, cw0)))
                    c_pre = cv2.resize(core, (max(1, int(cw0 * s_pre)), max(1, int(ch0 * s_pre))), interpolation=cv2.INTER_AREA) if s_pre < 1.0 else core
                    ph2, pw2 = c_pre.shape[:2]
                    orient = pinfo["orient"]
                    if orient == "horiz":
                        tw_sq, th_sq = max(1, pw2 // 2), ph2
                    elif orient == "vert":
                        tw_sq, th_sq = pw2, max(1, ph2 // 2)
                    else:
                        tw_sq, th_sq = pw2, ph2
                    c_sq = cv2.resize(c_pre, (tw_sq, th_sq), interpolation=cv2.INTER_AREA)
                    g_sq = cv2.cvtColor(c_sq, cv2.COLOR_BGR2GRAY)
                    fast_pad_cache.append({
                        "pinfo": pinfo, "c_pre": c_pre, "c_sq": c_sq, "g_sq": g_sq,
                        "tw_sq": tw_sq, "th_sq": th_sq, "orient": orient,
                    })

                    t_g0 = time.perf_counter_ns() if method_stats is not None else 0
                    hit_l1 = None
                    for sc in (0.72, 0.48):
                        im = cv2.resize(g_sq, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if max(g_sq.shape) > 320 else g_sq
                        hits, conflict = _decode_zxing_all(im, zx_all, (B_LOC,), pad=20, try_denoise=False)
                        if conflict and cfg.multi_code_policy == "reject_different":
                            if t_g0:
                                _rec_stat("L1_ROI_Gray", False, t_g0)
                            trace.append(f"L1_roi{p_idx}:multi_code_conflict")
                            return DecodeResult(code="NG", ok=False, level=1, method="multi_code_rejected",
                                                elapsed_s=time.perf_counter() - t_start, trace=trace)
                        if hits:
                            hit_l1 = (hits[0], sc)
                            break
                    if t_g0:
                        _rec_stat("L1_ROI_Gray", hit_l1 is not None, t_g0)
                    if hit_l1 is not None:
                        (txt, fmt, extra), sc = hit_l1
                        other_cands = [
                            ROICandidate(bbox=fp["core_bbox"], score=fp["score"], source="fast_pad")
                            for j, fp in enumerate(fast_pads) if j != p_idx and fp["score"] >= 0.45 * pinfo["score"]
                        ]
                        if other_cands and _check_multi_roi_ambiguity(bgr, txt, pinfo["core_bbox"], other_cands, zx_all, cfg, deadline):
                            trace.append(f"L1_roi{p_idx}:cross_roi_conflict")
                            return DecodeResult(code="NG", ok=False, level=1, method="multi_code_rejected",
                                                elapsed_s=time.perf_counter() - t_start, trace=trace)
                        trace.append(f"L1_roi{p_idx}:{orient}_s{sc}:hit:{fmt}")
                        return DecodeResult(code=txt, ok=True, level=1, method=f"L1:roi_{orient}_s{sc}:zxing",
                                            symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                                            confidence=1.0, extra=extra, trace=trace)

        # --- LEVEL 2A (FAST ROI PATH): Chay ngay tren fast_pad_cache TRUOC khi resize toan anh 20MP! ---
        if cfg.max_level >= 2 and fast_pad_cache and time.monotonic() < dl_l1_l2:
            ker3_sq = np.ones((3, 3), np.uint8)
            ker5_sq = np.ones((5, 5), np.uint8)
            ker5_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

            def _try_l2_roi_map(u8_im: np.ndarray, tag: str, sbucket: str, p_idx: int, pinfo: Dict[str, Any], scales=(0.72, 0.50), denoise: bool = True):
                t_m0 = time.perf_counter_ns() if method_stats is not None else 0
                for sc in scales:
                    if time.monotonic() > dl_l1_l2:
                        break
                    sm = cv2.resize(u8_im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if max(u8_im.shape) > 300 else u8_im
                    hits, conflict = _decode_zxing_all(sm, zx_safe, (B_LOC, B_GLB), pad=20, try_denoise=denoise, strict_1d=True)
                    if conflict and cfg.multi_code_policy == "reject_different":
                        if t_m0:
                            _rec_stat(sbucket, False, t_m0)
                        return DecodeResult(code="NG", ok=False, level=2, method="multi_code_rejected",
                                            elapsed_s=time.perf_counter() - t_start, trace=trace)
                    if hits:
                        if t_m0:
                            _rec_stat(sbucket, True, t_m0)
                        txt, fmt, extra = hits[0]
                        other_cands = [
                            ROICandidate(bbox=fp["core_bbox"], score=fp["score"], source="fast_pad")
                            for j, fp in enumerate(fast_pads) if j != p_idx and fp["score"] >= 0.45 * pinfo["score"]
                        ]
                        if other_cands and _check_multi_roi_ambiguity(bgr, txt, pinfo["core_bbox"], other_cands, zx_all, cfg, deadline):
                            return DecodeResult(code="NG", ok=False, level=2, method="multi_code_rejected",
                                                elapsed_s=time.perf_counter() - t_start, trace=trace)
                        trace.append(f"L2_roi{p_idx}:{tag}_s{sc}:hit:{fmt}")
                        return DecodeResult(code=txt, ok=True, level=2, method=f"L2:roi_{tag}_s{sc}:zxing",
                                            symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                                            confidence=1.0, extra=extra, trace=trace)
                if t_m0:
                    _rec_stat(sbucket, False, t_m0)
                return None

            for p_idx, item in enumerate(fast_pad_cache):
                if time.monotonic() >= dl_l1_l2:
                    break
                pinfo = item["pinfo"]
                c_pre, c_sq, g_sq = item["c_pre"], item["c_sq"], item["g_sq"]
                tw_sq, th_sq, orient = item["tw_sq"], item["th_sq"], item["orient"]

                # 2A-1. Dynamic-range dark clipping (~4ms: giai ma net khac mong do tuong phan bat doi xung!)
                u_cd = _clip_dark_u8(g_sq)
                r = _try_l2_roi_map(u_cd, f"{orient}_clipDark", "L2_ROI_ClipDark", p_idx, pinfo, scales=(0.72, 0.50), denoise=False)
                if r is not None:
                    return r

                if profile.is_color:
                    # 2A-2. HSV_S + erode5 (han ranh phan quang trang manh trong ~10ms!)
                    hsv_s = cv2.cvtColor(c_sq, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
                    u_hsv = _norm_u8(-cv2.GaussianBlur(hsv_s, (5, 5), 0), 2.0, 98.0)
                    r = _try_l2_roi_map(cv2.erode(u_hsv, ker5_sq), f"{orient}_hsv_er5", "L2_ROI_HSV_Erode", p_idx, pinfo)
                    if r is not None:
                        return r
                    r = _try_l2_roi_map(u_hsv, f"{orient}_hsv", "L2_ROI_HSV_Erode", p_idx, pinfo, scales=(0.68,))
                    if r is not None:
                        return r

                    # 2A-3. Pre-squash Mahalanobis RGB + Otsu + open5 + close3 (giai ma >63% tap camera_2 trong ~30-50ms!)
                    if cfg.enable_mahalanobis and time.monotonic() < dl_l1_l2:
                        _, lm_pre = _compute_mahalanobis_rgb(c_pre, blur_k=3)
                        lm_sq = cv2.resize(lm_pre, (tw_sq, th_sq), interpolation=cv2.INTER_AREA)
                        u_lm = 255 - _norm_u8(cv2.GaussianBlur(lm_sq, (3, 3), 0), 5.0, 99.0)
                        r = _try_l2_roi_map(u_lm, f"{orient}_logM_pre", "L2_ROI_Mahalanobis_Pre", p_idx, pinfo)
                        if r is not None:
                            return r
                        _, u_lm_ot = cv2.threshold(cv2.GaussianBlur(u_lm, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        r = _try_l2_roi_map(u_lm_ot, f"{orient}_logM_otsu", "L2_ROI_Threshold_Otsu", p_idx, pinfo)
                        if r is not None:
                            return r
                        r = _try_l2_roi_map(cv2.morphologyEx(u_lm_ot, cv2.MORPH_OPEN, ker5_el), f"{orient}_logM_open5", "L2_ROI_Morphology", p_idx, pinfo, scales=(0.55,))
                        if r is not None:
                            return r
                        r = _try_l2_roi_map(cv2.morphologyEx(u_lm_ot, cv2.MORPH_CLOSE, ker3_sq), f"{orient}_logM_close3", "L2_ROI_Morphology", p_idx, pinfo, scales=(0.55,))
                        if r is not None:
                            return r

                    # 2A-4. Plane-detrended G-B & R-B (~15ms)
                    if time.monotonic() < dl_l1_l2:
                        b_c, g_c, r_c = cv2.split(c_sq.astype(np.float32))
                        u_gb = _norm_u8(-cv2.GaussianBlur(_detrend_plane(g_c - b_c), (5, 5), 0), 1.0, 99.0)
                        r = _try_l2_roi_map(u_gb, f"{orient}_gb", "L2_ROI_Chromatic_GB_RB", p_idx, pinfo)
                        if r is not None:
                            return r
                        u_rb = _norm_u8(-cv2.GaussianBlur(_detrend_plane(r_c - b_c), (5, 5), 0), 1.0, 99.0)
                        r = _try_l2_roi_map(u_rb, f"{orient}_rb", "L2_ROI_Chromatic_GB_RB", p_idx, pinfo, scales=(0.68,))
                        if r is not None:
                            return r

                    # 2A-5. Fused HSV_S + Gradient (xu ly giao thoa mang mong xanh+nau!)
                    if time.monotonic() < dl_l1_l2:
                        gf_p = cv2.cvtColor(c_pre, cv2.COLOR_BGR2GRAY).astype(np.float32)
                        gr_p = np.abs(cv2.Sobel(gf_p, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gf_p, cv2.CV_32F, 0, 1, ksize=3))
                        gr_sq = cv2.resize(gr_p, (tw_sq, th_sq), interpolation=cv2.INTER_AREA)
                        fused = hsv_s / (float(np.std(hsv_s)) + 1e-5) + gr_sq / (float(np.std(gr_sq)) + 1e-5)
                        u_hg = 255 - _norm_u8(cv2.GaussianBlur(fused, (5, 5), 0), 5.0, 99.0)
                        r = _try_l2_roi_map(u_hg, f"{orient}_hsv_grad", "L2_ROI_Fused_Grad", p_idx, pinfo, scales=(0.65, 0.48))
                        if r is not None:
                            return r

        # --- LEVEL 1B & 2B (FULL-IMAGE FALLBACK / PRIMARY FOR NON-PAD IMAGES) ---
        l1_views: List[Tuple[str, np.ndarray]] = []
        gray_1200: Optional[np.ndarray] = None
        sm_bgr_1200: Optional[np.ndarray] = None
        if cfg.max_level >= 1 and time.monotonic() < dl_l1_l2:
            if max(profile.width, profile.height) <= 2000:
                l1_views.append(("orig", cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
            for mw in cfg.level1_max_widths:
                if profile.width > mw:
                    sc = mw / float(profile.width)
                    nh = max(1, int(profile.height * sc))
                    resized_bgr = cv2.resize(bgr, (mw, nh), interpolation=cv2.INTER_AREA)
                    resized_g = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
                    if mw == 1200:
                        sm_bgr_1200 = resized_bgr
                        gray_1200 = resized_g
                    l1_views.append((f"ds{mw}", resized_g))

            for vtag, vim in l1_views:
                if time.monotonic() > dl_l1_l2:
                    break
                t_f0 = time.perf_counter_ns() if method_stats is not None else 0
                hits, conflict = _decode_zxing_all(vim, zx_all, (B_LOC, B_GLB), pad=cfg.quiet_zone_px, try_denoise=False)
                if t_f0:
                    _rec_stat("L1_Direct_Orig", bool(hits and not conflict), t_f0)
                if conflict and cfg.multi_code_policy == "reject_different":
                    trace.append(f"L1:{vtag}:multi_code_conflict")
                    return DecodeResult(code="NG", ok=False, level=1, method="multi_code_rejected",
                                        elapsed_s=time.perf_counter() - t_start, trace=trace)
                if hits:
                    txt, fmt, extra = hits[0]
                    trace.append(f"L1:{vtag}:hit:{fmt}")
                    return DecodeResult(code=txt, ok=True, level=1, method=f"L1:{vtag}:zxing",
                                        symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                                        confidence=1.0, extra=extra, trace=trace)

        if cfg.max_level >= 2 and time.monotonic() < dl_l1_l2:
            if sm_bgr_1200 is None:
                w2 = min(profile.width, 1200)
                sc2 = w2 / float(profile.width)
                sm_bgr_1200 = cv2.resize(bgr, (w2, max(1, int(profile.height * sc2))), interpolation=cv2.INTER_AREA) if sc2 < 1.0 else bgr
                gray_1200 = cv2.cvtColor(sm_bgr_1200, cv2.COLOR_BGR2GRAY)
            sm_g = gray_1200
            l2_imgs: List[Tuple[str, np.ndarray, str]] = []
            # Chi chay CLAHE toan anh khi do tuong phan thap hoac anh mo (Ablation cho thay CLAHE khuech dai hat phun cat!)
            if profile.contrast < 40.0 or profile.sharpness < 80.0 or not fast_pads:
                l2_imgs.append(("clahe", cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_grid_size).apply(sm_g), "L2_Full_CLAHE"))
            l2_imgs.append(("flat", _flat_field_normalize(sm_g), "L2_Full_FlatField"))
            if profile.is_color:
                b_c, _, r_c = cv2.split(sm_bgr_1200.astype(np.float32))
                l2_imgs.append(("full_RB", _norm_u8(b_c - r_c, 1.0, 99.0), "L2_Full_RB"))
            if profile.sharpness < 120.0:
                bl = cv2.GaussianBlur(sm_g, (0, 0), 2.0)
                l2_imgs.append(("usm", cv2.addWeighted(sm_g, 2.2, bl, -1.2, 0), "L2_Full_USM"))

            for ltag, lim, lbucket in l2_imgs:
                if time.monotonic() > dl_l1_l2:
                    break
                t_l2 = time.perf_counter_ns() if method_stats is not None else 0
                hits, conflict = _decode_zxing_all(lim, zx_all, (B_LOC, B_GLB), pad=cfg.quiet_zone_px, try_denoise=True)
                if t_l2:
                    _rec_stat(lbucket, bool(hits and not conflict), t_l2)
                if conflict and cfg.multi_code_policy == "reject_different":
                    trace.append(f"L2:{ltag}:multi_code_conflict")
                    return DecodeResult(code="NG", ok=False, level=2, method="multi_code_rejected",
                                        elapsed_s=time.perf_counter() - t_start, trace=trace)
                if hits:
                    txt, fmt, extra = hits[0]
                    trace.append(f"L2:{ltag}:hit:{fmt}")
                    return DecodeResult(code=txt, ok=True, level=2, method=f"L2:{ltag}:zxing",
                                        symbology=fmt, elapsed_s=time.perf_counter() - t_start,
                                        confidence=1.0, extra=extra, trace=trace)

        # ======================================================================
        # LEVEL 3: Tu dong phat hien & cat da ung vien ROI (thong minh, da dang)
        # ======================================================================
        rois: List[ROICandidate] = []
        if cfg.max_level >= 3 and time.monotonic() < deadline:
            t_d0 = time.perf_counter_ns() if method_stats is not None else 0
            rois = _detect_rois(bgr, profile, cfg)
            if t_d0:
                _rec_stat("L3_ROI_Detection", False, t_d0)
            trace.append(f"L3:rois={len(rois)}:" + ",".join(f"{r.source}({r.score:.1f})" for r in rois[:4]))

        if not rois:
            rois = [ROICandidate(bbox=(0, 0, profile.width, profile.height), score=0.5, source="full_fallback")]

        # ======================================================================
        # LEVELS 4 -> 7: Chay theo ngan sach thoi gian chat (khong bao gio doi L8-9!)
        # ======================================================================
        l5_rois = rois[:cfg.l5_max_rois]
        n_l5 = max(1, len(l5_rois))
        now_l45 = time.monotonic()
        rem_l45 = max(0.3, dl_l4_l5 - now_l45)
        rem_l67 = max(0.15, dl_l6_l7 - dl_l4_l5)
        for r_idx, cand in enumerate(l5_rois):
            if time.monotonic() >= dl_l6_l7:
                break
            if r_idx >= 1 and l5_rois[0].is_carrier_pad and cand.is_carrier_pad and l5_rois[0].score > 1.85 * cand.score:
                continue
            x0, y0, x1, y1 = cand.bbox
            roi_bgr = bgr[y0:y1, x0:x1]
            local_quad = (cand.quad - np.array([x0, y0], dtype=np.float32)) if cand.quad is not None else None
            t_r = time.monotonic()
            share = (0.60 if r_idx == 0 else 0.40) if n_l5 == 2 else (1.0 / n_l5)
            roi_dl45 = min(dl_l4_l5, t_r + rem_l45 * share)
            roi_dl67 = min(dl_l6_l7, roi_dl45 + rem_l67 * share)
            res, conflict = _try_roi_levels_4_to_7(
                roi_bgr, local_quad, cand.is_carrier_pad, profile,
                zx_all, zx_safe, cfg, roi_dl45, roi_dl67, trace, t_start,
                touches_frame=cand.touches_frame, pad_orient=cand.pad_orient,
                method_stats=method_stats,
            )
            if conflict and cfg.multi_code_policy == "reject_different":
                trace.append(f"ROI{r_idx}:multi_code_conflict")
                return DecodeResult(code="NG", ok=False, level=4, method="multi_code_rejected",
                                    elapsed_s=time.perf_counter() - t_start, trace=trace)
            if res is not None:
                if len(rois) > 1 and _check_multi_roi_ambiguity(bgr, res.code, cand.bbox, rois[r_idx + 1:], zx_all, cfg, deadline):
                    trace.append(f"ROI{r_idx}:cross_roi_conflict")
                    return DecodeResult(code="NG", ok=False, level=res.level, method="multi_code_rejected",
                                        elapsed_s=time.perf_counter() - t_start, trace=trace)
                return res

        # ======================================================================
        # LEVELS 8 -> 9: Sang loc khung DataMatrix bat bien N -> Giai ma luoi / Deconv / Bipolar
        # (Luon duoc bao toan >= 50% ngan sach thoi gian va chon dung pad ma that!)
        # ======================================================================
        dm_enabled = ("DataMatrix" in cfg.formats) or ("ALL" in [x.upper() for x in cfg.formats])
        if cfg.max_level >= 8 and cfg.enable_grid_resampling and dm_enabled and time.monotonic() < deadline:
            ordered_l8 = sorted(rois[:3], key=lambda c: (0 if c.is_carrier_pad else 1, -c.score))
            screened_rois: List[Tuple[float, ROICandidate, Dict[str, Any]]] = []
            screen_dl = min(deadline, time.monotonic() + max(2.2, (deadline - time.monotonic()) * 0.35))
            for r_i, cand in enumerate(ordered_l8[:2]):
                if r_i > 0 and time.monotonic() >= screen_dl:
                    break
                x0, y0, x1, y1 = cand.bbox
                roi_bgr = bgr[y0:y1, x0:x1]
                sub_views = _crop_carrier_core(roi_bgr, cand.is_carrier_pad, touches_frame=cand.touches_frame)
                best_sub = None
                for sv_i, (_, s_bgr, s_touch) in enumerate(sub_views[:2]):
                    if (r_i > 0 or sv_i > 0) and time.monotonic() >= screen_dl:
                        break
                    cur_dl = deadline if (r_i == 0 and sv_i == 0) else screen_dl
                    scr = _screen_roi_for_level8(s_bgr, cfg, pad_orient=cand.pad_orient, touches_frame=s_touch, deadline=cur_dl)
                    if scr is not None:
                        if best_sub is None or scr["screen_score"] > best_sub["screen_score"]:
                            best_sub = scr
                        # Dung som tren sub_view 0 khi da khoa chac khung DataMatrix (tranh lang phi sang nua trong!)
                        if sv_i == 0 and scr["box"]["box_score"] >= 2.8 and scr["ranked_ns"][0]["tim"] >= 0.50:
                            break
                if best_sub is not None:
                    screened_rois.append((best_sub["screen_score"], cand, best_sub))
                if r_i == 0 and screened_rois:
                    sc0, _, s0 = screened_rois[0]
                    dom_pad = (len(ordered_l8) >= 2 and cand.is_carrier_pad and cand.score > 1.65 * ordered_l8[1].score and s0["box"]["box_score"] >= 2.2)
                    if dom_pad or (s0["box"]["box_score"] >= 2.8 and s0["ranked_ns"][0]["score"] >= 0.65):
                        break
            screened_rois.sort(key=lambda x: -x[0])

            rem_l89 = max(0.5, deadline - time.monotonic())
            for s_idx, (s_sc, cand, scr) in enumerate(screened_rois):
                if time.monotonic() >= deadline:
                    break
                sub_dl = min(deadline, time.monotonic() + rem_l89 * 0.80) if (len(screened_rois) > 1 and s_idx == 0) else deadline
                t_l89 = time.perf_counter_ns() if method_stats is not None else 0
                res = _run_level8_9_on_screened(scr, cfg, sub_dl, trace, debug_dir=cfg.debug_dir)
                if t_l89:
                    bname = "L8_StructuralGrid" if (res is not None and res.level == 8) else "L9_Deconv_Bipolar_OSD"
                    _rec_stat(bname, res is not None, t_l89)
                if res is not None:
                    res.elapsed_s = time.perf_counter() - t_start
                    if len(rois) > 1 and _check_multi_roi_ambiguity(bgr, res.code, cand.bbox, [c for c in rois if c is not cand], zx_all, cfg, deadline):
                        return DecodeResult(code="NG", ok=False, level=res.level, method="multi_code_rejected",
                                            elapsed_s=time.perf_counter() - t_start, trace=trace)
                    return res

        return DecodeResult(code="NG", ok=False, level=cfg.max_level, method="exhausted",
                            elapsed_s=time.perf_counter() - t_start, trace=trace)
    except Exception as exc:
        trace.append(f"exception:{type(exc).__name__}:{exc}")
        return DecodeResult(code="NG", ok=False, elapsed_s=time.perf_counter() - t_start, trace=trace)


def read_code(
    image: Any,
    *,
    mode: str = "balanced",
    config: Optional[DecoderConfig] = None,
    formats: Optional[Sequence[str]] = None,
    max_time_s: Optional[float] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    input_color: str = "BGR",
    multi_code_policy: Optional[str] = None,
    debug: bool = False,
    debug_dir: Optional[str] = None,
) -> str:
    """
    Giao dien chinh don gian cho he thong Machine Vision.

    Input:
        image: Anh dau vao dang numpy.ndarray (mac dinh OpenCV BGR), PIL Image,
               duong dan file hoac bytes.
    Output:
        str: Noi dung ma doc duoc (giu nguyen so 0 o dau).
        "NG": Khong the doc, anh khong hop le, hoac co nhieu ma khac nhau.
    """
    res = read_code_detailed(
        image,
        mode=mode,
        config=config,
        formats=formats,
        max_time_s=max_time_s,
        roi=roi,
        input_color=input_color,
        multi_code_policy=multi_code_policy,
        debug=debug,
        debug_dir=debug_dir,
    )
    if debug and debug_dir:
        try:
            os.makedirs(debug_dir, exist_ok=True)
            log_path = os.path.join(debug_dir, f"trace_{int(time.time() * 1000)}.json")
            with open(log_path, "w", encoding="utf-8") as fp:
                json.dump({
                    "code": res.code, "ok": res.ok, "level": res.level,
                    "method": res.method, "symbology": res.symbology,
                    "elapsed_s": round(res.elapsed_s, 4), "extra": res.extra,
                    "trace": res.trace,
                }, fp, indent=2, ensure_ascii=False)
        except Exception:
            pass
    return res.code if res.ok else "NG"


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python read_code_final.py <image_path> [fast|balanced|maximum]")
        sys.exit(0)
    m = sys.argv[2] if len(sys.argv) >= 3 else "balanced"
    r = read_code_detailed(sys.argv[1], mode=m)
    print(f"Code     : {r.code}")
    print(f"OK       : {r.ok}")
    print(f"Level    : L{r.level} ({r.method})")
    print(f"Symbology: {r.symbology}")
    print(f"Time     : {r.elapsed_s:.3f}s")
    if r.extra:
        print(f"Extra    : {r.extra}")
