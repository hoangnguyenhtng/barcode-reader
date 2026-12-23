"""
read_code.py - Doc DataMatrix khac mo tren kim loai (low-contrast etched code).

Y tuong chinh (rut ra tu phan tich anh mau, khong hardcode ket qua):
1. Module khac co mau beige/vang tren nen kim loai xam -> kenh hieu mau R-B
   tach module tot hon nhieu so voi do sang (gray). Duoi anh sang khac module
   lai toi hon nen, vi vay thu ca hai kenh.
2. Code bi keo gian doc ~2:1 (anamorphic) -> thu ban "squash" doc 0.5x de
   module thanh vuong, cong them cac he so aspect lan can o stage cuoi.
3. Tuong phan rat thap va khong deu -> chuan hoa percentile 1-99 va bien the
   high-pass (anh tru ban blur) de khu chieu sang khong deu / vignetting.
4. Giai ma bang zxing-cpp (DataMatrix, try_rotate + try_invert + try_denoise,
   hai binarizer LocalAverage/GlobalHistogram). Decoder chi tra ket qua khi
   ECC/checksum cua DataMatrix hop le -> false positive gan nhu bang 0,
   khong bao gio doan ky tu.
5. Pipeline theo stage, re truoc dat sau, dung ngay khi doc duoc:
   Stage 1 nhanh (downscale) -> Stage 2 full-res -> Stage 3 gamma ->
   Stage 4 aspect -> Stage 5 kenh mau phu -> Stage 6 chieu mau (PCA +
   quet huong doi mau R/G so voi B). Co gioi han thoi gian tong.

Cai dat:  pip install zxing-cpp Pillow numpy
"""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import zxingcpp

__all__ = ["read_code"]

_LOCAL = zxingcpp.Binarizer.LocalAverage
_GLOBAL = zxingcpp.Binarizer.GlobalHistogram


# --------------------------------------------------------------------------
# Chuyen doi dau vao
# --------------------------------------------------------------------------
def _to_rgb(image) -> Image.Image:
    """Nhan path / bytes / PIL Image / numpy array (RGB hoac grayscale)."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(image))).convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Gia dinh RGB. Neu dung OpenCV (BGR) hay cv2.cvtColor truoc.
        return Image.fromarray(arr[:, :, :3].astype(np.uint8)).convert("RGB")
    raise ValueError(f"Unsupported image shape: {arr.shape}")


# --------------------------------------------------------------------------
# Xu ly anh
# --------------------------------------------------------------------------
def _downscale(crop: Image.Image, max_w: int = 1400) -> Image.Image:
    if crop.width > max_w:
        return crop.resize((max_w, max(1, crop.height * max_w // crop.width)),
                           Image.LANCZOS)
    return crop


def _norm(arr: np.ndarray, lo_p: float = 1, hi_p: float = 99,
          exact: bool = False) -> Image.Image:
    """Chuan hoa tuong phan theo percentile (mau con cho nhanh; exact o stage cuoi)."""
    lo, hi = np.percentile(arr if exact else arr[::4, ::4], [lo_p, hi_p])
    if hi <= lo:
        hi = lo + 1
    return Image.fromarray(
        np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8))


def _squash(img: Image.Image, factor: float = 0.5) -> Image.Image:
    return img.resize((img.width, max(1, int(img.height * factor))),
                      Image.LANCZOS)


def _highpass(img: Image.Image, gain: float = 4.0) -> Image.Image:
    radius = max(6, img.width // 140)
    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32)
    hp = np.asarray(img).astype(np.float32) - blur
    return Image.fromarray(np.clip(128 + hp * gain, 0, 255).astype(np.uint8))


def _channels(crop: Image.Image) -> dict[str, np.ndarray]:
    a = np.asarray(crop).astype(np.float32)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return {"gray": a.mean(axis=2), "r-b": r - b, "b": b, "r": r, "g-b": g - b}


def _light_variants(crop: Image.Image):
    """Bien the co ban, sap xep theo xac suat thanh cong quan sat duoc."""
    chans = _channels(crop)
    imgs = {n: _norm(chans[n]) for n in ("gray", "r-b")}
    hps = {n: _highpass(imgs[n]) for n in imgs}
    return [
        imgs["gray"], imgs["r-b"],
        _squash(imgs["r-b"]), _squash(imgs["gray"]),
        hps["gray"], _squash(hps["gray"]),
        hps["r-b"], _squash(hps["r-b"]),
    ]


def _gamma_variants(crop: Image.Image):
    """Min-max norm + gamma: cuu truong hop percentile clip lam mat module."""
    chans = _channels(crop)
    out = []
    for name in ("r-b", "gray"):
        ch = chans[name]
        lo, hi = float(ch.min()), float(ch.max())
        base = np.clip((ch - lo) / max(1.0, hi - lo), 0, 1)  # giu float, khong lam tron uint8
        for gamma in (0.65, 0.4, 1.5):
            img = Image.fromarray((255 * base ** gamma).astype(np.uint8))
            out += [_squash(img), img]
    return out


def _aspect_variants(crop: Image.Image):
    """He so keo gian doc khac 0.5 (goc nghieng/perspective lam lech ti le)."""
    chans = _channels(crop)
    out = []
    for name in ("r-b", "gray"):
        img = _norm(chans[name], exact=True)
        for factor in (0.45, 0.55, 0.4, 0.6, 0.35, 0.7):
            out.append(_squash(img, factor))
    return out


def _extra_channel_variants(crop: Image.Image):
    chans = _channels(crop)
    out = []
    for name in ("b", "r", "g-b"):
        img = _norm(chans[name])
        out += [img, _squash(img)]
    return out



def _pca_variants(crop: Image.Image):
    """Cac thanh phan chinh (PCA) cua mau RGB: tu tim truc mau tach module
    tot nhat cho tung anh, khong phu thuoc mau module co dinh."""
    a = np.asarray(crop).astype(np.float64)
    x = a.reshape(-1, 3)
    x = x - x.mean(axis=0)
    cov = np.cov(x[::17].T)
    _, evecs = np.linalg.eigh(cov)
    for i in range(3):
        img = _norm(a @ evecs[:, i])
        yield img
        yield _squash(img)


def _opponent_variants(crop: Image.Image):
    """Quet huong chieu mau ar*R + ag*G - B (module beige/vang doi mau voi
    nen xam-xanh). Sap xep huong gan (0.25, 0.5) truoc vi hay thanh cong
    nhat tren anh mau; van quet het luoi de tong quat cho anh sang khac."""
    a = np.asarray(crop).astype(np.float64)
    dirs = [(ar, ag) for ar in np.arange(-0.5, 1.01, 0.25)
            for ag in np.arange(-0.5, 1.01, 0.25)]
    dirs.sort(key=lambda d: abs(d[0] - 0.25) + abs(d[1] - 0.5))
    for ar, ag in dirs:
        img = _norm(a @ np.array([ar, ag, -1.0]))
        yield _squash(img)
        yield img


# --------------------------------------------------------------------------
# Giai ma
# --------------------------------------------------------------------------
def _decode(img: Image.Image, binarizers) -> str | None:
    bordered = ImageOps.expand(img, border=24, fill=255)  # quiet zone
    for binarizer in binarizers:
        try:
            results = zxingcpp.read_barcodes(
                bordered,
                formats=zxingcpp.DataMatrix,
                binarizer=binarizer,
                try_denoise=True,   # quan trong: +3 anh o stage 1 khi bat
                try_invert=True,    # module co the sang hoac toi hon nen
                try_rotate=True,    # code thuong xoay 180 do
            )
        except Exception:
            continue
        for res in results:
            if res.text:  # chi co text khi ECC/checksum hop le
                return res.text
    return None


def _try_variants(variants, binarizers, deadline: float) -> str | None:
    for var in variants:
        if time.monotonic() > deadline:
            return None
        code = _decode(var, binarizers)
        if code:
            return code
    return None


# --------------------------------------------------------------------------
# Pipeline tren mot anh (toan anh hoac mot crop ROI)
# --------------------------------------------------------------------------
def _pipeline(im: Image.Image, fast: bool, deadline: float) -> str | None:
    w, h = im.size
    full = im
    right = im.crop((int(w * 0.40), 0, w, h))  # code nam phia phai tab

    # Stage 1 - nhanh: downscale 1400px, kenh gray + R-B, LocalAverage.
    for crop in (full, right):
        code = _try_variants(_light_variants(_downscale(crop)),
                             [_LOCAL], deadline)
        if code:
            return code
    if fast:
        return None

    # Stage 2 - full resolution, ca hai binarizer (cuu anh mo/nhieu nho).
    for crop in (right, full):
        code = _try_variants(_light_variants(crop),
                             [_LOCAL, _GLOBAL], deadline)
        if code:
            return code

    # Stage 3 - gamma / min-max (anh qua sang hoac thieu sang).
    code = _try_variants(_gamma_variants(_downscale(right)),
                         [_LOCAL, _GLOBAL], deadline)
    if code:
        return code

    # Stage 4 - cac he so aspect khac (nghieng/perspective).
    code = _try_variants(_aspect_variants(_downscale(right)),
                         [_LOCAL, _GLOBAL], deadline)
    if code:
        return code

    # Stage 5 - kenh mau phu (tong quat cho mau module khac).
    code = _try_variants(_extra_channel_variants(_downscale(right)),
                         [_LOCAL, _GLOBAL], deadline)
    if code:
        return code

    # Stage 6 - chieu mau: PCA (tu tim truc mau) + quet huong doi mau.
    # Cuu cac anh tuong phan cuc thap ma kenh co dinh (gray/R-B) bo sot.
    for crop in (right, full):
        code = _try_variants(_pca_variants(_downscale(crop, 1400)),
                             [_LOCAL, _GLOBAL], deadline)
        if code:
            return code
    for crop in (right, full):
        code = _try_variants(_opponent_variants(_downscale(crop, 1000)),
                             [_LOCAL], deadline)
        if code:
            return code
    return None


# --------------------------------------------------------------------------
# API chinh
# --------------------------------------------------------------------------
def read_code(image, *, roi=None, roi_fallback: bool = True,
              fast: bool = False, max_time_s: float = 15.0) -> str:
    """
    Doc DataMatrix tu mot anh.

    Args:
        image: duong dan file, bytes, PIL Image, hoac numpy array RGB/gray.
        roi:   (x0, y0, x1, y1) vung chua code neu biet truoc (machine vision
               nen dung ROI co dinh, chua le 20-30% quanh code, code rong
               >= ~200px). Khi co roi, chay ROI truoc cho nhanh (ROI-first):
               tren anh mau nhanh ~5x (trung binh 0.54s so voi 2.77s).
        roi_fallback: True (mac dinh) = ROI tra "NG" thi chay tiep toan anh
               de giu nguyen ti le doc (49/68 tren anh mau); chi anh kho moi
               ton thoi gian. False = chi doc trong ROI (dung khi khong duoc
               phep doc code nam ngoai ROI).
        fast:  True = chi chay stage 1 nhanh (~0.6s/anh toan anh, ~0.1s/anh
               ROI, ti le doc thap hon).
        max_time_s: gioi han thoi gian tong, chia cho ca luot ROI va luot
               toan anh (luot ROI duoc cap 40% de luon con thoi gian fallback).

    Returns:
        Noi dung code neu giai ma duoc (da qua kiem tra ECC/checksum),
        nguoc lai "NG". Khong bao gio raise exception, khong doan ky tu.
    """
    try:
        im = _to_rgb(image)
        start = time.monotonic()
        deadline = start + max_time_s
        if roi is not None:
            roi_im = im.crop(tuple(int(v) for v in roi))
            if roi_fallback:
                roi_deadline = min(deadline, start + max_time_s * 0.4)
            else:
                roi_deadline = deadline
            code = _pipeline(roi_im, fast, roi_deadline)
            if code:
                return code
            if not roi_fallback:
                return "NG"
        code = _pipeline(im, fast, deadline)
        if code:
            return code
    except Exception:
        return "NG"
    return "NG"
