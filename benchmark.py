"""
benchmark.py - Cong cu kiem thu, doi chieu va danh gia tong quat cho read_code_final.py.

Tinh nang:
  1. Do ty le doc (decode rate), thoi gian (avg/median/P95/max), phan bo theo Level (L1..L9)
     cho 3 che do FAST, BALANCED, MAXIMUM tren tap anh thuc te.
  2. So sanh truc tiep voi 4 file ma nguon cu (read_code.py .. read_code_4.py).
  3. Chay bo kiem thu tong quat hoa & an toan (Stress Test Suite):
     - Da chuan ma: DataMatrix, QR, MicroQR, Code128, Code39, PDF417, EAN13, Aztec
     - Da dieu kien kho: xoay 0-360 do, phoi canh, keo gian anamorphic, mo, nhieu,
       bong do, dao cuc tinh, thieu quiet zone, dot-peen, tray xuoc, so 0 o dau
     - Kiem tra an toan: nhieu ma khac nhau -> "NG", nhieu ma giong nhau -> ma,
       anh loi/rong -> "NG", tinh bat bien mang dau vao (input immutability).

Vi du:
    python benchmark.py --modes fast balanced maximum --workers 4
    python benchmark.py --stress
    python benchmark.py --modes balanced --compare-legacy
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import zxingcpp

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_code_final import read_code, read_code_detailed


# ==============================================================================
# 1. WORKER THUC THI TREN TAP ANH THUC TE
# ==============================================================================
def _eval_one_final(args: Tuple[str, str, Optional[float]]):
    path, mode, max_t = args
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    res = read_code_detailed(img, mode=mode, max_time_s=max_t)
    dt = time.perf_counter() - t0
    return {
        "file": os.path.basename(path),
        "code": res.code if res.ok else "NG",
        "ok": res.ok,
        "level": res.level,
        "method": res.method,
        "symbology": res.symbology,
        "time_s": round(dt, 4),
        "extra": res.extra,
    }


def _eval_one_legacy(args: Tuple[str, str, str, float]):
    path, mod_name, mode, max_t = args
    mod = __import__(mod_name)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    if mod_name == "read_code_4":
        code = mod.read_code(img, mode=mode, max_time_s=max_t)
    else:
        code = mod.read_code(img, fast=(mode == "fast"), max_time_s=max_t)
    dt = time.perf_counter() - t0
    return {
        "file": os.path.basename(path),
        "code": code,
        "ok": (code != "NG"),
        "level": 0,
        "method": f"{mod_name}:{mode}",
        "symbology": "DataMatrix" if code != "NG" else "",
        "time_s": round(dt, 4),
        "extra": {},
    }


def load_reference_csv(csv_path: Optional[str]) -> Dict[str, str]:
    if not csv_path or not os.path.isfile(csv_path):
        return {}
    ref: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            fn = row.get("Filename") or row.get("file")
            cd = row.get("Decoded_Code") or row.get("code")
            if fn and cd:
                ref[fn.strip()] = cd.strip()
    return ref


def summarize_run(label: str, rows: List[Dict[str, Any]], wall_s: float, ref: Dict[str, str]) -> Dict[str, Any]:
    n = len(rows)
    ok_rows = [r for r in rows if r["ok"]]
    ng_rows = [r for r in rows if not r["ok"]]
    times = [r["time_s"] for r in rows]
    mismatches = []
    for r in ok_rows:
        if r["file"] in ref and ref[r["file"]] != r["code"]:
            mismatches.append((r["file"], r["code"], ref[r["file"]]))

    lvl_counts = Counter(f"L{r['level']}" for r in ok_rows)
    stats = {
        "label": label,
        "ok": len(ok_rows),
        "ng": len(ng_rows),
        "total": n,
        "rate_pct": round(100.0 * len(ok_rows) / max(1, n), 2),
        "mismatches_vs_ref": len(mismatches),
        "avg_s": round(float(np.mean(times)), 4) if times else 0.0,
        "median_s": round(float(np.median(times)), 4) if times else 0.0,
        "p95_s": round(float(np.percentile(times, 95)), 4) if times else 0.0,
        "max_s": round(float(np.max(times)), 4) if times else 0.0,
        "wall_s": round(wall_s, 2),
        "level_breakdown": dict(sorted(lvl_counts.items())),
        "ng_files": [r["file"] for r in ng_rows],
        "mismatches": mismatches,
        "rows": rows,
    }
    print(
        f"[{label:22s}] {stats['ok']:2d}/{n} ({stats['rate_pct']:5.1f}%) | "
        f"avg={stats['avg_s']:.3f}s med={stats['median_s']:.3f}s p95={stats['p95_s']:.3f}s max={stats['max_s']:.3f}s | "
        f"mismatches={len(mismatches)} | levels={stats['level_breakdown']}",
        flush=True,
    )
    if ng_rows:
        print(f"   NG ({len(ng_rows)}): {', '.join(stats['ng_files'])}", flush=True)
    if mismatches:
        print(f"   MISMATCHES: {mismatches}", flush=True)
    return stats


# ==============================================================================
# 2. BO KIEM THU TONG QUAT HOA & AN TOAN (MULTI-SYMBOLOGY & DEGRADATION STRESS SUITE)
# ==============================================================================
def _make_barcode_bgr(text: str, fmt_name: str, scale: int = 5, pad: int = 24) -> np.ndarray:
    fmt = getattr(zxingcpp.BarcodeFormat, fmt_name)
    bc = zxingcpp.create_barcode(text, fmt)
    gray = np.asarray(zxingcpp.write_barcode_to_image(bc, scale=scale), dtype=np.uint8)
    if pad > 0:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _place_on_canvas(patch: np.ndarray, ch: int = 640, cw: int = 800, bg_val: int = 200,
                     pos: str = "center", textured: bool = False) -> np.ndarray:
    rng = np.random.default_rng(42)
    if textured:
        canvas = rng.integers(80, 175, size=(ch, cw, 3), dtype=np.uint8)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    else:
        canvas = np.full((ch, cw, 3), bg_val, dtype=np.uint8)
    ph, pw = patch.shape[:2]
    if ph >= ch - 4 or pw >= cw - 4:
        sc = min((ch - 20) / ph, (cw - 20) / pw)
        patch = cv2.resize(patch, (max(1, int(pw * sc)), max(1, int(ph * sc))), interpolation=cv2.INTER_AREA)
        ph, pw = patch.shape[:2]
    if pos == "center":
        y0, x0 = (ch - ph) // 2, (cw - pw) // 2
    elif pos == "top_left_edge":
        y0, x0 = 2, 2
    elif pos == "bottom_right_edge":
        y0, x0 = ch - ph - 2, cw - pw - 2
    else:
        y0, x0 = 40, 40
    canvas[y0:y0 + ph, x0:x0 + pw] = patch
    return canvas


def run_stress_suite(mode: str = "balanced") -> Dict[str, Any]:
    """Chay 25+ bai kiem thu tong quat hoa da chuan ma, da dieu kien kho va kiem tra an toan."""
    print("\n=== GENERALIZATION & SAFETY STRESS TEST SUITE ===", flush=True)
    rng = np.random.default_rng(12345)
    cases: List[Tuple[str, Any, str]] = []

    # A. Da chuan ma & giu so 0 o dau
    cases.append(("sym_DataMatrix_18", _place_on_canvas(_make_barcode_bgr("DM-TEST-00987654321", "DataMatrix", 6)), "DM-TEST-00987654321"))
    cases.append(("sym_QRCode", _place_on_canvas(_make_barcode_bgr("https://example.com/00123", "QRCode", 6)), "https://example.com/00123"))
    cases.append(("sym_MicroQR", _place_on_canvas(_make_barcode_bgr("00456", "MicroQRCode", 8)), "00456"))
    cases.append(("sym_Code128_leading0", _place_on_canvas(_make_barcode_bgr("000123456789", "Code128", 3)), "000123456789"))
    cases.append(("sym_Code39", _place_on_canvas(_make_barcode_bgr("ABC-0039", "Code39", 3)), "ABC-0039"))
    cases.append(("sym_PDF417", _place_on_canvas(_make_barcode_bgr("PDF417-SN-00042", "PDF417", 3)), "PDF417-SN-00042"))
    cases.append(("sym_EAN13", _place_on_canvas(_make_barcode_bgr("0012345678905", "EAN13", 4)), "0012345678905"))
    cases.append(("sym_Aztec", _place_on_canvas(_make_barcode_bgr("AZTEC-007", "Aztec", 6)), "AZTEC-007"))

    # B. Bien dang hinh hoc (xoay goc bat ky, phoi canh, anamorphic, sat mep, nho)
    # Xoay 37 do (mo rong khung truoc khi xoay de KHONG cat mat goc ma!)
    base_dm = _make_barcode_bgr("GEOM-DM-2026-001", "DataMatrix", 8, pad=45)
    dm_can = _place_on_canvas(base_dm, 520, 520, 255)
    M_rot = cv2.getRotationMatrix2D((260, 260), 37, 1.0)
    rot_dm = cv2.warpAffine(dm_can, M_rot, (520, 520), borderValue=(255, 255, 255))
    cases.append(("geom_rot37_DM", _place_on_canvas(rot_dm, 700, 800, textured=True), "GEOM-DM-2026-001"))

    # Xoay 133 do Code128
    base_128 = _make_barcode_bgr("ROT128-0099", "Code128", 3, pad=30)
    bh, bw = base_128.shape[:2]
    can_128 = _place_on_canvas(base_128, 600, 600, 255)
    M133 = cv2.getRotationMatrix2D((300, 300), 133, 1.0)
    cases.append(("geom_rot133_Code128", cv2.warpAffine(can_128, M133, (600, 600), borderValue=(255, 255, 255)), "ROT128-0099"))

    # Bien dang phoi canh (keystone warp)
    qr_p = _make_barcode_bgr("PERSP-QR-0055", "QRCode", 8, pad=30)
    qh, qw = qr_p.shape[:2]
    src_q = np.array([[0, 0], [qw - 1, 0], [qw - 1, qh - 1], [0, qh - 1]], dtype=np.float32)
    dst_q = np.array([[qw * 0.14, qh * 0.06], [qw * 0.88, qh * 0.12], [qw * 0.96, qh * 0.94], [qw * 0.04, qh * 0.88]], dtype=np.float32)
    warped_qr = cv2.warpPerspective(qr_p, cv2.getPerspectiveTransform(src_q, dst_q), (qw, qh), borderValue=(220, 220, 220))
    cases.append(("geom_perspective_QR", _place_on_canvas(warped_qr, textured=True), "PERSP-QR-0055"))

    # Keo gian anamorphic 2:1 doc & 2:1 ngang
    anam_v = cv2.resize(base_dm, (base_dm.shape[1], base_dm.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
    cases.append(("geom_anamorphic_2xV", _place_on_canvas(anam_v, 900, 900, 140), "GEOM-DM-2026-001"))
    anam_h = cv2.resize(base_dm, (base_dm.shape[1] * 2, base_dm.shape[0]), interpolation=cv2.INTER_LINEAR)
    cases.append(("geom_anamorphic_2xH", _place_on_canvas(anam_h, 900, 900, 140), "GEOM-DM-2026-001"))

    # Sat mep anh & thieu quiet zone (pad=0)
    no_qz = _make_barcode_bgr("NO-QUIET-001", "DataMatrix", 7, pad=0)
    cases.append(("geom_missing_quiet_zone", no_qz, "NO-QUIET-001"))
    cases.append(("geom_corner_edge", _place_on_canvas(_make_barcode_bgr("CORNER-007", "QRCode", 4, pad=4), 600, 800, 180, pos="top_left_edge", textured=True), "CORNER-007"))

    # C. Anh sang, cuc tinh & chat luong anh
    inv_dm = 255 - base_dm
    cases.append(("light_inverted_DM", _place_on_canvas(inv_dm, bg_val=30), "GEOM-DM-2026-001"))

    # Tuong phan cuc thap + anh toi
    dark_low = np.clip(base_dm.astype(np.float32) * 0.14 + 22.0, 0, 255).astype(np.uint8)
    cases.append(("light_dark_lowcontrast", _place_on_canvas(dark_low, bg_val=45), "GEOM-DM-2026-001"))

    # Bong do khong deu (gradient chieu sang manh)
    sh_img = _place_on_canvas(qr_p, 500, 500, 240).astype(np.float32)
    grad = np.linspace(0.22, 1.0, 500, dtype=np.float32)[None, :, None]
    cases.append(("light_heavy_shadow", np.clip(sh_img * grad, 0, 255).astype(np.uint8), "PERSP-QR-0055"))

    # Mat net (defocus blur) + nhieu Gaussian
    blur_noisy = cv2.GaussianBlur(base_dm, (9, 9), 2.4).astype(np.float32)
    blur_noisy = np.clip(blur_noisy + rng.normal(0, 12, blur_noisy.shape), 0, 255).astype(np.uint8)
    cases.append(("qual_defocus_noisy_DM", _place_on_canvas(blur_noisy, bg_val=240), "GEOM-DM-2026-001"))

    # Nen JPEG chat luong thap (Q=12)
    _, enc = cv2.imencode(".jpg", _place_on_canvas(qr_p, 480, 480, 240), [cv2.IMWRITE_JPEG_QUALITY, 12])
    cases.append(("qual_jpeg_q12_QR", cv2.imdecode(enc, cv2.IMREAD_COLOR), "PERSP-QR-0055"))

    # Dot-peen mo phong (chia o thanh cham roi)
    dp = base_dm.copy()
    dp_inv = 255 - dp
    dp_inv = cv2.erode(dp_inv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cases.append(("mat_dot_peen_DM", _place_on_canvas(255 - dp_inv, bg_val=230), "GEOM-DM-2026-001"))

    # Tray xuoc / che khuat 1 phan QR (ECC-H/Q chuan cong nghiep)
    bc_qrh = zxingcpp.create_barcode("PERSP-QR-0055", zxingcpp.BarcodeFormat.QRCode, ec_level="H")
    qr_h = cv2.cvtColor(cv2.copyMakeBorder(np.asarray(zxingcpp.write_barcode_to_image(bc_qrh, scale=8), dtype=np.uint8), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
    qhh, qhw = qr_h.shape[:2]
    scr = qr_h.copy()
    cv2.line(scr, (40, qhh // 2), (qhw - 40, qhh // 2 + 12), (240, 240, 240), 9)
    cases.append(("qual_scratched_QR", _place_on_canvas(scr, bg_val=240), "PERSP-QR-0055"))

    # D. Quy tac an toan da ma & dau vao loi
    # 2 ma GIONG NHAU -> phai tra ve ma
    same2 = np.full((420, 760, 3), 240, dtype=np.uint8)
    p1 = _make_barcode_bgr("SAME-CODE-001", "QRCode", 5, pad=16)
    h1, w1 = p1.shape[:2]
    same2[80:80 + h1, 60:60 + w1] = p1
    same2[80:80 + h1, 420:420 + w1] = p1
    cases.append(("safety_two_identical", same2, "SAME-CODE-001"))

    # 2 ma KHAC NHAU -> BAT BUOC tra ve "NG"
    diff2 = np.full((420, 760, 3), 240, dtype=np.uint8)
    p2 = _make_barcode_bgr("DIFF-CODE-002", "QRCode", 5, pad=16)
    h2, w2 = p2.shape[:2]
    diff2[80:80 + h1, 60:60 + w1] = p1
    diff2[80:80 + h2, 420:420 + w2] = p2
    cases.append(("safety_two_different_NG", diff2, "NG"))

    # Anh rong / nhieu ngau nhien / None -> BAT BUOC tra ve "NG"
    cases.append(("safety_noise_only_NG", rng.integers(0, 255, (400, 400, 3), dtype=np.uint8), "NG"))
    cases.append(("safety_blank_NG", np.full((300, 300, 3), 128, dtype=np.uint8), "NG"))
    cases.append(("safety_none_NG", None, "NG"))
    cases.append(("safety_empty_arr_NG", np.zeros((0, 0, 3), dtype=np.uint8), "NG"))

    passed = 0
    immut_ok = True
    details = []
    for name, inp, expected in cases:
        h_before = hashlib.sha256(inp.tobytes()).hexdigest() if isinstance(inp, np.ndarray) else None
        t0 = time.perf_counter()
        got = read_code(inp, mode=mode)
        dt = time.perf_counter() - t0
        if isinstance(inp, np.ndarray):
            h_after = hashlib.sha256(inp.tobytes()).hexdigest()
            if h_before != h_after:
                immut_ok = False
        ok = (got == expected)
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:26s} expected={expected!r:28s} got={got!r:28s} ({dt*1000:6.1f}ms)", flush=True)
        details.append({"case": name, "expected": expected, "got": got, "pass": ok, "ms": round(dt * 1000, 1)})

    print(f"Stress Suite: {passed}/{len(cases)} passed | Input Immutability: {'OK' if immut_ok else 'FAILED'}", flush=True)
    return {"passed": passed, "total": len(cases), "immutability_ok": immut_ok, "details": details}


def main():
    parser = argparse.ArgumentParser(description="Benchmark read_code_final.py vs legacy versions")
    parser.add_argument("--dir", default=".", help="Thu muc chua anh kiem thu")
    parser.add_argument("--modes", nargs="+", default=["fast", "balanced", "maximum"], choices=["fast", "balanced", "maximum"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ref", default="decoded_results.csv", help="File CSV doi chieu (tuy chon)")
    parser.add_argument("--compare-legacy", action="store_true", help="So sanh them voi read_code.py..read_code_4.py")
    parser.add_argument("--stress", action="store_true", help="Chay bo kiem thu tong quat hoa & an toan")
    parser.add_argument("--out", default="", help="Duong dan file JSON luu ket qua benchmark")
    args = parser.parse_args()

    files = sorted(
        f for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        for f in glob.glob(os.path.join(args.dir, ext))
    )
    ref = load_reference_csv(args.ref)
    summary: Dict[str, Any] = {"dataset_count": len(files), "runs": {}}

    if files:
        print(f"=== BENCHMARKING ON {len(files)} IMAGES IN {os.path.abspath(args.dir)} ===", flush=True)
        for mode in args.modes:
            t0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                rows = list(ex.map(_eval_one_final, [(f, mode, None) for f in files]))
            summary["runs"][f"final_{mode}"] = summarize_run(f"final_{mode}", rows, time.perf_counter() - t0, ref)

        if args.compare_legacy:
            for mod_name, lmode, tmax in (
                ("read_code", "balanced", 15.0),
                ("read_code_4", "fast", 15.0),
                ("read_code_4", "maximum", 30.0),
            ):
                t0 = time.perf_counter()
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    rows = list(ex.map(_eval_one_legacy, [(f, mod_name, lmode, tmax) for f in files]))
                lbl = f"{mod_name}_{lmode}"
                summary["runs"][lbl] = summarize_run(lbl, rows, time.perf_counter() - t0, ref)

    if args.stress:
        summary["stress"] = run_stress_suite(mode="balanced")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)
        print(f"\nSaved benchmark JSON -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
