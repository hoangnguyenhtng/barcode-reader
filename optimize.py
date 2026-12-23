"""
optimize.py - Cong cu tu dong tim kiem va toi uu tham so cho read_code_final.py.

Chong Overfitting:
  - Tu dong tach tap du lieu thanh Tuning Set (60%) va Holdout Validation Set (40%)
    theo ty le phan tang (stratified), hoac dung rieng --val-dir neu co.
  - Chi tim kiem tham so tren Tuning Set, sau do danh gia doc lap tren Holdout Set.
  - Toi uu da muc tieu: toi da hoa ty le doc dung, 0 sai lech, toi thieu hoa thoi gian xu ly.

Vi du su dung:
    python optimize.py --dir . --mode balanced --trials 8 --workers 4
    python optimize.py --dir . --mode fast --out best_fast_config.json
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DecoderConfig, get_mode_config
from read_code_final import read_code_detailed
from benchmark import load_reference_csv


def _eval_with_cfg(args: Tuple[str, Dict[str, Any]]):
    path, cfg_dict = args
    cfg = DecoderConfig(**cfg_dict)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    res = read_code_detailed(img, config=cfg)
    dt = time.perf_counter() - t0
    return os.path.basename(path), (res.code if res.ok else "NG"), res.ok, res.level, dt


def evaluate_config(
    files: List[str],
    cfg: DecoderConfig,
    ref: Dict[str, str],
    workers: int = 4,
    time_weight: float = 0.02,
) -> Dict[str, Any]:
    cfg_dict = dataclasses.asdict(cfg)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_eval_with_cfg, [(f, cfg_dict) for f in files]))
    wall = time.perf_counter() - t0
    n = len(rows)
    ok_cnt = sum(1 for _, _, ok, _, _ in rows if ok)
    times = [dt for _, _, _, _, dt in rows]
    mismatches = sum(1 for fn, code, ok, _, _ in rows if ok and fn in ref and ref[fn] != code)
    rate = ok_cnt / max(1, n)
    avg_s = float(np.mean(times)) if times else 0.0
    # Ham muc tieu: uu tien tuyet doi 0 sai lech, sau do ty le doc, sau do toc do
    objective = rate * 100.0 - time_weight * avg_s * 10.0 - mismatches * 100.0
    return {
        "ok": ok_cnt,
        "total": n,
        "rate_pct": round(rate * 100.0, 2),
        "mismatches": mismatches,
        "avg_s": round(avg_s, 4),
        "p95_s": round(float(np.percentile(times, 95)), 4) if times else 0.0,
        "wall_s": round(wall, 2),
        "objective": round(objective, 4),
    }


def stratified_split(files: List[str], val_ratio: float = 0.4, seed: int = 42) -> Tuple[List[str], List[str]]:
    """Tach phan tang theo nhom PASS/FAIL de Tuning & Validation co phan bo dong deu."""
    rng = random.Random(seed)
    groups: Dict[str, List[str]] = {}
    for f in files:
        base = os.path.basename(f).upper()
        grp = "PASS" if base.startswith("PASS") else "FAIL"
        groups.setdefault(grp, []).append(f)
    train, val = [], []
    for grp_files in groups.values():
        g = list(grp_files)
        rng.shuffle(g)
        n_val = max(1, int(round(len(g) * val_ratio))) if len(g) >= 2 else 0
        val.extend(g[:n_val])
        train.extend(g[n_val:])
    return sorted(train), sorted(val)


def build_search_space(base_cfg: DecoderConfig, mode: str, trials: int, seed: int = 42) -> List[Tuple[str, DecoderConfig]]:
    """Sinh danh sach cau hinh ung vien (bao gom baseline + cac to hop tham so hop ly)."""
    rng = random.Random(seed)
    cands: List[Tuple[str, DecoderConfig]] = [("baseline", base_cfg.copy())]

    if mode == "fast":
        space = {
            "level1_max_widths": [(1000,), (1200,), (1400,)],
            "budget_l1_l2_ratio": [0.25, 0.35, 0.45],
            "roi_decode_scales": [(0.35,), (0.40,), (0.35, 0.50)],
            "dpm_std_kernels": [(7,), (7, 11), (11,)],
            "l5_max_rois": [1, 2],
            "max_time_s": [1.2, 1.5, 2.0],
        }
    elif mode == "balanced":
        space = {
            "level1_max_widths": [(1000,), (1200,), (1400,)],
            "budget_l1_l2_ratio": [0.08, 0.12, 0.18],
            "budget_l4_l5_ratio": [0.18, 0.25, 0.32],
            "roi_decode_scales": [(0.38,), (0.40, 0.28), (0.35, 0.50)],
            "dpm_blur_kernels": [(5,), (5, 9)],
            "l5_max_rois": [1, 2],
            "box_deconv_max_grids": [4, 6, 8],
            "bipolar_box_top_k": [12, 20, 28],
            "osd_max_order": [2, 3],
        }
    else:
        space = {
            "budget_l1_l2_ratio": [0.06, 0.08, 0.12],
            "budget_l4_l5_ratio": [0.12, 0.16, 0.22],
            "roi_decode_scales": [(0.40, 0.28), (0.40, 0.50, 0.28)],
            "box_deconv_max_grids": [8, 12, 16],
            "bipolar_box_top_k": [25, 35, 45],
            "osd_max_order": [2, 3],
        }

    for i in range(1, max(1, trials)):
        cfg = base_cfg.copy()
        changed = []
        # Dot bien 2-3 tham so ngau nhien moi vong
        keys = rng.sample(list(space.keys()), k=min(3, len(space)))
        for k in keys:
            val = rng.choice(space[k])
            setattr(cfg, k, val)
            changed.append(f"{k}={val}")
        cands.append((f"trial_{i:02d}(" + ",".join(changed) + ")", cfg))
    return cands


def main():
    parser = argparse.ArgumentParser(description="Tu dong tim kiem tham so toi uu cho read_code_final.py")
    parser.add_argument("--dir", default=".", help="Thu muc chua tap anh")
    parser.add_argument("--val-dir", default="", help="Thu muc tap Validation doc lap (tuy chon)")
    parser.add_argument("--mode", default="balanced", choices=["fast", "balanced", "maximum"])
    parser.add_argument("--trials", type=int, default=6, help="So luong cau hinh thu nghiem")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.4)
    parser.add_argument("--time-weight", type=float, default=0.05)
    parser.add_argument("--ref", default="decoded_results.csv")
    parser.add_argument("--out", default="", help="Luu cau hinh toi uu ra file JSON")
    args = parser.parse_args()

    all_files = sorted(
        f for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        for f in glob.glob(os.path.join(args.dir, ext))
    )
    if not all_files:
        print("Khong tim thay anh trong thu muc:", args.dir)
        return

    if args.val_dir:
        train_files = all_files
        val_files = sorted(
            f for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp")
            for f in glob.glob(os.path.join(args.val_dir, ext))
        )
    else:
        train_files, val_files = stratified_split(all_files, val_ratio=args.val_ratio)

    ref = load_reference_csv(args.ref)
    base_cfg = get_mode_config(args.mode)
    candidates = build_search_space(base_cfg, args.mode, args.trials)

    print(f"=== PARAMETER OPTIMIZATION (mode={args.mode}) ===", flush=True)
    print(f"Tuning set: {len(train_files)} images | Holdout Validation set: {len(val_files)} images", flush=True)

    tuning_results = []
    for name, cfg in candidates:
        res = evaluate_config(train_files, cfg, ref, workers=args.workers, time_weight=args.time_weight)
        print(
            f"  [TUNE] {name:60s} -> {res['ok']:2d}/{res['total']} ({res['rate_pct']:5.1f}%) "
            f"avg={res['avg_s']:.3f}s mm={res['mismatches']} obj={res['objective']:.2f}",
            flush=True,
        )
        tuning_results.append((res["objective"], name, cfg, res))

    tuning_results.sort(key=lambda x: -x[0])
    # Danh gia Top 2 cau hinh + Baseline tren Holdout Validation Set de chong Overfitting
    print("\n=== INDEPENDENT HOLDOUT VALIDATION ===", flush=True)
    to_validate = []
    seen = set()
    for _, name, cfg, t_res in tuning_results[:2] + [x for x in tuning_results if x[1] == "baseline"]:
        if name not in seen:
            seen.add(name)
            to_validate.append((name, cfg, t_res))

    val_scored = []
    for name, cfg, t_res in to_validate:
        v_res = evaluate_config(val_files, cfg, ref, workers=args.workers, time_weight=args.time_weight)
        print(
            f"  [VAL ] {name:60s} -> {v_res['ok']:2d}/{v_res['total']} ({v_res['rate_pct']:5.1f}%) "
            f"avg={v_res['avg_s']:.3f}s mm={v_res['mismatches']} obj={v_res['objective']:.2f}",
            flush=True,
        )
        val_scored.append((v_res["objective"], name, cfg, t_res, v_res))

    val_scored.sort(key=lambda x: -x[0])
    _, best_name, best_cfg, best_tune, best_val = val_scored[0]
    print(f"\nBEST GENERALIZING CONFIG: {best_name}", flush=True)
    print(f"  Tuning   : {best_tune['ok']}/{best_tune['total']} ({best_tune['rate_pct']}%) avg={best_tune['avg_s']}s", flush=True)
    print(f"  Holdout  : {best_val['ok']}/{best_val['total']} ({best_val['rate_pct']}%) avg={best_val['avg_s']}s", flush=True)

    if args.out:
        payload = {
            "mode": args.mode,
            "best_name": best_name,
            "tuning_metrics": best_tune,
            "validation_metrics": best_val,
            "config": dataclasses.asdict(best_cfg),
        }
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, ensure_ascii=False)
        print(f"Saved optimal config -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
