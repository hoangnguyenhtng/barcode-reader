"""Reproducible comparison: original, compatibility fix alone, and modern reader.

No result from this script is an independent ground truth. Correctness is only
reported for files covered by the user-supplied reference CSV.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import platform
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"


def _evaluate(task):
    path, engine_name, mode, budget = task
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    # Imports are excluded for every engine; image loading is measured separately.
    if engine_name == "legacy":
        import read_code_final as engine
    elif engine_name == "compatible":
        from modern_reader.recovery import get_engine
        engine = get_engine(accelerated=False)
    else:
        from modern_reader import CodeReader, ReaderConfig
        from modern_reader.recovery import get_engine
        get_engine()  # Match the other engines: imports/startup are outside decode timing.
        reader = CodeReader(ReaderConfig(mode=mode, max_time_s=budget))
    started = time.perf_counter()
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    io_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    result = (reader.read_detailed(image) if engine_name == "modern"
              else engine.read_code_detailed(image, mode=mode, max_time_s=budget))
    elapsed = time.perf_counter() - started
    return {
        "file": str(path), "name": Path(path).name,
        "code": result.code, "ok": result.ok, "method": result.method,
        "symbology": result.symbology,
        "elapsed_s": elapsed, "io_ms": io_ms,
        "status": getattr(result, "status", "ok" if result.ok else "not_found"),
        "attempts": getattr(result, "attempts", None),
        "diagnostics": getattr(result, "diagnostics", []),
    }


def summarize(rows, reference, wall_s):
    import numpy as np
    labeled = [row for row in rows if row["name"] in reference]
    correct = [row for row in labeled if row["ok"] and row["code"] == reference[row["name"]]]
    wrong = [row for row in labeled if row["ok"] and row["code"] != reference[row["name"]]]
    durations = [row["elapsed_s"] for row in rows]
    return {
        "total": len(rows), "decoded": sum(row["ok"] for row in rows),
        "labeled": len(labeled), "correct": len(correct), "wrong": len(wrong),
        "correct_pct": 100 * len(correct) / len(labeled) if labeled else None,
        "unlabeled": len(rows) - len(labeled),
        "avg_s": float(np.mean(durations)) if durations else 0,
        "median_s": float(np.median(durations)) if durations else 0,
        "p95_s": float(np.percentile(durations, 95)) if durations else 0,
        "max_s": max(durations, default=0), "wall_s": wall_s,
        "wrong_files": [row["name"] for row in wrong],
        "not_decoded": [row["name"] for row in rows if not row["ok"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("Image"))
    parser.add_argument("--ref", type=Path, default=Path("decoded_results.csv"))
    parser.add_argument("--engines", nargs="+", choices=("legacy", "compatible", "modern"), default=["modern"])
    parser.add_argument("--mode", choices=("fast", "balanced", "maximum"), default="balanced")
    parser.add_argument("--max-time", type=float)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--labeled-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=Path("artifacts/modern_benchmark.json"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    reference = {}
    if args.ref.is_file():
        with args.ref.open(encoding="utf-8-sig", newline="") as stream:
            reference = {row["Filename"]: row["Decoded_Code"] for row in csv.DictReader(stream)}
    files = sorted(path for path in args.dir.rglob("*")
                   if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    if args.labeled_only:
        files = [path for path in files if path.name in reference]
    if args.limit is not None:
        files = files[:args.limit]
    if not files:
        parser.error("No images found for the requested selection")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "workers": args.workers, "mode": args.mode, "runs": {}}
    for engine_name in args.engines:
        rows = []
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            tasks = [(str(path), engine_name, args.mode, args.max_time) for path in files]
            for row in executor.map(_evaluate, tasks):
                rows.append(row)
                if len(rows) % 10 == 0 or len(rows) == len(files):
                    print(f"{engine_name}: {len(rows)}/{len(files)}", flush=True)
        summary = summarize(rows, reference, time.perf_counter() - started)
        report["runs"][engine_name] = {"summary": summary, "rows": rows}
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(engine_name, json.dumps(summary, ensure_ascii=True), flush=True)
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
