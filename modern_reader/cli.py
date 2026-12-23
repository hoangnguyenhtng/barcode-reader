"""Command-line interface for single images, directories and JSONL output."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from .batch import read_many
from .models import ReaderConfig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Modern industrial 1D/2D barcode reader")
    parser.add_argument("input", type=Path, help="Image file or image directory")
    parser.add_argument("--mode", choices=("fast", "balanced", "maximum"), default="balanced")
    parser.add_argument("--formats", nargs="+", help="For example: DataMatrix QRCode Code128")
    parser.add_argument("--max-time", type=float, help="Cooperative processing budget per image, seconds")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--pattern", help="Optional full-match payload regular expression")
    parser.add_argument("--json", action="store_true", help="Print one JSON object per image")
    parser.add_argument("--out", type=Path, help="Save .csv or .jsonl results")
    parser.add_argument("--no-recovery", action="store_true", help="Use only the new fast cascade")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    values = dict(mode=args.mode, max_time_s=args.max_time, expected_pattern=args.pattern,
                  enable_recovery=not args.no_recovery)
    if args.formats:
        values["formats"] = tuple(args.formats)
    try:
        config = ReaderConfig(**values)
        from .reader import CodeReader
        reader = CodeReader(config)  # Fail clearly for invalid formats before starting workers.
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.input.is_dir():
        if args.roi:
            parser.error("--roi currently applies to a single image")
        files = sorted(path for path in args.input.rglob("*") if path.is_file()
                       and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
        if not files:
            parser.error("No image files found")
        results = read_many(files, config=config, workers=args.workers)
    else:
        if not args.input.is_file():
            parser.error(f"Input does not exist: {args.input}")
        results = iter([(str(args.input), reader.read_detailed(args.input, roi=args.roi))])
    output = None
    csv_writer = None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        output = args.out.open("w", encoding="utf-8-sig" if args.out.suffix.lower() == ".csv" else "utf-8", newline="")
        if args.out.suffix.lower() == ".csv":
            csv_writer = csv.DictWriter(output, fieldnames=("file", "code", "ok", "status", "symbology", "method", "elapsed_s", "attempts"))
            csv_writer.writeheader()
    failures = 0
    try:
        for path, result in results:
            payload = {"file": path, **result.to_dict()}
            if args.json:
                print(json.dumps(payload, ensure_ascii=True))
            else:
                print(f"{Path(path).name}: {result.code!r} [{result.status}] {result.elapsed_s:.3f}s {result.method}")
            if output:
                if csv_writer:
                    csv_writer.writerow({key: payload[key] for key in csv_writer.fieldnames})
                else:
                    output.write(json.dumps(payload, ensure_ascii=False) + "\n")
                output.flush()
            failures += not result.ok
    finally:
        if output:
            output.close()
    return 0 if failures == 0 else 2
