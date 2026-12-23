"""Compare the compact-photo rescue with the same inputs and decoder settings."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import zxingcpp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modern_reader import CodeReader, ReaderConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    source = ROOT / 'tests/fixtures/dpm_small_metal.png'
    small = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR)
    scene = np.full((280, 360, 3), 165, np.uint8)
    height, width = small.shape[:2]
    scene[45:45 + height, 70:70 + width] = small
    cases = [
        ('metal_full', small, None, 'CVSKO4200297400'),
        ('metal_roi', scene, (70, 45, 70 + width, 45 + height), 'CVSKO4200297400'),
        ('metal_rotated', cv2.rotate(small, cv2.ROTATE_90_CLOCKWISE), None, 'CVSKO4200297400'),
    ]
    for fmt in ('QRCode', 'DataMatrix', 'Code128'):
        text = 'EASY-000123'
        barcode = zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, fmt))
        view = np.asarray(zxingcpp.write_barcode_to_image(barcode), np.uint8)
        view = cv2.resize(view, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        view = cv2.copyMakeBorder(view, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        cases.append((f'easy_{fmt}', view, None, text))
    reader = CodeReader(ReaderConfig(mode='maximum'))
    # Exclude lazy native import and library initialization from measured reads.
    reader.read_detailed(cases[-1][1])
    rows = []
    for repeat in range(args.repeats):
        for name, image, roi, expected in cases:
            result = reader.read_detailed(image, roi=roi)
            rows.append(dict(case=name, repeat=repeat, correct=result.ok and result.code == expected,
                             **result.to_dict()))
    summary = {}
    for name, *_ in cases:
        subset = [row for row in rows if row['case'] == name]
        summary[name] = dict(correct=sum(row['correct'] for row in subset), total=len(subset),
                             median_ms=float(np.median([row['elapsed_s'] * 1000 for row in subset])),
                             methods=sorted({row['method'] for row in subset}))
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  config=dict(mode='maximum', max_time_s=40),
                  timing='One process, one OpenCV thread; input arrays already loaded; one warm-up read.',
                  summary=summary, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
