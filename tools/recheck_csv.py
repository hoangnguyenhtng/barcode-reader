"""Recheck failed GUI CSV rows without altering user photos, CSV or ROI state."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def failed_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    failed = [row for row in rows if row.get('status') not in ('ok', 'pending', 'running', '')
              and row.get('ok', '').casefold() != 'true']
    return rows, failed


def evaluate(task):
    index, row, budget = task
    import cv2
    from modern_reader import CodeReader, ReaderConfig
    cv2.setNumThreads(1)
    roi = tuple(map(int, row['roi'].split(','))) if row.get('roi') else None
    formats = tuple(row['formats'].split(',')) if row.get('formats') else ('DataMatrix', 'QRCode')
    config = ReaderConfig(mode=row.get('mode') or 'maximum', formats=formats, max_time_s=budget)
    result = CodeReader(config).read_detailed(row['file'], roi=roi)
    return dict(index=index, file=row['file'], roi=roi, old_status=row['status'],
                old_elapsed_s=row.get('elapsed_s', ''), **result.to_dict())


def previews(rows, folder):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    if not rows:
        return
    crops = folder / 'crops'
    crops.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (3*300, ((len(rows)+2)//3)*460), '#e6eaf0')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        path = Path(row['file'])
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = map(int, row['roi'].split(','))
        crop = image[y0:y1, x0:x1]
        cv2.imencode('.png', crop)[1].tofile(crops/(path.stem+'.png'))
        height, width = image.shape[:2]
        context = image[max(0,y0-160):min(height,y1+160), max(0,x0-160):min(width,x1+160)]
        cv2.imencode('.png', context)[1].tofile(crops/(path.stem+'_context.png'))
        photo = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        photo.thumbnail((280,420))
        left, top = (index%3)*300+10, (index//3)*460+30
        sheet.paste(photo,(left,top))
        draw.text((left,top-22),f'{index+1}. {path.stem[-9:]}',fill='black')
    sheet.save(folder/'contact_sheet.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'artifacts/ng_recheck/baseline.json')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-time', type=float, default=40)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    rows, failed = failed_rows(args.csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    previews(failed, args.out.parent)
    counts = dict(Counter(row['status'] for row in rows))
    print(json.dumps(dict(source_counts=counts, selected=len(failed))),flush=True)
    if args.prepare_only:
        return
    output = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate,(index+1,row,args.max_time)) for index,row in enumerate(failed)]
        for future in as_completed(futures):
            result = future.result()
            output.append(result)
            print(json.dumps({key:result[key] for key in ('index','ok','code','status','elapsed_s')}, ensure_ascii=True),flush=True)
    output.sort(key=lambda row:row['index'])
    report = dict(source_csv=str(args.csv.resolve()),source_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                  source_counts=counts, selected=len(failed), decoded=sum(row['ok'] for row in output),
                  max_time_s=args.max_time, rows=output)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    destination = args.out.with_suffix('.csv')
    fields = ('index','file','roi','old_status','old_elapsed_s','ok','status','code','symbology','elapsed_s','method')
    with destination.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in output:
            writer.writerow({key:','.join(map(str,row[key])) if key=='roi' and row[key] else row.get(key,'') for key in fields})
    print(json.dumps(dict(report=str(args.out), decoded=report['decoded'],total=len(output))),flush=True)


if __name__=='__main__':main()
