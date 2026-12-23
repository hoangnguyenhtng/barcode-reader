"""Bounded diagnostic search on supplied crops, using valid native symbols only."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def search(task):
    index,path,roi,seconds,output=task
    import cv2
    import numpy as np
    import zxingcpp
    cv2.setNumThreads(1)
    Path(output).mkdir(parents=True,exist_ok=True)
    image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    x0,y0,x1,y1=roi
    image=image[y0:y1,x0:x1]
    started=time.perf_counter();deadline=started+seconds;attempts=0;hit=None
    def norm(channel):
        lo,hi=np.percentile(channel,(1,99))
        return np.clip((channel.astype(np.float32)-lo)*255/max(hi-lo,1e-5),0,255).astype(np.uint8)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    blue,green,red=cv2.split(image.astype(np.float32))
    channels=[('gray',gray),('G-B',norm(green-blue)),('R-B',norm(red-blue)),
              ('green',norm(green)),('red',norm(red)),('blue',norm(blue)),
              ('R-G',norm(red-green)),('saturation',cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[...,1])]
    def variants(channel):
        for clip in (1.5,3,6):
            yield f'clahe{clip}',cv2.createCLAHE(clip,(4,4)).apply(channel)
        yield 'raw',channel
        yield 'normalize',norm(channel)
        for kernel in ((1,3),(1,5),(3,3),(3,5)):
            yield f'blur{kernel}',cv2.GaussianBlur(channel,kernel,0)
        yield 'median3',cv2.medianBlur(channel,3)
        for sigma in (3,5,9,15,25):
            flat=norm(channel.astype(float)-cv2.GaussianBlur(channel.astype(float),(0,0),sigma))
            yield f'flat{sigma}',flat
            yield f'flat{sigma}:vertical',cv2.GaussianBlur(flat,(1,5),0)
    try:
        for channel_name,channel in channels:
            for view_name,view in variants(channel):
                for aspect in (.625,.5,.75,1):
                    for scale in (.75,.5,1,1.5):
                        sample=cv2.resize(view,None,fx=scale,fy=scale*aspect,
                                          interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
                        for invert in (True,False):
                            prepared=cv2.copyMakeBorder(255-sample if invert else sample,24,24,24,24,
                                                        cv2.BORDER_CONSTANT,value=255)
                            for binarizer in (zxingcpp.Binarizer.GlobalHistogram,zxingcpp.Binarizer.LocalAverage):
                                if time.perf_counter()>=deadline:raise TimeoutError
                                attempts+=1
                                results=zxingcpp.read_barcodes(prepared,formats=zxingcpp.BarcodeFormat.DataMatrix,
                                    try_rotate=True,try_downscale=False,is_pure=False,binarizer=binarizer,return_errors=False)
                                for result in results:
                                    if result.valid and result.text:
                                        pos=result.position
                                        points=[(p.x,p.y) for p in (pos.top_left,pos.top_right,pos.bottom_right,pos.bottom_left)]
                                        polygon=[(x0+(x-24)*image.shape[1]/sample.shape[1],
                                                  y0+(y-24)*image.shape[0]/sample.shape[0]) for x,y in points]
                                        hit=dict(code=result.text,symbology=result.format.name,valid=True,
                                                 channel=channel_name,view=view_name,aspect=aspect,scale=scale,
                                                 invert=invert,binarizer=binarizer.name,polygon=polygon)
                                        cv2.imencode('.png',prepared)[1].tofile(Path(output)/f'{index}_decoded.png')
                                        raise StopIteration
    except (TimeoutError,StopIteration):pass
    report=dict(index=index,file=str(path),roi=roi,elapsed_s=time.perf_counter()-started,attempts=attempts,hit=hit)
    (Path(output)/f'{index}_search.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=90)
    args=parser.parse_args()
    from tools.recheck_csv import failed_rows
    _,rows=failed_rows(ROOT/'Test QR SUB/ket_qua_giao_dien.csv')
    output=ROOT/'artifacts/ng_recheck/search';output.mkdir(parents=True,exist_ok=True)
    # Separate proposals: these two original ROIs do not contain the intended code.
    adjusted={7:(960,2340,1260,2800),9:(1980,1690,2260,2150)}
    tasks=[(i+1,Path(row['file']),adjusted.get(i+1,tuple(map(int,row['roi'].split(',')))),args.seconds,output)
           for i,row in enumerate(rows)]
    reports=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(search,task) for task in tasks]):
            result=future.result();reports.append(result)
            print(json.dumps(result),flush=True)
    reports.sort(key=lambda row:row['index'])
    (output/'all.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')


if __name__=='__main__':main()
