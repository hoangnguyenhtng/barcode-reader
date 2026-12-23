"""A portable-build smoke check: native libraries, spawn workers, ROIs and CSV."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import queue
import sys
import tempfile
import time


def run_self_test(output,sample=None,sample_roi=None):
    import cv2
    import numpy as np
    import zxingcpp
    from .folder_session import FolderRois
    from .gui_support import ImageItem, export_csv
    from .gui_worker import DecodeSession, DecodeTask
    from .models import ReaderConfig
    from .recovery import get_engine

    started=time.perf_counter()
    report={"ok":False,"frozen":bool(getattr(sys,'frozen',False)),"checks":[]}
    try:
        cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory(prefix='codereader-selftest-') as directory:
            folder=Path(directory)
            image=np.full((300,700),255,np.uint8)
            for x,text,fmt in ((30,'PORTABLE-0001','QRCode'),(390,'PORTABLE-0002','DataMatrix')):
                barcode=zxingcpp.create_barcode(text,getattr(zxingcpp.BarcodeFormat,fmt))
                patch=np.asarray(zxingcpp.write_barcode_to_image(barcode),np.uint8)
                patch=cv2.resize(patch,None,fx=6,fy=6,interpolation=cv2.INTER_NEAREST)
                image[40:40+patch.shape[0],x:x+patch.shape[1]]=patch
            path=folder/'two_codes.png';cv2.imencode('.png',image)[1].tofile(path)
            events=queue.Queue();session=DecodeSession(events)
            tasks=[DecodeTask('full',str(path)),DecodeTask('one',str(path),(0,0,350,300)),DecodeTask('two',str(path),(350,0,700,300))]
            session.start(tasks,ReaderConfig(mode='maximum'),workers=2)
            results={}
            try:
                while True:
                    kind,item_id,payload=events.get(timeout=60)
                    if kind=='result':results[item_id]=payload
                    elif kind=='error':raise RuntimeError(payload)
                    elif kind=='done':break
            finally:session.cancel();session.join(5)
            assert set(results['full'].code.splitlines())=={'PORTABLE-0001','PORTABLE-0002'}
            assert results['one'].code=='PORTABLE-0001' and results['two'].code=='PORTABLE-0002'
            assert len(results['full'].detections)==2
            assert all(len(hit.polygon)==4 for result in results.values() for hit in result.detections)
            assert all(x>=350 for x,y in results['two'].detections[0].polygon)
            assert sum(result.metrics['image_reads'] for result in results.values())==1
            report['checks']+=['native QR/DataMatrix','spawn worker','full image multiple codes','isolated ROI','single image load',
                               'code polygons in original image coordinates']
            engine=get_engine()
            assert callable(engine._run_level8_9_on_screened)
            report['checks'].append('bundled recovery engine and SciPy')
            book=FolderRois(folder);book.add((0,0,350,300));book.save()
            assert FolderRois.load(folder).resolve(path.name)[0][1]==(0,0,350,300)
            destination=folder/'result.csv'
            export_csv(destination,[ImageItem('full',path,result=results['full'])])
            with destination.open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
                assert len(rows)==2 and all(len(json.loads(row['code_polygon']))==4 for row in rows)
            report['checks']+=['persistent folder ROI','CSV per code']
        report['ok']=True
        if sample is not None:
            from .reader import CodeReader
            result=CodeReader(ReaderConfig(mode='maximum')).read_detailed(sample,roi=sample_roi)
            report['sample_roi']=sample_roi
            report['sample_result']=result.to_dict()
            if not result.ok:
                raise RuntimeError('The provided image did not decode')
            if not result.detections or not all(len(hit.polygon)==4 for hit in result.detections):
                raise RuntimeError('The provided image decoded without a code location')
            report['checks'].append('real image recovery')
    except Exception as exc:
        import traceback
        report['error']=str(exc);report['traceback']=traceback.format_exc()
        report['ok']=False
    report['elapsed_s']=time.perf_counter()-started
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if report['ok'] else 1
