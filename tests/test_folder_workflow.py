from __future__ import annotations

import csv
from pathlib import Path
import queue
import tempfile
import time
import unittest

import cv2
import numpy as np
import zxingcpp

from modern_reader.folder_session import FolderRois, result_paths
from modern_reader.gui_support import ImageItem, export_csv
from modern_reader.gui_worker import DecodeSession, DecodeTask
from modern_reader.models import DecodeResult, Detection, ReaderConfig


class FolderWorkflowTests(unittest.TestCase):
    def test_malformed_roi_file_is_rejected_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);path=folder/'_CodeReader/roi.json'
            path.parent.mkdir()
            path.write_text('[]',encoding='utf-8')
            with self.assertRaises(ValueError):FolderRois.load(folder)

    def test_template_and_per_image_override_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            book=FolderRois(folder)
            number=book.add((10,20,110,120))
            book.edit('shifted.png',number,(30,40,130,140))
            book.save()
            loaded=FolderRois.load(folder)
            self.assertEqual(loaded.resolve('ordinary.png'),[(1,(10,20,110,120))])
            self.assertEqual(loaded.resolve('shifted.png'),[(1,(30,40,130,140))])
            loaded.apply_to_folder(1,(50,60,150,160))
            self.assertEqual(loaded.resolve('shifted.png'),[(1,(50,60,150,160))])
            loaded.remove(1)
            self.assertEqual(loaded.resolve('shifted.png'),[])

    def test_csv_emits_separate_codes_preserving_leading_zeroes(self):
        with tempfile.TemporaryDirectory() as directory:
            result=DecodeResult(code='0001\n0002',ok=True,status='ok',
                                detections=(Detection('0001','QRCode'),Detection('0002','DataMatrix')))
            path=Path(directory)/'result.csv'
            export_csv(path,[ImageItem('1',Path(directory)/'image.png',result=result)])
            with path.open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual([row['code'] for row in rows],['0001','0002'])
            self.assertTrue(all(row['scope']=='full_image' for row in rows))
            self.assertEqual([row['code_index'] for row in rows],['1','2'])

    def test_each_run_has_distinct_csv_per_source_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            folders=[Path(directory)/'A',Path(directory)/'B']
            first,_=result_paths(folders);second,_=result_paths(folders)
            self.assertEqual(len(first),2)
            self.assertTrue(all(first[folder]!=second[folder] for folder in folders))
            self.assertTrue(all(first[folder].parent.parent==folder for folder in folders))

    def test_multiple_rois_load_image_once_and_keep_separate_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            image=np.full((240,520),255,np.uint8)
            for x,text in ((20,'CACHE-A'),(280,'CACHE-B')):
                code=zxingcpp.create_barcode(text,zxingcpp.BarcodeFormat.DataMatrix)
                patch=np.asarray(zxingcpp.write_barcode_to_image(code),np.uint8)
                patch=cv2.resize(patch,None,fx=7,fy=7,interpolation=cv2.INTER_NEAREST)
                image[30:30+patch.shape[0],x:x+patch.shape[1]]=patch
            path=Path(directory)/'two.png'
            cv2.imencode('.png',image)[1].tofile(path)
            events=queue.Queue();session=DecodeSession(events)
            session.start([DecodeTask('A',str(path),(0,0,250,230)),DecodeTask('B',str(path),(260,0,520,230))],ReaderConfig(max_time_s=2),workers=2)
            found={}
            try:
                while True:
                    kind,item_id,payload=events.get(timeout=15)
                    if kind=='result':found[item_id]=payload
                    elif kind=='error':self.fail(payload)
                    elif kind=='done':break
            finally:
                session.cancel();session.join(5)
            self.assertEqual(found['A'].code,'CACHE-A')
            self.assertEqual(found['B'].code,'CACHE-B')
            self.assertEqual(sum(result.metrics['image_reads'] for result in found.values()),1)


if __name__=='__main__':unittest.main()
