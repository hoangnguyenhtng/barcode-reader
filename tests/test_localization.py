from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import zxingcpp

from modern_reader import CodeReader, ReaderConfig
from modern_reader.gui_support import ImageItem, export_csv
from modern_reader.localization import screen_polygon, view_origin


class LocalizationTests(unittest.TestCase):
    def test_identical_codes_keep_separate_positions_and_csv_rows(self):
        cv2.setNumThreads(1)
        barcode = zxingcpp.create_barcode('000123', zxingcpp.BarcodeFormat.QRCode)
        patch = np.asarray(zxingcpp.write_barcode_to_image(barcode), np.uint8)
        patch = cv2.resize(patch, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        image = np.full((250, 650), 255, np.uint8)
        for x in (50, 420):
            image[60:60 + patch.shape[0], x:x + patch.shape[1]] = patch
        result = CodeReader(ReaderConfig(multi_code_policy='all')).read_detailed(image)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.code, '000123')
        self.assertEqual(len(result.detections), 2, result.to_dict())
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'positions.csv'
            export_csv(destination, [ImageItem('x', Path(directory) / 'image.png', result=result)])
            with destination.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['code'] for row in rows], ['000123', '000123'])
            self.assertTrue(all(row['code_count'] == '2' for row in rows))
            self.assertGreater(abs(float(rows[0]['code_x0']) - float(rows[1]['code_x0'])), 300)
            self.assertTrue(all(len(json.loads(row['code_polygon'])) == 4 for row in rows))

    def test_crop_origin_handles_flips_and_noncontiguous_input(self):
        image = np.zeros((400, 600, 3), np.uint8)
        for parent in (image, image[::-1], image[:, ::-1], image[::-1, ::-1],
                       image.transpose(1, 0, 2), image[::2, ::2]):
            with self.subTest(strides=parent.strides):
                self.assertEqual(view_origin(parent[20:80, 30:110], parent), (30, 20))
        self.assertIsNone(view_origin(image[20:80, 30:110].copy(), image))

    def test_fitted_box_maps_padding_aspect_and_crop_to_original_pixels(self):
        image = np.zeros((400, 600, 3), np.uint8)
        screen = dict(orig_roi_bgr=image[100:300, 200:500],
                      view_bgr=np.zeros((100, 150, 3), np.uint8),
                      box=dict(cx=60, cy=50, sw=40, sh=30, ang=0), pad_ltrb=(10, 15, 0, 0))
        self.assertEqual(screen_polygon(screen, image), ((260, 140), (340, 140), (340, 200), (260, 200)))
        screen['orig_roi_bgr'] = screen['orig_roi_bgr'].copy()
        self.assertEqual(screen_polygon(screen, image), ())


if __name__ == '__main__':
    unittest.main()
