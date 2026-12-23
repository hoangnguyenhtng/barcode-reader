"""Regression on the actual low-resolution metal image supplied by the user."""
from __future__ import annotations

from pathlib import Path
import unittest

import cv2
import numpy as np

from modern_reader import CodeReader, ReaderConfig


class CompactDpmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.image = cv2.imdecode(np.fromfile(Path(__file__).parent / 'fixtures/dpm_small_metal.png',
                                            np.uint8), cv2.IMREAD_COLOR)

    def test_small_metal_photo_in_each_mode(self):
        original = self.image.copy()
        for mode in ('fast', 'balanced', 'maximum'):
            with self.subTest(mode=mode):
                result = CodeReader(ReaderConfig(mode=mode)).read_detailed(self.image)
                self.assertTrue(result.ok, result.to_dict())
                self.assertEqual(result.code, 'CVSKO4200297400')
                self.assertEqual(result.symbology, 'DataMatrix')
                self.assertTrue(result.method.startswith('compact_dpm:'), result.method)
                self.assertEqual(len(result.detections[0].polygon), 4)
        np.testing.assert_array_equal(self.image, original)

    def test_user_roi_offset_and_scope(self):
        scene = np.full((280, 360, 3), 165, np.uint8)
        height, width = self.image.shape[:2]
        scene[45:45 + height, 70:70 + width] = self.image
        roi = (70, 45, 70 + width, 45 + height)
        reader = CodeReader(ReaderConfig(formats=('DataMatrix',)))
        result = reader.read_detailed(scene, roi=roi)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.code, 'CVSKO4200297400')
        self.assertTrue(all(roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]
                            for x, y in result.detections[0].polygon), result.detections)
        outside = reader.read_detailed(scene, roi=(180, 50, 300, 220))
        self.assertFalse(outside.ok, outside.to_dict())

    def test_rotated_metal_photo(self):
        view = cv2.rotate(self.image, cv2.ROTATE_90_CLOCKWISE)
        result = CodeReader(ReaderConfig(mode='maximum')).read_detailed(view)
        self.assertEqual(result.code, 'CVSKO4200297400', result.to_dict())

    def test_textured_metal_needs_contrast_area_resampling_and_inversion(self):
        path = Path(__file__).parent / 'fixtures/dpm_textured_roi.png'
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        original = image.copy()
        for mode in ('fast', 'balanced', 'maximum'):
            result = CodeReader(ReaderConfig(mode=mode)).read_detailed(image)
            self.assertTrue(result.ok, result.to_dict())
            self.assertEqual(result.code, 'CVSKO4200297400')
            self.assertIn('clahe1.5:area', result.method)
        np.testing.assert_array_equal(image, original)

    def test_exact_qr_sub_file_and_user_roi(self):
        path = Path(__file__).resolve().parents[1] / 'Test QR SUB/Image_20261222095503091.jpg'
        if not path.is_file():
            self.skipTest('Original camera photo is not installed')
        roi = (1194, 1667, 1474, 2087)
        result = CodeReader(ReaderConfig(mode='maximum')).read_detailed(path, roi=roi)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.code, 'CVSKO4200297400')
        self.assertTrue(all(roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]
                            for x, y in result.detections[0].polygon))

    def test_format_and_payload_filters_still_apply(self):
        restricted = CodeReader(ReaderConfig(formats=('QRCode',), max_time_s=.3))
        self.assertFalse(restricted.read_detailed(self.image).ok)
        rejected = CodeReader(ReaderConfig(expected_pattern=r'SN-\d+')).read_detailed(self.image)
        self.assertEqual(rejected.status, 'rejected', rejected.to_dict())
        self.assertFalse(rejected.ok)

    def test_csv_ng_photos_with_different_texture_and_polarity(self):
        fixtures = Path(__file__).parent / 'fixtures'
        cases = (('dpm_scratched_red.png', 'CVSKO4200297400'),
                 ('dpm_scratched_half.png', 'CVSKO4200297400'),
                 ('dpm_scratched_isotropic.png', 'CVSKO4200297400'),
                 ('dpm_light_modules.png', 'CVSKO4100284986'),
                 ('dpm_tilted_carrier.png', 'CVSKO4200297400'),
                 ('dpm_shifted_carrier.png', 'HVTH6N001007402'))
        reader = CodeReader(ReaderConfig(mode='maximum', max_time_s=3))
        for name, expected in cases:
            with self.subTest(photo=name):
                image = cv2.imdecode(np.fromfile(fixtures/name, np.uint8), cv2.IMREAD_COLOR)
                before = image.copy()
                result = reader.read_detailed(image)
                self.assertTrue(result.ok, result.to_dict())
                self.assertEqual(result.code, expected)
                self.assertEqual(len(result.detections[0].polygon), 4)
                np.testing.assert_array_equal(image, before)

    def test_deskew_maps_back_inside_roi_without_searching_outside_it(self):
        patch = cv2.imdecode(np.fromfile(Path(__file__).parent/'fixtures/dpm_tilted_carrier.png',
                                         np.uint8), cv2.IMREAD_COLOR)
        scene = np.zeros((800, 900, 3), np.uint8)
        scene[300:300+patch.shape[0], 500:500+patch.shape[1]] = patch
        reader = CodeReader(ReaderConfig(mode='maximum', max_time_s=3))
        self.assertFalse(reader.read_detailed(scene, roi=(0, 0, 280, 420)).ok)
        roi = (500, 300, 500+patch.shape[1], 300+patch.shape[0])
        result = reader.read_detailed(scene, roi=roi)
        self.assertEqual(result.code, 'CVSKO4200297400', result.to_dict())
        self.assertIn('deskew_', result.method)
        self.assertTrue(all(roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]
                            for x, y in result.detections[0].polygon))

    def test_no_payload_reuse_and_expired_budget(self):
        reader = CodeReader(ReaderConfig(mode='fast'))
        self.assertEqual(reader.read(self.image), 'CVSKO4200297400')
        self.assertFalse(reader.read_detailed(np.full_like(self.image, 128)).ok)
        expired = CodeReader(ReaderConfig(max_time_s=.000001)).read_detailed(self.image)
        self.assertFalse(expired.ok)
        self.assertEqual(expired.status, 'timeout')


if __name__ == '__main__':
    unittest.main()
