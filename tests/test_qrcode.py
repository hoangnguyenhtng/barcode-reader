"""QR robustness checks with independently specified payloads and degradations."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import unittest

import cv2
import numpy as np
import zxingcpp

from modern_reader import CodeReader, ReaderConfig


def qr_image(text="0000123456789"):
    barcode = zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.QRCode)
    modules = np.asarray(zxingcpp.write_barcode_to_image(barcode), dtype=np.uint8)
    image = cv2.resize(modules, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)


class QrCodeTests(unittest.TestCase):
    def test_degraded_qr_in_every_reader_mode(self):
        original = qr_image()
        size = original.shape[0]
        source = np.float32(((0, 0), (size-1, 0), (size-1, size-1), (0, size-1)))
        target = np.float32(((15, 8), (size-18, 20), (size-4, size-15), (6, size-5)))
        rotated = cv2.warpAffine(original, cv2.getRotationMatrix2D((size/2, size/2), 27, .82),
                                 (size, size), borderValue=255)
        noise = np.random.default_rng(42).normal(0, 12, original.shape)
        success, encoded = cv2.imencode(".jpg", original, [cv2.IMWRITE_JPEG_QUALITY, 35])
        self.assertTrue(success)
        cases = {
            "original": original,
            "rotated": rotated,
            "inverted": 255-original,
            "blurred": cv2.GaussianBlur(original, (5, 5), 1.1),
            "low_contrast": (original*.22+145).astype(np.uint8),
            "noisy": np.clip(original.astype(float)+noise, 0, 255).astype(np.uint8),
            "perspective": cv2.warpPerspective(original, cv2.getPerspectiveTransform(source, target),
                                                 (size, size), borderValue=255),
            "jpeg": cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE),
        }
        for mode in ("fast", "balanced", "maximum"):
            reader = CodeReader(ReaderConfig(mode=mode, formats=("QRCode",), max_time_s=2))
            for name, image in cases.items():
                with self.subTest(mode=mode, image=name):
                    result = reader.read_detailed(image)
                    self.assertTrue(result.ok, result.to_dict())
                    self.assertEqual(result.code, "0000123456789")
                    self.assertEqual(result.symbology, "QRCode")
                    self.assertTrue(result.detections[0].polygon)

    def test_roi_excludes_other_qr_and_maps_original_coordinates(self):
        image = np.full((400, 800), 255, np.uint8)
        for x, text in ((30, "000001"), (430, "OUTSIDE-ROI")):
            patch = qr_image(text)
            h, w = patch.shape
            image[40:40+h, x:x+w] = patch
        reader = CodeReader(ReaderConfig(formats=("QRCode",), max_time_s=2))
        result = reader.read_detailed(image, roi=(15, 25, 365, 375))
        self.assertEqual(result.code, "000001", result.to_dict())
        self.assertTrue(all(15 <= x <= 365 and 25 <= y <= 375
                            for hit in result.detections for x, y in hit.polygon))
        self.assertFalse(reader.read_detailed(image, roi=(370, 0, 420, 400)).ok)

    def test_success_followed_by_blank_never_reuses_qr_payload(self):
        reader = CodeReader(ReaderConfig(formats=("QRCode",), max_time_s=.3))
        self.assertEqual(reader.read(qr_image("0000007")), "0000007")
        for image in (np.full((220, 220), 255, np.uint8),
                      np.random.default_rng(71).integers(0, 256, (220, 220), dtype=np.uint8)):
            result = reader.read_detailed(image)
            self.assertFalse(result.ok, result.to_dict())
            self.assertFalse(result.detections)
            self.assertNotIn("0000007", result.code)


if __name__ == "__main__":
    unittest.main()
