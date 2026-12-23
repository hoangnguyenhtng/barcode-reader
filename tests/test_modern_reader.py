from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import zxingcpp

from modern_reader import CodeReader, ReaderConfig, read_code_detailed


def make_code(text, fmt="DataMatrix", scale=6):
    barcode = zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, fmt))
    gray = np.asarray(zxingcpp.write_barcode_to_image(barcode), np.uint8)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    gray = cv2.copyMakeBorder(gray, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def canvas(patch, shape=(600, 800), position=None):
    image = np.full((*shape, 3), 210, np.uint8)
    height, width = patch.shape[:2]
    y, x = position or ((shape[0] - height) // 2, (shape[1] - width) // 2)
    image[y:y + height, x:x + width] = patch
    return image


class FunctionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.reader = CodeReader(ReaderConfig(max_time_s=2.0))

    def test_supported_symbologies_and_leading_zero(self):
        for fmt, text in (("DataMatrix", "00000123"), ("QRCode", "QR-000001"),
                          ("MicroQRCode", "00123"), ("Code128", "000987654321"),
                          ("Code39", "TEST-0039"), ("PDF417", "PDF-00042"),
                          ("Aztec", "AZTEC-0007"), ("EAN13", "0012345678905"),
                          ("DataBar", "00012345678905")):
            with self.subTest(fmt=fmt):
                result = self.reader.read_detailed(make_code(text, fmt, 4))
                self.assertTrue(result.ok, result.to_dict())
                self.assertEqual(result.code, text)
                self.assertFalse(any("TypeError" in line for line in result.diagnostics))

    def test_rotated_qr_and_inverted_dm(self):
        patch = make_code("ROTATION-0001", "QRCode")
        image = canvas(patch, (600, 600))
        matrix = cv2.getRotationMatrix2D((300, 300), 37, 1.0)
        rotated = cv2.warpAffine(image, matrix, (600, 600), borderValue=(210, 210, 210))
        self.assertEqual(self.reader.read(rotated), "ROTATION-0001")
        self.assertEqual(self.reader.read(255 - make_code("INVERT-001")), "INVERT-001")

    def test_two_different_and_identical_codes(self):
        for second, expected in (("SAME-0001", "ok"), ("DIFFERENT-0002", "ambiguous")):
            image = np.full((450, 900, 3), 230, np.uint8)
            for x, text in ((60, "SAME-0001"), (510, second)):
                patch = make_code(text, "QRCode", 4)
                height, width = patch.shape[:2]
                image[90:90 + height, x:x + width] = patch
            result = self.reader.read_detailed(image)
            self.assertEqual(result.status, expected, result.to_dict())

    def test_all_policy_returns_multiple_codes(self):
        image=np.full((450,900,3),230,np.uint8)
        for x,text in ((60,'ALL-0001'),(510,'ALL-0002')):
            patch=make_code(text,'QRCode',4)
            height,width=patch.shape[:2]
            image[90:90+height,x:x+width]=patch
        result=CodeReader(ReaderConfig(multi_code_policy='all')).read_detailed(image)
        self.assertTrue(result.ok,result.to_dict())
        self.assertEqual(set(result.code.splitlines()),{'ALL-0001','ALL-0002'})

    def test_invalid_inputs(self):
        for value in (None, b"bad image", np.empty((0, 0, 3), np.uint8),
                      np.full((24, 24), np.nan), np.zeros((20, 20, 2), np.uint8),
                      np.zeros((5, 5), np.uint8)):
            with self.subTest(value_type=type(value).__name__):
                self.assertEqual(self.reader.read_detailed(value).status, "invalid_input")

    def test_noise_and_blank_do_not_produce_payload(self):
        rng = np.random.default_rng(582)
        reader = CodeReader(ReaderConfig(max_time_s=0.5))
        for image in (np.full((200, 200, 3), 127, np.uint8),
                      rng.integers(0, 256, (240, 240, 3), np.uint8)):
            result = reader.read_detailed(image)
            self.assertFalse(result.ok, result.to_dict())

    def test_input_immutability_color_and_types(self):
        patch = make_code("IMMUTABLE-001")
        for image, color in ((patch, "BGR"), (patch[..., ::-1], "RGB"),
                             (patch.astype(np.float32) / 255, "BGR"),
                             (patch.astype(np.uint16) * 257, "BGR"),
                             (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), "BGR")):
            before = image.copy()
            writeable = image.flags.writeable
            result = read_code_detailed(image, input_color=color, max_time_s=2)
            self.assertEqual(result.code, "IMMUTABLE-001", result.to_dict())
            np.testing.assert_array_equal(image, before)
            self.assertEqual(image.flags.writeable, writeable)

    def test_read_only_and_noncontiguous_arrays(self):
        image = make_code("READONLY-001")
        image.flags.writeable = False
        self.assertEqual(self.reader.read(image), "READONLY-001")
        self.assertEqual(self.reader.read(image[::-1, ::-1]), "READONLY-001")

    def test_whitelist_and_payload_constraints(self):
        image = make_code("QR-001", "QRCode")
        reader = CodeReader(ReaderConfig(formats=("DataMatrix",), enable_recovery=False, max_time_s=1))
        self.assertFalse(reader.read_detailed(image).ok)
        reader = CodeReader(ReaderConfig(expected_pattern=r"SN-\d+"))
        self.assertEqual(reader.read_detailed(image).status, "rejected")
        with self.assertRaises(ValueError):
            CodeReader(ReaderConfig(formats=("TypoFormat",)))

    def test_roi_coordinates_and_scope(self):
        image = canvas(make_code("ROI-001", "QRCode"), position=(100, 300))
        result = self.reader.read_detailed(image, roi=(280, 80, 600, 400))
        self.assertEqual(result.code, "ROI-001", result.to_dict())
        self.assertGreater(min(x for x, _ in result.detections[0].polygon), 280)
        self.assertEqual(self.reader.read_detailed(image, roi=(400, 400, 300, 300)).status, "invalid_input")

    def test_dot_printed_datamatrix_inside_user_roi(self):
        text = "DOT-PRINT-000123"
        barcode = zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.DataMatrix)
        modules = np.asarray(zxingcpp.write_barcode_to_image(barcode), np.uint8)
        pitch = 10
        patch = np.full((modules.shape[0] * pitch, modules.shape[1] * pitch), 230, np.uint8)
        for row, column in np.argwhere(modules < 128):
            cv2.circle(patch, (int(column * pitch + pitch // 2), int(row * pitch + pitch // 2)),
                       5, 20, -1)
        image = canvas(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), (700, 900), position=(170, 230))
        height, width = patch.shape
        roi = (210, 150, 250 + width, 190 + height)
        result = CodeReader(ReaderConfig(enable_recovery=False, max_time_s=2)).read_detailed(image, roi=roi)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.code, text)
        self.assertTrue(result.method.startswith("user_roi:"), result.method)
        self.assertTrue(all(roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]
                            for x, y in result.detections[0].polygon))

    def test_timeout_is_reported_and_no_result_is_reused(self):
        short = CodeReader(ReaderConfig(max_time_s=0.000001))
        self.assertEqual(short.read_detailed(make_code("TIMEOUT-001")).status, "timeout")
        for text in ("FRAME-A-001", "FRAME-B-002"):
            self.assertEqual(self.reader.read(make_code(text)), text)
        self.assertFalse(self.reader.read_detailed(np.full((200, 200, 3), 128, np.uint8)).ok)

    def test_encoded_bytes_unicode_path_and_json(self):
        image = make_code("PATH-0001")
        success, encoded = cv2.imencode(".png", image)
        self.assertTrue(success)
        self.assertEqual(self.reader.read(encoded.tobytes()), "PATH-0001")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ma_đọc_ảnh.png"
            encoded.tofile(path)
            result = self.reader.read_detailed(path)
            self.assertEqual(result.code, "PATH-0001")
            self.assertEqual(json.loads(json.dumps(result.to_dict()))["status"], "ok")

    def test_recovery_does_not_patch_original_module(self):
        import read_code_final
        original = read_code_final._decode_zxing_all
        from modern_reader.recovery import get_engine
        engine = get_engine()
        self.assertIs(read_code_final._decode_zxing_all, original)
        self.assertIsNot(engine, read_code_final)

    def test_recovery_does_not_accept_weak_codes_from_transformed_images(self):
        import time
        from modern_reader.recovery import get_engine
        from modern_reader.runtime import ACTIVE_CALL, CallState
        engine = get_engine()
        image = cv2.cvtColor(make_code("00012345678905", "DataBar", 4), cv2.COLOR_BGR2GRAY)
        state = CallState(time.perf_counter(), time.perf_counter() + 1.0)
        token = ACTIVE_CALL.set(state)
        try:
            hits, _ = engine._decode_zxing_all(image, engine._build_zxing_formats(("DataBar",)),
                                               (zxingcpp.Binarizer.LocalAverage,), try_denoise=False)
            self.assertEqual(hits, [])
            self.assertGreater(state.metrics.get("weak_candidates_rejected", 0), 0)
        finally:
            ACTIVE_CALL.reset(token)

    def test_tiny_code_in_large_image_without_recovery(self):
        image = canvas(make_code("TINY-0001", scale=2), shape=(2200, 3200))
        reader = CodeReader(ReaderConfig(max_time_s=3.0, enable_recovery=False))
        result = reader.read_detailed(image)
        self.assertEqual(result.code, "TINY-0001", result.to_dict())
        self.assertTrue(result.method.startswith("tile:"), result.method)

    def test_two_different_codes_on_large_industrial_carriers(self):
        image = np.full((2000, 3200, 3), 160, np.uint8)
        for x, text in ((350, "LARGE-CODE-A-0001"), (2200, "LARGE-CODE-B-0002")):
            patch = make_code(text, "DataMatrix", 14)
            height, width = patch.shape[:2]
            image[800:800 + height, x:x + width] = patch
        result = CodeReader(ReaderConfig(max_time_s=3.0)).read_detailed(image)
        self.assertEqual(result.status, "ambiguous", result.to_dict())
        self.assertFalse(result.ok)

    def test_anamorphic_code(self):
        patch = make_code("ANAMORPHIC-0001", scale=5)
        stretched = cv2.resize(patch, (patch.shape[1], patch.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
        result = CodeReader(ReaderConfig(max_time_s=3.0)).read_detailed(canvas(stretched, (900, 900)))
        self.assertEqual(result.code, "ANAMORPHIC-0001", result.to_dict())

    def test_bool_input_and_literal_ng_payload(self):
        image = make_code("NG")
        result = self.reader.read_detailed(image[..., 0] > 127)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.code, "NG")

    def test_cli_parallel_batch_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, text in enumerate(("BATCH-A-0001", "BATCH-B-0002")):
                cv2.imencode(".png", make_code(text))[1].tofile(root / f"{index}.png")
            output = root / "results.jsonl"
            entry = Path(__file__).resolve().parents[1] / "read_code_modern.py"
            process = subprocess.run([sys.executable, str(entry), str(root), "--workers", "2",
                                      "--json", "--out", str(output)], capture_output=True,
                                     text=True, encoding="utf-8", timeout=30)
            self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["code"] for row in rows], ["BATCH-A-0001", "BATCH-B-0002"])
            self.assertTrue(all(row["ok"] for row in rows))


if __name__ == "__main__":
    unittest.main()
