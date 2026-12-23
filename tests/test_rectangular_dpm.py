"""Rectangular Data Matrix (DPM) stage: RS, layout, synthetic metal images."""
from __future__ import annotations

import random
import time
import unittest

import cv2
import numpy as np
import zxingcpp

from modern_reader import CodeReader, ReaderConfig
from modern_reader.rectangular_dpm import (
    RECT_SPECS, _decode_data, _expected_pad, _mapping_matrix, _rs_correct,
    _symbol_matrix, _syndromes, _utah_layout, _zxing_verify,
    read_rectangular_dpm,
)


def valid_codewords(rows, cols, text="123456"):
    """ASCII digit-pair data + randomised pads + ECC filled via erasures."""
    n_data, n_ecc, regions_x = RECT_SPECS[(rows, cols)]
    data = [130 + int(text[i:i + 2]) for i in range(0, len(text), 2)]
    if len(data) < n_data:
        data.append(129)
        while len(data) < n_data:
            data.append(_expected_pad(len(data) + 1))
    codewords = data[:n_data] + [0] * n_ecc
    filled = _rs_correct(codewords, n_ecc, range(n_data, n_data + n_ecc))
    assert filled is not None and not any(_syndromes(filled, n_ecc))
    return filled, regions_x


class ReedSolomonTests(unittest.TestCase):
    def test_errors_erasures_and_mixed(self):
        codewords, _ = valid_codewords(12, 26)
        rng = random.Random(20261223)
        for n_errors, n_erasures in ((7, 0), (0, 14), (3, 8), (0, 0)):
            for _ in range(60):
                positions = rng.sample(range(len(codewords)), n_errors + n_erasures)
                damaged = list(codewords)
                for pos in positions:
                    damaged[pos] ^= rng.randint(1, 255)
                corrected = _rs_correct(damaged, 14, positions[n_errors:])
                self.assertEqual(corrected, codewords)


class LayoutTests(unittest.TestCase):
    def test_every_rectangular_size_round_trips_and_verifies(self):
        for (rows, cols), (n_data, n_ecc, regions_x) in RECT_SPECS.items():
            with self.subTest(size=(rows, cols)):
                codewords, _ = valid_codewords(rows, cols)
                self.assertEqual(_decode_data(codewords[:n_data]), "123456")
                self.assertEqual(_zxing_verify(codewords, rows, cols, regions_x), "123456")
                symbol = _symbol_matrix(codewords, rows, cols, regions_x)
                mapping = _mapping_matrix(symbol.astype(np.float32), regions_x)
                layout = _utah_layout(mapping.shape[0], mapping.shape[1], n_data + n_ecc)
                recovered = [0] * (n_data + n_ecc)
                for r in range(mapping.shape[0]):
                    for c in range(mapping.shape[1]):
                        cell = layout[r][c]
                        if cell is not None and mapping[r, c] > 0:
                            cw, bit = cell
                            recovered[cw] |= 1 << (7 - bit)
                self.assertEqual(recovered, codewords)


def faint_metal_image(text="CVSKO4200297400", *, rotate=1, invert=True):
    """Low-contrast rectangular symbol on brushed-metal-like texture."""
    barcode = zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.DataMatrix)
    modules = np.asarray(barcode.to_image())[1:-1, 1:-1]  # strip quiet zone
    assert modules.shape[0] != modules.shape[1], modules.shape  # rectangular
    pitch_y, pitch_x = 9, 8  # anisotropic modules, as on the user's carrier
    symbol = np.kron(modules, np.ones((pitch_y, pitch_x), np.uint8))
    rng = np.random.default_rng(7)
    canvas = np.full((420, 360), 150.0, np.float32)
    canvas += rng.normal(0, 5, canvas.shape)  # grain
    canvas += np.linspace(-18, 18, canvas.shape[1])[None, :]  # lighting slope
    dark, light = (168.0, 132.0) if invert else (132.0, 168.0)
    y0, x0 = 90, 60
    region = canvas[y0:y0 + symbol.shape[0], x0:x0 + symbol.shape[1]]
    canvas[y0:y0 + symbol.shape[0], x0:x0 + symbol.shape[1]] = np.where(
        symbol > 0, light, dark) + (region - 150.0) * 0.35
    image = np.clip(canvas, 0, 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (0, 0), 1.1)
    image = np.rot90(image, rotate)
    return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_GRAY2BGR)


class SyntheticImageTests(unittest.TestCase):
    def test_faint_rotated_inverted_symbol(self):
        for rotate in (0, 1, 2, 3):
            with self.subTest(rotate=rotate):
                image = faint_metal_image(rotate=rotate)
                hits, method, _ = read_rectangular_dpm(
                    image, deadline=time.perf_counter() + 4, mode="balanced")
                self.assertTrue(hits, method)
                self.assertEqual(hits[0].text, "CVSKO4200297400")
                self.assertEqual(hits[0].symbology, "DataMatrix")

    def test_pipeline_reads_faint_symbol(self):
        image = faint_metal_image(rotate=1)
        result = CodeReader(ReaderConfig(mode="balanced")).read_detailed(image)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.code, "CVSKO4200297400")

    def test_blank_and_noise_produce_no_payload(self):
        rng = np.random.default_rng(3)
        for image in (np.full((400, 360, 3), 150, np.uint8),
                      np.clip(rng.normal(150, 12, (400, 360, 3)), 0, 255).astype(np.uint8)):
            hits, _, _ = read_rectangular_dpm(
                image, deadline=time.perf_counter() + 4, mode="balanced")
            self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
