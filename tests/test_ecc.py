"""Check equivalence and parity invariants for the numerical acceleration."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from types import SimpleNamespace
import unittest
import numpy as np

from modern_reader.ecc import install


class ErrorCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import read_code_final as original
        cls.original = original
        cls.accelerated = SimpleNamespace(
            _GF_MUL_TABLE=original._GF_MUL_TABLE,
            _GF_INV_TABLE=original._GF_INV_TABLE,
            _get_rs_parity_matrix=original._get_rs_parity_matrix,
        )
        install(cls.accelerated)

    def test_syndromes_match_for_all_supported_symbol_sizes(self):
        rng = np.random.default_rng(471)
        for n_data, n_ecc in self.original.DM_SQUARE_SPECS.values():
            for _ in range(5):
                words = rng.integers(0, 256, n_data + n_ecc, dtype=np.uint8).tolist()
                self.assertEqual(self.accelerated._rs_syndromes(words, n_ecc),
                                 self.original._rs_syndromes(words, n_ecc))

    def test_erasure_matrices_match_and_reconstructed_words_have_zero_syndrome(self):
        rng = np.random.default_rng(915)
        table = self.original._GF_MUL_TABLE
        for n_data, n_ecc in self.original.DM_SQUARE_SPECS.values():
            n_tot = n_data + n_ecc
            for _ in range(5):
                erased = rng.choice(n_tot, n_ecc, replace=False).tolist()
                actual = self.accelerated._build_mds_erasure_table(erased, n_tot, n_ecc)
                expected = self.original._build_mds_erasure_table(erased, n_tot, n_ecc)
                self.assertEqual(actual[:2], expected[:2])
                np.testing.assert_array_equal(actual[2], expected[2])
                reliable, positions, projection = actual
                words = rng.integers(0, 256, n_tot, dtype=np.uint8)
                words[positions] = np.bitwise_xor.reduce(table[words[reliable, None], projection], axis=0)
                self.assertEqual(max(self.accelerated._rs_syndromes(words, n_ecc)), 0)

    def test_constrained_deconvolution_matches_original(self):
        from modern_reader.deconvolution import install as install_deconvolution
        accelerated = SimpleNamespace(_build_psf_design=self.original._build_psf_design)
        install_deconvolution(accelerated)
        rng = np.random.default_rng(622)
        symbol_n = 16
        for ptype, sx, sy in (("gauss", 2.5, 2.5), ("disk", 3.4, 2.0)):
            matrix, _, border, (start, stop) = self.original._build_psf_design(symbol_n, ptype, sx, sy)
            bits = rng.integers(0, 2, (symbol_n - 2) ** 2).astype(np.float64)
            observation = -0.2 + 1.4 * (border + matrix @ bits)
            image = np.zeros(((symbol_n + 2) * 5,) * 2, np.float32)
            image[start:stop, start:stop] = observation.reshape(stop - start, stop - start)
            expected = self.original._alternating_box_deconv_icm(image, symbol_n, ptype, sx, sy)
            actual = accelerated._alternating_box_deconv_icm(image, symbol_n, ptype, sx, sy)
            self.assertAlmostEqual(actual[0], expected[0], places=6)
            np.testing.assert_allclose(actual[1], expected[1], atol=1e-5)
            np.testing.assert_allclose(actual[2], expected[2], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
