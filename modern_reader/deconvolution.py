"""Accelerate the existing constrained PSF fit without changing its objective."""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear

from .runtime import check_budget


def install(engine) -> None:
    @lru_cache(maxsize=8)
    def factor(symbol_n, ptype, sx, sy, regularization):
        _, gram, _, _ = engine._build_psf_design(symbol_n, ptype, sx, sy, mod_px=5)
        # Same normal matrix as the original solver. At most eight factors are retained.
        return np.linalg.cholesky(gram.astype(np.float64) + regularization * np.eye(len(gram)))

    def solve(image, symbol_n, ptype, sx, sy, lam=0.03):
        check_budget()
        side = symbol_n - 2
        count = side * side
        design, _, border, (start, stop) = engine._build_psf_design(symbol_n, ptype, sx, sy, mod_px=5)
        observation = image[start:stop, start:stop].ravel().astype(np.float64)
        matrix = design.astype(np.float64)
        baseline = border.astype(np.float64)
        modules = np.full(count, 0.5, np.float64)
        lower = factor(symbol_n, ptype, float(sx), float(sy), float(lam))
        gain, offset = 1.0, 0.0
        for _ in range(5):
            check_budget()
            prediction = baseline + matrix @ modules
            coefficients, _, _, _ = np.linalg.lstsq(
                np.column_stack((prediction, np.ones_like(prediction))), observation, rcond=None)
            gain, offset = map(float, coefficients)
            if gain <= 1e-4:
                return 1e9, None, None
            target = (observation - offset) / gain - baseline
            # A triangular solve is O(n^2); np.linalg.solve treated this as a general matrix.
            reduced = solve_triangular(lower, matrix.T @ target + lam * 0.5,
                                       lower=True, check_finite=False)
            fit = lsq_linear(lower.T, reduced, bounds=(0.0, 1.0), method="trf", max_iter=45)
            modules = fit.x
        prediction = offset + gain * (baseline + matrix @ modules)
        rmse = float(np.sqrt(np.mean(((observation - prediction) / gain) ** 2)))
        binary = (modules > 0.5).astype(np.float64)
        target = (observation - offset) / gain - baseline
        residual = matrix @ binary - target
        column_energy = np.sum(matrix * matrix, axis=0)
        margin = np.zeros(count, np.float64)
        for _ in range(2):
            check_budget()
            for index in range(count):
                delta = 1.0 - 2.0 * binary[index]
                change = 2.0 * delta * float(np.dot(matrix[:, index], residual)) + column_energy[index]
                if change < 0:
                    binary[index] = 1.0 - binary[index]
                    residual += delta * matrix[:, index]
                    margin[index] = -change if binary[index] == 1 else change
                else:
                    margin[index] = change if binary[index] == 1 else -change
        return rmse, modules.reshape(side, side).astype(np.float32), margin.reshape(side, side).astype(np.float32)

    engine._alternating_box_deconv_icm = solve
